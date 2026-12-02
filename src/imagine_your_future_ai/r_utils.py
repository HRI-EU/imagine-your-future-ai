#
# Copyright (C) 2026, Honda Research Institute Europe GmbH
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, version 3.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License along with this
# program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0
#
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rpy2
from rpy2 import robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr

if TYPE_CHECKING:
    from _cffi_backend import _CDataBase
    from rpy2.robjects.vectors import DataFrame as RDataFrame

stats = importr("stats")
base = importr("base")


def _cchar_to_str(c: _CDataBase, encoding: str) -> str:
    # Fallback decode for single strings
    from rpy2.rinterface_lib import openrlib  # noqa: PLC0415

    try:
        return openrlib.ffi.string(c).decode(encoding)
    except UnicodeDecodeError:
        # Windows R output is often CP1252 / latin-1
        return openrlib.ffi.string(c).decode("cp1252", errors="replace")


def _cchar_to_str_with_maxlen(c: _CDataBase, maxlen: int, encoding: str) -> str:
    # Fallback decode for strings with max length (console etc.)
    from rpy2.rinterface_lib import openrlib  # noqa: PLC0415

    try:
        return openrlib.ffi.string(c, maxlen).decode(encoding)
    except UnicodeDecodeError:
        return openrlib.ffi.string(c, maxlen).decode("cp1252", errors="replace")


def fix_r_output_encoding() -> None:
    """Fix encoding of R error messages.

    The following is a monkey patch for rpy2. R error messages may contain
    symbols that can't be decoded by Python (e.g., Umlauts if the R installation
    is in German).
    """
    from rpy2.rinterface_lib import conversion  # noqa: PLC0415

    conversion._cchar_to_str = _cchar_to_str  # noqa: SLF001
    conversion._cchar_to_str_with_maxlen = _cchar_to_str_with_maxlen  # noqa: SLF001


def to_pd_data_frame(r_df: rpy2.robjects.vectors.DataFrame) -> pd.DataFrame:
    with (ro.default_converter + pandas2ri.converter).context():
        return ro.conversion.get_conversion().rpy2py(r_df)


def to_r_data_frame(pd_df: pd.DataFrame) -> rpy2.robjects.vectors.DataFrame:
    with (ro.default_converter + pandas2ri.converter).context():
        return ro.conversion.get_conversion().py2rpy(pd_df)


def to_r_data_frame_with_factors(
    data: pd.DataFrame,
    factor_columns: tuple[str, str] = ("Nationality", "Scenario"),
    verbose: bool = False,
) -> rpy2.robjects.vectors.DataFrame:
    """Convert a pandas DataFrame to R and factor selected columns."""
    missing = set(factor_columns) - set(data.columns)
    if missing:
        msg = f"Missing columns: {sorted(missing)}"
        raise ValueError(msg)

    convert_factors = ro.r("""
        function(data, columns) {
            data[columns] <- lapply(data[columns], as.factor)
            data
        }
    """)

    r_data = convert_factors(
        to_r_data_frame(data),
        ro.StrVector(factor_columns),
    )

    if verbose:
        for column in factor_columns:
            print(f"\n{column}:")
            ro.r["str"](r_data.rx2(column))
            print(ro.r["levels"](r_data.rx2(column)))

    return r_data


def r_matrix_to_df(r_mat: rpy2.robjects.vectors.DataFrame) -> pd.DataFrame:
    """Convert a 2D R matrix (rpy2 object) into a pandas DataFrame.

    Conversion preserves the matrix' 2D shape and dimension names.
    """
    # Get dimensions from R
    nrow, ncol = map(int, base.dim(r_mat))

    # r_mat is stored column-major (Fortran order) like R
    arr = np.array(r_mat, dtype=float).reshape((nrow, ncol), order="F")

    # Get row/col names
    dn = base.dimnames(r_mat)
    rownames = list(dn[0]) if dn[0] is not None else [f"r{i + 1}" for i in range(nrow)]
    colnames = list(dn[1]) if dn[1] is not None else [f"c{i + 1}" for i in range(ncol)]

    return pd.DataFrame(arr, index=rownames, columns=colnames)


def comparisons_to_pandas(comparisons: dict[str, RDataFrame | None]) -> pd.DataFrame:
    rows = []

    for name, r_table in comparisons.items():
        if r_table is None:
            print(f"Skipped: {name}")
            continue

        # For each two-model test, the last row contains
        # the difference statistic, degrees of freedom, and p-value.
        rows.append(
            {
                "Comparison": name,
                "Scaled chi-square difference": float(r_table.rx2("Chisq diff")[-1]),
                "df difference": int(r_table.rx2("Df diff")[-1]),
                "p-value": float(r_table.rx2("Pr(>Chisq)")[-1]),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "Comparison",
            "Scaled chi-square difference",
            "df difference",
            "p-value",
        ],
    ).set_index("Comparison")
