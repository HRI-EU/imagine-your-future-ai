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

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import rpy2

## To aid in printing HTML in notebooks
import rpy2.ipython.html
from IPython.display import display
from rpy2 import robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

from imagine_your_future_ai.r_utils import comparisons_to_pandas, r_matrix_to_df
from imagine_your_future_ai.schema import Col

if TYPE_CHECKING:
    import pathlib

    from rpy2.robjects.methods import RS4
    from rpy2.robjects.vectors import DataFrame as RDataFrame
    from rpy2.robjects.vectors import ListVector

rpy2.ipython.html.init_printing()

utils = importr("utils")
stats = importr("stats")
jtools = importr("jtools")
base = importr("base")

# For LM diagnostics
car = importr("car")
lmtest = importr("lmtest")
sandwich = importr("sandwich")
lavaan = importr("lavaan")
semtools = importr("semTools")
psych = importr("psych")


def print_lm_model_fit(model: rpy2.robjects.vectors.ListVector) -> None:
    print(jtools.summ(model, digits=4))
    # Extract model goodness of fit values
    print("MODEL FIT")
    s = base.summary(model)
    f_stat = s.rx["fstatistic"][0]
    p_value = stats.pf(f_stat[0], f_stat[1], f_stat[2], lower_tail=False)
    print(
        f"F-stat\t{f_stat[0]:7.4f}, p-val: {p_value[0]:.4f}  "
        "(df model={f_stat[1]:.0f}, df residuals={f_stat[2]:.0f})"
    )
    print(f"R^2\t{s.rx['r.squared'][0][0]:7.4f}")
    print(f"R^2 adj {s.rx['adj.r.squared'][0][0]:7.4f}")
    print(f"LogLik.\t{stats.logLik(model)[0]:7.2f}")


def model_comparison(
    small_model: rpy2.robjects.vectors.ListVector,
    large_model: rpy2.robjects.vectors.ListVector,
    alpha: float = 0.05,
) -> None:
    print("\n## Comparison for nested models")
    print("Small:", str(small_model[11]).split("\nattr")[0])
    print("Large:", str(large_model[11]).split("\nattr")[0])

    r = stats.anova(small_model, large_model)
    display(r)

    # Compute ΔR² via R² difference (recommended)
    sm = base.summary(small_model)
    lg = base.summary(large_model)
    r2_small = float(sm.rx2("r.squared")[0])
    r2_large = float(lg.rx2("r.squared")[0])
    delta_r2 = r2_large - r2_small

    # (Optional) Compute ΔR² directly from anova RSS (cross-check)
    # RSS column name is "RSS"
    rss_small = float(r.rx2("RSS")[0])  # row 1
    rss_large = float(r.rx2("RSS")[1])  # row 2
    # Recover TSS using: R² = 1 - RSS/TSS  ->  TSS = RSS/(1-R²)
    # (Use the small model; both should yield same TSS if same data.)
    tss = rss_small / (1.0 - r2_small) if (1.0 - r2_small) != 0 else float("nan")
    delta_r2_from_rss = (
        (rss_small - rss_large) / tss if not math.isnan(tss) else float("nan")
    )

    print(f"R² small = {r2_small:.4f}")
    print(f"R² large = {r2_large:.4f}")
    print(f"ΔR² (R² difference) = {delta_r2:.4f}")
    print(f"ΔR² (from anova RSS) = {delta_r2_from_rss:.4f}")

    # Get p-value and print reportable output
    p = float(r.rx2("Pr(>F)")[1])
    df_resid_large = int(r.rx2("Res.Df")[1])
    df_added = int(r.rx2("Df")[1])
    f = float(r.rx2("F")[1])
    output = (
        f"ΔR² = {delta_r2:.4f}, F({df_added}, {df_resid_large}) = "
        f"{f:.4}, p={p:.4f} < {alpha}"
    )
    if p < alpha:
        print(f"The larger model explains more variance, {output}")
    else:
        print(f"The larger model does not explain more variance, {output}")


def lm_to_latex_tables(
    outputpath: pathlib.Path,
    model: rpy2.robjects.vectors.ListVector,
    digits: int = 4,
    caption_prefix: str = "OLS",
) -> None:
    s = base.summary(model)

    # ----------------------
    # Coefficients table
    # ----------------------
    coef_mat = s.rx2("coefficients")
    coef_df = r_matrix_to_df(coef_mat)
    coef_df.index.name = "Term"

    coef_df = coef_df.rename(
        columns={"Std. Error": "StdErr", "t value": "t", "Pr(>|t|)": "p"}
    )

    # Confidence intervals (optional)
    try:
        ci_mat = stats.confint(model)
        ci_df = r_matrix_to_df(ci_mat)
        ci_df.columns = pd.Index(["CI_low", "CI_high"])
        coef_df = coef_df.join(ci_df, how="left")
    except Exception as e:  # noqa: BLE001
        print(e)

    coef_df = coef_df.round(digits)

    latex_coef = coef_df.to_latex(
        caption=f"{caption_prefix}: Coefficients",
        label="tab:ols_coefs",
        float_format=lambda x: f"{x:.{digits}f}",
        column_format="l" + "r" * len(coef_df.columns),
        escape=True,
        position="H",
    )

    # ----------------------
    # Model fit stats
    # ----------------------
    f_stat = s.rx2("fstatistic")
    f_value = float(f_stat[0])
    df_model = float(f_stat[1])
    df_resid = float(f_stat[2])
    p_value = float(stats.pf(f_value, df_model, df_resid, lower_tail=False)[0])

    r2 = float(s.rx2("r.squared")[0])
    r2_adj = float(s.rx2("adj.r.squared")[0])
    loglik = float(stats.logLik(model)[0])

    fit_df = pd.DataFrame(
        {"Value": [f_value, p_value, df_model, df_resid, r2, r2_adj, loglik]},
        index=[
            "F-statistic",
            "F p-value",
            "df (model)",
            "df (residual)",
            "R-squared",
            "Adj. R-squared",
            "LogLik",
        ],
    ).round(digits)

    latex_fit = fit_df.to_latex(
        caption=f"{caption_prefix}: Model fit",
        label="tab:ols_fit",
        float_format=lambda x: f"{x:.{digits}f}",
        column_format="lr",
        escape=True,
        position="H",
    )

    with outputpath.open("w", encoding="utf-8") as f:
        f.write(latex_coef)
        f.write("\n\n")
        f.write(latex_fit)


def fit_measurement_invariance_cfa_mlr(
    df: pd.DataFrame, model: str, cols: list[str]
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Fit configural, metric, and scalar CFA using MLR."""
    cols = list(dict.fromkeys(cols))
    model_df = df.loc[:, ["Nationality", *cols]].copy()

    # Treat item responses as approximately continuous.
    model_df[cols] = model_df[cols].astype(float)

    with localconverter(robjects.default_converter + pandas2ri.converter):
        r_df = robjects.conversion.py2rpy(model_df)

    fit_metrics = [
        "chisq.scaled",
        "df.scaled",
        "pvalue.scaled",
        "cfi.robust",
        "tli.robust",
        "rmsea.robust",
        "rmsea.ci.lower.robust",
        "rmsea.ci.upper.robust",
        "srmr",
    ]

    def _get_fit_measures(fit: dict) -> dict:
        measures = lavaan.fitMeasures(fit, robjects.StrVector(fit_metrics))
        return dict(zip(measures.names, measures, strict=True))

    def _fit(constrain: list[str]) -> RS4:
        kwargs = {
            "model": model,
            "data": r_df,
            "group": "Nationality",
            "estimator": "MLR",
            "std_lv": True,
            "meanstructure": True,
        }

        if constrain:
            kwargs["group_equal"] = robjects.StrVector(constrain)

        return lavaan.cfa(**kwargs)

    fits = {
        "Configural": _fit([]),
        "Metric": _fit(["loadings"]),
        "Scalar": _fit(["loadings", "intercepts"]),
    }

    records = {}

    for name, fit in fits.items():
        converged = bool(lavaan.lavInspect(fit, "converged")[0])
        admissible = (
            bool(lavaan.lavInspect(fit, "post.check")[0]) if converged else False
        )

        record = {
            "converged": converged,
            "admissible": admissible,
            **{metric: float("nan") for metric in fit_metrics},
        }

        if converged:
            record.update(_get_fit_measures(fit))

        records[name] = record

        print(f"\n{name}")
        print("Converged:", converged)
        print("Admissible:", admissible)

        if converged:
            print({metric: record[metric] for metric in fit_metrics})

    results = pd.DataFrame.from_dict(records, orient="index")

    # Change relative to the preceding, less constrained model.
    results["delta_cfi"] = results["cfi.robust"].diff()
    results["delta_rmsea"] = results["rmsea.robust"].diff()

    comparisons = {}

    for unconstrained, constrained in [
        ("Configural", "Metric"),
        ("Metric", "Scalar"),
    ]:
        key = f"{unconstrained} -> {constrained}"

        valid = all(
            records[name]["converged"] and records[name]["admissible"]
            for name in [unconstrained, constrained]
        )

        if valid:
            comparisons[key] = lavaan.lavTestLRT(
                fits[unconstrained],
                fits[constrained],
                method="satorra.bentler.2001",
            )
        else:
            comparisons[key] = None
            print(f"\nSkipped {key}: estimation problem.")

    return results, fits, comparisons_to_pandas(comparisons)


def fit_parallel_efa_by_nationality(
    df: pd.DataFrame, cols: list[str]
) -> tuple[Any, Any]:
    """Fit parallel EFA to determine no. factors for each nationality group.

    Parameters
    ----------
    df : pd.DataFrame
        Input data
    cols : list[str]
        Columns to use for EFA

    Returns
    -------
    R DataFrame
        UK input data
    R DataFrame
        JP input data

    """
    df_uk = df[df[Col.META_SAMPLE] == "UK"]
    df_jp = df[df[Col.META_SAMPLE] == "JP"]

    with localconverter(robjects.default_converter + pandas2ri.converter):
        r_df_uk = robjects.conversion.py2rpy(df_uk[cols])
        r_df_jp = robjects.conversion.py2rpy(df_jp[cols])

    for r_df, nat in zip([r_df_uk, r_df_jp], ["UK", "JP"], strict=True):
        print(f"Nationality = {nat}")
        psych.fa_parallel(
            r_df,
            fa="fa",
            fm="minres",
            cor="cor",
        )
    return r_df_uk, r_df_jp


def fit_efa(
    r_df: RDataFrame,
    cols: list[str],
    n_factors: int = 3,
) -> tuple[ListVector, pd.DataFrame, pd.DataFrame]:
    """Fit exploratory factor analysis (EFA).

    Parameters
    ----------
    r_df : RDataFrame
        Input data
    cols : list[str]
        Columns to use
    n_factors : int, optional
        No. factors to fit, by default 3

    Returns
    -------
    ListVector
        EFA results
    pd.DataFrame
        Factor loadings
    pd.DataFrame
        Factor correlations

    """
    efa = psych.fa(
        r_df,
        nfactors=n_factors,
        fm="minres",
        rotate="oblimin",
    )

    loadings = np.asarray(efa.rx2("loadings"))
    efa_loadings = pd.DataFrame(
        loadings,
        index=cols,
        columns=[f"F{i + 1}" for i in range(loadings.shape[1])],
    )
    display(efa_loadings.round(3))

    phi = np.asarray(efa.rx2("Phi"))
    factor_correlations = pd.DataFrame(
        phi,
        columns=[f"F{i + 1}" for i in range(phi.shape[1])],
        index=[f"F{i + 1}" for i in range(phi.shape[0])],
    )
    display(factor_correlations.round(3))

    return efa, efa_loadings, factor_correlations


def fit_cfa(
    model: str,
    r_df: RDataFrame,
    estimator: str = "MLR",
    cols: list[str] | None = None,
) -> tuple[dict[Any, Any], Any, Any]:
    """Fit CFA.

    Parameters
    ----------
    model : str
        Model specification
    r_df : RDataFrame
        Input data
    estimator : str, optional
        Estimator to use ('MLR', 'WLSMV'), by default MLR
    cols : list[str] | None, optional
        Columns to use, only needed for WLMSV estimation

    Returns
    -------
    dict
        Model fit indices
    pd.DataFrame
        Factor loadings
    pd.DataFrame
        Factor correlations

    """
    print(model)

    kwargs = {
        "model": model,
        "data": r_df,
        "estimator": estimator,
        "std_lv": True,
    }

    if estimator == "WLSMV":
        kwargs["ordered"] = robjects.StrVector(cols)

    fit = lavaan.cfa(**kwargs)

    # Inspect model fit
    fit_measures = lavaan.fitMeasures(
        fit,
        robjects.StrVector(
            [
                "chisq.scaled",
                "df.scaled",
                "pvalue.scaled",
                "cfi.robust",
                "tli.robust",
                "rmsea.robust",
                "rmsea.ci.lower.robust",
                "rmsea.ci.upper.robust",
                "srmr",
            ]
        ),
    )
    fit_measures = dict(zip(fit_measures.names, fit_measures, strict=True))

    # Standardized factor loadings
    std_solution = lavaan.standardizedSolution(fit)
    with localconverter(robjects.default_converter + pandas2ri.converter):
        std_df = robjects.conversion.rpy2py(std_solution)
    loadings = std_df[std_df["op"] == "=~"]
    loadings[["lhs", "rhs", "est.std", "pvalue"]]

    # Latent factor correlations
    factor_correlations = std_df[
        (std_df["op"] == "~~") & (std_df["lhs"] != std_df["rhs"])
    ]

    return fit_measures, loadings, factor_correlations
