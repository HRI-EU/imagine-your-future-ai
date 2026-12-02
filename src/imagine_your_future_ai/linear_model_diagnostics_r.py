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

import numpy as np
import pandas as pd
import rpy2
from IPython.display import Image, display
from rpy2 import robjects as ro
from rpy2.robjects.lib import grdevices
from rpy2.robjects.packages import importr

stats = importr("stats")
base = importr("base")
car = importr("car")
lmtest = importr("lmtest")
sandwich = importr("sandwich")

# Diagnostics for an R lm() model from Python via rpy2
# Assumes you already fit an R model object named `m_full` (lm) in the R globalenv.


def r_plot_to_png(
    expr: str, width: int = 900, height: int = 650, res: int = 120
) -> None:
    """Render an R plotting expression to an in-memory PNG and display it."""
    with grdevices.render_to_bytesio(
        grdevices.png, width=width, height=height, res=res
    ) as b:
        ro.r(expr)
    display(Image(data=b.getvalue()))


def basic_diagnostic_plots(lm: rpy2.robjects.vectors.ListVector) -> None:
    """Generate basic diagnostic plots for fitted linear regression models.

    Plots residuals vs fitted, Q-Q, Scale-Location, Cook's distance as
    separate plots.

    Parameters
    ----------
    lm : rpy2.robjects.vectors.ListVector
        Fitted OLS model

    """
    ro.globalenv["lm"] = lm

    # Separate plots:
    r_plot_to_png("plot(lm, which=1)")  # Residuals vs fitted
    r_plot_to_png("plot(lm, which=2)")  # Normal Q-Q
    r_plot_to_png("plot(lm, which=3)")  # Scale-Location (heteroskedasticity)
    r_plot_to_png("plot(lm, which=4)")  # Cook's distance


def cooks_distance(lm: rpy2.robjects.vectors.ListVector) -> pd.DataFrame:
    """Calculate Cook's Distance for data samples.

    Calculate Cook's Distance for all samples from a fitted OLS model.
    Finally, a plot shows Cook's D plot with a reference line.

    Parameters
    ----------
    lm : rpy2.robjects.vectors.ListVector
        Fitted OLS model

    Returns
    -------
    pd.DataFrame
        Influence measures table (includes leverage, Cook's D, DFBETAs)

    """
    # Get influence matrix from R and create pandas DataFrame
    ro.globalenv["lm"] = lm
    infl_np = np.array(ro.r("influence.measures(lm)$infmat"))
    df_influence = pd.DataFrame(
        infl_np, columns=list(ro.r("colnames(influence.measures(lm)$infmat)"))
    )
    df_influence["row"] = ro.r("as.numeric(rownames(influence.measures(lm)$infmat))")

    # Cook's distance vector, leverage (hat values), DFBETAs matrix
    cooks = np.array(stats.cooks_distance(lm))
    hats = np.array(stats.hatvalues(lm))
    dfbetas = np.array(stats.dfbetas(lm))  # rows = cases, cols = coefficients

    # Common rules of thumb (use as flags, not strict thresholds)
    n = int(stats.nobs(lm)[0])
    p = int(base.length(stats.coef(lm))[0])  # number of coefficients incl intercept
    cook_thr = 4 / n
    hat_thr = 2 * p / n  # sometimes 3*p/n used as stricter threshold
    flag_cook = np.where(cooks > cook_thr)[0] + 1  # +1 for R 1-based row ids
    flag_hat = np.where(hats > hat_thr)[0] + 1

    print(f"N={n}, p={p}")
    print(
        f"Cook's D threshold ~ 4/N = {cook_thr:.4f}. "
        f"Flagged rows (1-based):\n\t{flag_cook.tolist()}"
    )
    print(
        f"Leverage threshold ~ 2p/N = {hat_thr:.4f}. "
        f"Flagged rows (1-based):\n\t{flag_hat.tolist()}"
    )

    # DFBETAs: often flag |DFBETA| > 2/sqrt(N)
    dfb_thr = 2 / np.sqrt(n)
    flag_dfb = np.where(np.abs(dfbetas) > dfb_thr)
    # Flag_dfb is (row_idx, col_idx), summarize by rows
    rows_flagged = sorted(set((flag_dfb[0] + 1).tolist()))
    print(
        f"DFBETAs threshold ~ 2/sqrt(N) = {dfb_thr:.4f}. Rows with any "
        f"flagged DFBETA:\n\t{rows_flagged}"
    )

    # Optional: show Cook's D plot with a reference line
    ro.r(f"cook_thr <- {cook_thr};")
    r_plot_to_png(
        "plot(cooks.distance(lm), type='h', ylab=\"Cook's distance\"); "
        "abline(h=cook_thr, lty=2)"
    )

    return df_influence


def refit_without_influential(
    lm: rpy2.robjects.vectors.ListVector,
    threshold: float | None = None,
) -> tuple[rpy2.robjects.vectors.ListVector, pd.DataFrame]:
    """Refit an unweighted OLS model after excluding high-Cook's-D cases."""
    model_data = stats.model_frame(lm)
    row_labels = list(base.rownames(model_data))
    n = len(row_labels)

    if threshold is None:
        threshold = 4 / n

    # Align distances with fitted observations, including after NA omission.
    cooks_r = stats.cooks_distance(lm)
    cooks_by_row = dict(zip(cooks_r.names, map(float, cooks_r), strict=True))
    cooks = np.array([cooks_by_row[row] for row in row_labels])

    removed = cooks > threshold

    influence = pd.DataFrame(
        {
            "row": row_labels,
            "cooks_d": cooks,
            "removed": removed,
        }
    )

    # R uses one-based row positions.
    keep = ro.IntVector((np.flatnonzero(~removed) + 1).tolist())
    reduced_data = model_data.rx(keep, True)

    refitted = stats.lm(
        stats.formula(lm),
        data=reduced_data,
        contrasts=lm.rx2("contrasts"),
    )

    print(f"Cook's D threshold: {threshold:.4f}")
    print(f"Removed {removed.sum()} of {n} observations.")
    print(f"Remaining N: {int(stats.nobs(refitted)[0])}")
    display(influence.loc[removed])

    return refitted, influence


def calculate_vifs(lm: rpy2.robjects.vectors.ListVector) -> None:
    """Calculate VIFs."""
    vifs = car.vif(lm)
    print("VIFs:", vifs)
    ro.globalenv["lm"] = lm
    vif_pred = ro.r("car::vif(lm, type = 'predictor')")
    print(vif_pred)


def test_heteroskedasticity(lm: rpy2.robjects.vectors.ListVector) -> None:
    """Test Heteroskedasticity and perform robust SE sensitivity check."""
    ro.globalenv["lm"] = lm

    # Robust SE (HC3 is a common choice). Compare classic vs robust:
    print("\nConventional standard errors (model-based SEs):")
    print(ro.r("lmtest::coeftest(lm)"))

    print("\nRobust standard errors (HC3):")
    print(
        ro.r("""
        lmtest::coeftest(
            lm, vcov. = sandwich::vcovHC(lm, type = "HC3")
        )
    """)
    )

    # Breusch-Pagan test
    bp = lmtest.bptest(lm)
    print("Breusch-Pagan test:")
    display(
        pd.DataFrame(
            {
                "Statistic": [float(bp.rx2("statistic")[0])],
                "df": [int(bp.rx2("parameter")[0])],
                "p_value": [float(bp.rx2("p.value")[0])],
            }
        )
    )


def hc3_block_test(
    lm_small: rpy2.robjects.vectors.ListVector,
    lm_large: rpy2.robjects.vectors.ListVector,
) -> None:
    """Test an added predictor block using HC3 robust standard errors."""
    test = ro.r("""
        function(small, large) {
            lmtest::waldtest(
                small, large,
                vcov = function(m) sandwich::vcovHC(m, type = "HC3"),
                test = "F"
            )
        }
    """)
    print(test(lm_small, lm_large))
