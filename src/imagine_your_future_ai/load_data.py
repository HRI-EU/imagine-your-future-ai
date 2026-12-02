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

from .schema import Col, ColGroups, Mappings

if TYPE_CHECKING:
    from .config import Configuration


def map_responses_to_int(df: pd.DataFrame) -> pd.DataFrame:
    """Map string labels to integers."""
    for c in ColGroups.ati(df):
        df[c] = df[c].map(Mappings.LIKERT_SCALE_6).astype("Int64")

    for c in ColGroups.tp(df):
        df[c] = df[c].map(Mappings.LIKERT_SCALE_6).astype("Int64")

    for c in ColGroups.ai_exp(df):
        df[c] = df[c].map(Mappings.LIKERT_SCALE_6).astype("Int64")

    df[Col.DEMOGR_GENDER] = (
        df[Col.DEMOGR_GENDER].map(Mappings.GENDER).astype(float).astype("Int64")
    )
    df[Col.DEMOGR_NAT] = (
        df[Col.DEMOGR_NAT].map(Mappings.NATIONALITY).astype(float).astype("Int64")
    )
    return df


def generate_scale_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate (sub-)scales into single scores.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw data

    Returns
    -------
    pandas.DataFrame
        Data with aggregated scores

    """
    df.loc[:, Col.SDT_AUT_AGG] = df[ColGroups.sdt_aut(df)].mean(axis=1)
    df.loc[:, Col.SDT_COMP_AGG] = df[ColGroups.sdt_comp(df)].mean(axis=1)
    df.loc[:, Col.SDT_REL_AGG] = df[ColGroups.sdt_rel(df)].mean(axis=1)
    df.loc[:, Col.SDT_REL_OTHERS_AGG] = df[ColGroups.sdt_rel_others(df)].mean(axis=1)
    df.loc[:, Col.SDT_REL_AI_AGG] = df[ColGroups.sdt_rel_ai(df)].mean(axis=1)
    df.loc[:, Col.ATI_AGG] = df[ColGroups.ati(df)].mean(axis=1)
    df.loc[:, Col.ATI_REVISED_AGG] = df[ColGroups.ati_revised()].mean(axis=1)
    df.loc[:, Col.TP_AGG] = df[ColGroups.tp(df)].mean(axis=1)
    df.loc[:, Col.TP_REVISED_AGG] = df[ColGroups.tp_revised(df)].mean(axis=1)
    df.loc[:, Col.TP_TEAM_AGG] = df[ColGroups.tp_team(df)].mean(axis=1)
    df.loc[:, Col.TP_SELF_AGG] = df[ColGroups.tp_self(df)].mean(axis=1)
    df.loc[:, Col.TP_PARTNER_AGG] = df[ColGroups.tp_partner(df)].mean(axis=1)
    return df


def load_preprocessed_data(
    cfg: Configuration,
    remove_careless_reponders: bool = True,
    quant_items_to_int: bool = False,
    aggregate_scales: bool = False,
    center: bool = False,
) -> pd.DataFrame:
    """Load preprocessed data frame from disk."""
    df = pd.read_csv(cfg.data_path, sep=",")
    df[Col.META_TOTAL_TIME] = df[Col.META_TOTAL_TIME].div(60)
    if remove_careless_reponders:
        print(f"Dropping {df[Col.OUTLIERS_CARELESS].sum():d} careless responders")
        df = df.drop(df[df[Col.OUTLIERS_CARELESS]].index)
    if aggregate_scales and not quant_items_to_int:
        msg = (
            "Scale aggregation requires integer representations of "
            "responses, set also quant_items_to_int=True"
        )
        raise RuntimeError(msg)
    if quant_items_to_int:
        df = map_responses_to_int(df)
    if aggregate_scales:
        df = generate_scale_aggregates(df)
    if center:
        return center_data(df)
    return df


def center_data(df: pd.DataFrame) -> pd.DataFrame:
    """Mean-center all numerical columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data

    Returns
    -------
    pd.DataFrame
        Mean-centered data

    """
    df_centered = df.copy()
    numeric_cols = df_centered.select_dtypes(include=[np.number]).columns
    df_centered[numeric_cols] = (
        df_centered[numeric_cols] - df_centered[numeric_cols].mean()
    )
    return df_centered
