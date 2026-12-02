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
"""Unit tests for imagine_your_future_ai.load_data; no R or study data needed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from imagine_your_future_ai import load_data as sut


@pytest.fixture
def groups(monkeypatch):
    """Isolate this module from the schema's column-selection implementation."""
    selectors = {
        "ati": ["ati1", "ati2", "ati3", "ati4", "ati5"],
        "ati_revised": ["ati1", "ati2", "ati4", "ati5"],
        "tp": [f"tp{i}" for i in range(1, 10)],
        "tp_revised": [f"tp{i}" for i in range(1, 10) if i != 8],
        "tp_team": ["tp1", "tp2", "tp3"],
        "tp_self": ["tp4", "tp5", "tp6"],
        "tp_partner": ["tp7", "tp8", "tp9"],
        "sdt_aut": ["aut1", "aut2"],
        "sdt_comp": ["comp1", "comp2"],
        "sdt_rel": ["rel1", "rel2", "rel3", "rel4"],
        "sdt_rel_ai": ["rel1", "rel2"],
        "sdt_rel_others": ["rel3", "rel4"],
        "ai_exp": ["exp1"],
    }
    for name, columns in selectors.items():
        monkeypatch.setattr(
            sut.ColGroups,
            name,
            lambda df=None, columns=columns: columns.copy(),
        )
    return selectors


def test_map_responses_and_preserve_missing_values(groups, monkeypatch):
    monkeypatch.setattr(sut.Mappings, "LIKERT_SCALE_6", {"low": 1, "high": 6})
    monkeypatch.setattr(sut.Mappings, "GENDER", {"woman": "1", "man": "2"})
    monkeypatch.setattr(sut.Mappings, "NATIONALITY", {"UK": "1", "JP": "2"})
    response_columns = groups["ati"] + groups["tp"] + groups["ai_exp"]
    df = pd.DataFrame({c: ["low", "high", None, "unknown"] for c in response_columns})
    df[sut.Col.DEMOGR_GENDER] = ["woman", "man", None, "unknown"]
    df[sut.Col.DEMOGR_NAT] = ["UK", "JP", None, "unknown"]
    df["unrelated"] = [10, 20, 30, 40]

    result = sut.map_responses_to_int(df)

    assert result is df  # The documented implementation mutates its input.
    for column in response_columns:
        assert_series_equal(
            result[column],
            pd.Series([1, 6, pd.NA, pd.NA], dtype="Int64", name=column),
        )
    for column in [sut.Col.DEMOGR_GENDER, sut.Col.DEMOGR_NAT]:
        assert_series_equal(
            result[column],
            pd.Series([1, 2, pd.NA, pd.NA], dtype="Int64", name=column),
        )
    assert result["unrelated"].tolist() == [10, 20, 30, 40]


@pytest.fixture
def scale_items(groups):
    values = {
        "aut1": 1,
        "aut2": 3,
        "comp1": 2,
        "comp2": 6,
        "rel1": 1,
        "rel2": 3,
        "rel3": 5,
        "rel4": 7,
        "ati1": 1,
        "ati2": 2,
        "ati3": 6,
        "ati4": 4,
        "ati5": 5,
        **dict(zip(groups["tp"], [1, 2, 3, 4, 5, 6, 1, 6, 2], strict=True)),
    }
    return pd.DataFrame([values], index=[42], dtype=float)


def test_all_scale_aggregates(scale_items):
    original = scale_items.copy(deep=True)
    result = sut.generate_scale_aggregates(scale_items)
    expected = {
        sut.Col.SDT_AUT_AGG: 2,
        sut.Col.SDT_COMP_AGG: 4,
        sut.Col.SDT_REL_AGG: 4,
        sut.Col.SDT_REL_OTHERS_AGG: 6,
        sut.Col.SDT_REL_AI_AGG: 2,
        sut.Col.ATI_AGG: 18 / 5,
        sut.Col.ATI_REVISED_AGG: 3,
        sut.Col.TP_AGG: 30 / 9,
        sut.Col.TP_REVISED_AGG: 3,
        sut.Col.TP_TEAM_AGG: 2,
        sut.Col.TP_SELF_AGG: 5,
        sut.Col.TP_PARTNER_AGG: 3,
    }
    assert result is scale_items
    for column, value in expected.items():
        assert result.loc[42, column] == pytest.approx(value)
    assert_frame_equal(result[original.columns], original)


def test_aggregates_skip_missing_and_leave_empty_scales_missing(scale_items, groups):
    scale_items.loc[42, "aut1"] = np.nan
    scale_items.loc[42, groups["ati_revised"]] = np.nan

    result = sut.generate_scale_aggregates(scale_items)

    assert result.loc[42, sut.Col.SDT_AUT_AGG] == 3
    assert result.loc[42, sut.Col.ATI_AGG] == 6
    assert pd.isna(result.loc[42, sut.Col.ATI_REVISED_AGG])


def test_center_numeric_columns_preserving_input_and_other_columns():
    df = pd.DataFrame(
        {
            "integer": [1, 2, 3],
            "float": [1.0, np.nan, 5.0],
            "nullable": pd.Series([1, pd.NA, 4], dtype="Int64"),
            "constant": [7, 7, 7],
            "empty": [np.nan, np.nan, np.nan],
            "text": ["UK", "JP", "UK"],
            "category": pd.Categorical(["a", "b", "a"]),
            "flag": [True, False, True],
        },
        index=[0, 1, 2],
    )
    original = df.copy(deep=True)

    result = sut.center_data(df)

    assert result is not df
    assert_frame_equal(df, original)
