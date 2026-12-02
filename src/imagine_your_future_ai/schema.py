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
"""Data schema.

Provides column names, column groups, mappings for variable categories, and
item labels.

"""

# ruff: noqa: RUF012
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


class Col:
    # Meta information
    META_ID = "ID"
    META_SCENARIO = "AI Type"
    META_SAMPLE = "Region"
    META_TOTAL_TIME = "ResponseTime_Total"

    # Outliers
    OUTLIERS_CARELESS = "CarelessResponder"

    # AI Embodiment
    EMBODIMENT_ROLE = "SoPerc_Tool"
    EMBODIMENT_PICTURE = "SoPerc_Pic"
    EMBODIMENT_AI_GENDER = "SoPerc_Gender"

    # Demographics
    DEMOGR_GENDER = "Demographics_Gender"
    DEMOGR_AGE = "Demographics_Age"
    DEMOGR_NAT = "Demographics_Nationality"
    DEMOGR_NAT_OTHER = "Demographics_Nationality_other"
    DEMOGR_RESID = "Demographics_Residence"
    DEMOGR_RESID_OTHER = "Demographics_Residence_other"
    DEMOGR_LIVED = "Demographics_Lived"
    DEMOGR_LIVED_OTHER = "Demographics_Lived_other"

    # Timing
    TIMING_QUAL = "ResponseTime_Qualitative_Items"
    TIMING_TOTAL = "ResponseTime_Total"
    TIMING_STORY = "ResponseTime_Story Depiction and Dialogue"
    TIMING_STORY_END = "ResponseTime_End of Story"

    # Other scales aggregates
    ATI_AGG = "Agg_ATI"
    ATI_REVISED_AGG = "Agg_ATI_Revised"
    SDT_AUT_AGG = "Agg_SDT_Aut"
    SDT_COMP_AGG = "Agg_SDT_Comp"
    SDT_REL_AGG = "Agg_SDT_Rel"
    SDT_REL_OTHERS_AGG = "Agg_SDT_Rel_Others"
    SDT_REL_AI_AGG = "Agg_SDT_Rel_AI"
    TP_AGG = "Agg_TeamingPerc"
    TP_REVISED_AGG = "Agg_TeamingPerc_Revised"
    TP_TEAM_AGG = "Agg_TeamingPerc_Team"
    TP_SELF_AGG = "Agg_TeamingPerc_Self"
    TP_PARTNER_AGG = "Agg_TeamingPerc_Partner"

    # SDT items
    SDT01 = "SDT_Comp_SDT01"
    SDT02 = "SDT_Comp_SDT02"
    SDT03 = "SDT_Aut_SDT03"
    SDT04 = "SDT_Aut_SDT04"
    SDT05 = "SDT_Aut_SDT05"
    SDT06 = "SDT_Comp_SDT06"
    SDT07 = "SDT_Aut_SDT07"
    SDT08 = "SDT_Comp_SDT08"
    SDT09 = "SDT_Aut_SDT09"
    SDT10 = "SDT_Comp_SDT10"
    SDT11 = "SDT_Comp_SDT11"
    SDT12 = "SDT_Aut_SDT12"
    SDT13 = "SDT_Rel_Others_SDT13"
    SDT14 = "SDT_Rel_Others_SDT14"
    SDT15 = "SDT_Rel_Others_SDT15"
    SDT16 = "SDT_Rel_Others_SDT16"
    SDT17 = "SDT_Rel_AI_SDT17"
    SDT18 = "SDT_Rel_AI_SDT18"
    SDT19 = "SDT_Rel_AI_SDT19"
    SDT20 = "SDT_Rel_AI_SDT20"

    # Teaming Perception items
    TP01 = "TeamingPerc_Team_TP01"
    TP02 = "TeamingPerc_Team_TP02"
    TP03 = "TeamingPerc_Team_TP03"
    TP04 = "TeamingPerc_Self_TP04"
    TP05 = "TeamingPerc_Self_TP05"
    TP06 = "TeamingPerc_Self_TP06"
    TP07 = "TeamingPerc_Partner_TP07"
    TP08 = "TeamingPerc_Partner_TP08"
    TP09 = "TeamingPerc_Partner_TP09"

    # ATI
    ATI01 = "ATI_ATI01"
    ATI02 = "ATI_ATI02"
    ATI03 = "ATI_ATI03"
    ATI04 = "ATI_ATI04"
    ATI05 = "ATI_ATI05"
    ATI06 = "ATI_ATI06"
    ATI07 = "ATI_ATI07"
    ATI08 = "ATI_ATI08"
    ATI09 = "ATI_ATI09"

    # AI Experience
    AIExp1 = "AIExp_AIExp1"
    AIExp2 = "AIExp_AIExp2"


class Nationality:
    UK = "UK"
    JP = "JP"


class AIType:
    MEDAIDE = "MEDAIDE"
    HOMAIDE = "HOMAIDE"


class Mappings:
    GENDER = {"Male": 1, "Female": 2, "Other": 3, "No answer": 4}
    NATIONALITY = {"UK": 1, "Japanese": 2, "Irish": 3}
    LIKERT_SCALE_6 = {
        "Completely disagree": 1,
        "Largely disagree": 2,
        "Slightly disagree": 3,
        "Slightly agree": 4,
        "Largely agree": 5,
        "Completely agree": 6,
    }
    LIKERT_SCALE_7 = {
        "Strongly disagree": 1,
        "Disagree": 2,
        "Slightly disagree": 3,
        "Neither agree nor disagree": 4,
        "Slightly agree": 5,
        "Agree": 6,
        "Strongly agree": 7,
    }


class ColGroups:
    @staticmethod
    def by_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
        return [c for c in df.columns if c.startswith(prefix)]

    @staticmethod
    def embodiment(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "SoPerc")

    @staticmethod
    def sdt(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "SDT")

    @staticmethod
    def sdt_rel(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "SDT_Rel")

    @staticmethod
    def sdt_rel_others(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "SDT_Rel_Others")

    @staticmethod
    def sdt_rel_ai(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "SDT_Rel_AI")

    @staticmethod
    def sdt_aut(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "SDT_Aut")

    @staticmethod
    def sdt_comp(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "SDT_Comp")

    @staticmethod
    def tp(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "TeamingPerc")

    @staticmethod
    def tp_revised(df: pd.DataFrame) -> list[str]:
        cols = ColGroups.by_prefix(df, "TeamingPerc")
        cols.remove(Col.TP08)
        return cols

    @staticmethod
    def tp_team(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "TeamingPerc_Team")

    @staticmethod
    def tp_self(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "TeamingPerc_Self")

    @staticmethod
    def tp_partner(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "TeamingPerc_Partner")

    @staticmethod
    def ati(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "ATI")

    @staticmethod
    def ati_revised() -> list[str]:
        return [Col.ATI01, Col.ATI02, Col.ATI04, Col.ATI05]

    @staticmethod
    def ai_exp(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "AIExp")

    @staticmethod
    def agg(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "Agg")

    @staticmethod
    def demographics(df: pd.DataFrame) -> list[str]:
        return ColGroups.by_prefix(df, "Demographics")
