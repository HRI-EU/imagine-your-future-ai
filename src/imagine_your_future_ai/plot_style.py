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

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_hex

# Constants, based on https://www.elsevier.com/about/policies-and-standards/author/artwork-and-media-instructions
DC_WIDTH_IN = 7.4
SC_WIDTH_IN = 3.5
HC_WIDTH_IN = 5.5
FONT_MAIN = 7
LINE_WIDTH = 0.7

# Colors
COLORS = {
    "red_dark": "#CC0000",
    "red_muted": "#E06666",
    "teal_muted1": "#5DA5A4",
    "teal_muted2": "#4DB6AC",
    "teal_muted3": "#2F8F8F",
    "blue_muted1": "#4A6FA5",
    "blue_muted2": "#3B5B92",
    "blue_light": "#66B2E0",
    # More vibrant version of the palette
    "red_dark_vibrant": "#E53935",
    "red_muted_vibrant": "#F0625F",
    "teal_muted1_vibrant": "#26A69A",
    "teal_muted2_vibrant": "#00BFA5",
    "teal_muted3_vibrant": "#00897B",
    "blue_muted1_vibrant": "#3F72AF",
    "blue_muted2_vibrant": "#2C5AA0",
    "blue_light_vibrant": "#42A5F5",
    # Lighter version of the palette
    "red_dark_light": "#E57373",
    "red_muted_light": "#F4A6A6",
    "teal_muted1_light": "#8CC9C8",
    "teal_muted2_light": "#7FD4CB",
    "teal_muted3_light": "#66B3B3",
    "blue_muted1_light": "#7F9BC2",
    "blue_muted2_light": "#6F89B5",
    "blue_light_light": "#9DD1F0",
}

# Categorical palettes
PALETTES = {
    "cat_dark": [
        COLORS["red_dark"],
        COLORS["teal_muted3"],
        "#7A6C9D",  # muted purple
        "#C89B5A",  # muted ochre
        COLORS["blue_muted2"],
    ],
    "cat_light": [
        COLORS["red_dark_light"],
        COLORS["teal_muted3_light"],
        "#A899C2",  # lighter muted purple
        "#DDB97F",  # lighter muted ochre
        COLORS["blue_muted2_light"],
    ],
    "cat_vibrant": [
        COLORS["red_dark_vibrant"],
        COLORS["teal_muted3_vibrant"],
        "#7E57C2",  # vibrant muted purple
        "#D4A017",  # rich ochre/gold
        COLORS["blue_muted2_vibrant"],
    ],
}


# Colormap factory
def make_cmap(
    col1: str,
    col2: str | None = None,
    kind: str = "continuous",
    name: str = "custom",
    base: str = "#FFFFFF",
) -> LinearSegmentedColormap:
    """Create a matplotlib colormap."""
    if kind == "continuous":
        return LinearSegmentedColormap.from_list(name, [base, col1])
    if kind == "diverging":
        if col2 is None:
            msg = "col2 must be provided for diverging colormap"
            raise ValueError(msg)
        return LinearSegmentedColormap.from_list(name, [col2, base, col1])
    msg_0 = f"Unknown colormap type: {kind}"
    raise ValueError(msg_0)


# Predefined colormaps
CMAPS = {
    "cont_red": make_cmap(COLORS["red_dark"], name="cont_red"),
    "div_red_teal": make_cmap(
        COLORS["red_dark"], COLORS["teal_muted3"], kind="diverging", name="div_red_teal"
    ),
    "div_red_blue": make_cmap(
        COLORS["red_dark"], COLORS["blue_muted2"], kind="diverging", name="div_red_blue"
    ),
}


def register_custom_cmaps() -> None:
    """Register custom color maps with matplotlib.

    This allows to use colormaps by passing their names as strings to matplotlib
    plotting functions.
    """
    for cmap in CMAPS.values():
        try:
            mpl.colormaps.register(cmap)
        except ValueError:
            continue


def set_paper_style(
    font_size_main: int = FONT_MAIN,
    max_width_in: float = DC_WIDTH_IN,
    line_width: float = LINE_WIDTH,
    palette: str = "pastel",
    font: str = "Arial",
) -> dict:
    """Set shared plotting style for figures.

    Default parameters are tuned for paper figures.
    For presentations, change font_main to 12.

    Registers custom cmaps with Honda colors in matplotlib.

    Parameters
    ----------
    font_size_main : int, optional
        Font size for all text elements, legends and labels will be one
        unit smaller (for presentations use 14), by default FONT_MAIN
    max_width_in : float, optional
        Maximum width of generated figures, by default MAX_WIDTH_IN
    line_width : float, optional
        Line width for plots, by default LINE_WIDTH
    palette : str, optional
        Palette to use for plots, by default "pastel"
    font : str, optional
        Font for all text elements, by default "Arial"

    Returns
    -------
    dict
        Parameters for generating plots

    """
    register_custom_cmaps()

    sns.set_theme(
        context="paper",
        style="ticks",
        palette=palette,
        font_scale=1,
        color_codes=True,
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": [font],
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.size": font_size_main,
            "axes.labelsize": font_size_main,
            "axes.titlesize": font_size_main,
            "xtick.labelsize": font_size_main - 1,
            "ytick.labelsize": font_size_main - 1,
            "legend.fontsize": font_size_main - 1,
            "legend.title_fontsize": font_size_main - 1,
            "axes.linewidth": line_width,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.minor.size": 3,
            "ytick.minor.size": 3,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.minor.width": 0.8,
            "ytick.minor.width": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": line_width,
            "lines.markersize": 4,
        },
    )

    return {
        "max_width_in": max_width_in,
        "font_main": font_size_main,
        "line_width": line_width,
    }


def plot_colors_in_current_palette() -> None:
    """Print hex codes of colors in current palette."""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    hex_colors = [to_hex(c) for c in colors]
    print(hex_colors)

    _, ax = plt.subplots(figsize=(8, 1))
    for i, color in enumerate(hex_colors):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=color))
        ax.text(i + 0.5, 1.05, color, ha="center", va="bottom", fontsize=9, rotation=0)
    ax.set(xlim=[0, len(hex_colors)], ylim=[0, 1.2])
    ax.axis("off")
    plt.show()
