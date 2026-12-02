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

import os
from pathlib import Path

_r_dll_handles: list[os._AddedDllDirectory] = []


R_HOME = None


def set_r_home() -> None:

    if R_HOME is None:
        return

    r_home = Path(R_HOME)
    os.environ["R_HOME"] = str(r_home)

    directories = [p for p in (r_home / "bin" / "x64", r_home / "bin") if p.is_dir()]

    os.environ["PATH"] = os.pathsep.join(
        [str(p) for p in directories] + [os.environ.get("PATH", "")]
    )

    _r_dll_handles.extend(
        os.add_dll_directory(str(directory)) for directory in directories
    )
