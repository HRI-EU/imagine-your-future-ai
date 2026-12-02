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

import logging
import pathlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from yaml.dumper import Dumper
    from yaml.nodes import ScalarNode


class Configuration:
    """Data processing and analysis configuration."""

    def __init__(self, config_path: str) -> None:
        """Read in data processing and analysis configuration.

        Manage configuration for data processing and data analysis.

        Parameters
        ----------
        config_path : str
            Path to yaml config file

        """
        self.config_path = Path(config_path)
        with self.config_path.open(encoding="utf-8") as f:
            config_dict = next(iter(yaml.safe_load_all(f)))
            print(config_dict["paths"])

        self._add_output_paths(config_dict)
        self._parse_config_dict(config_dict)
        self._save_config()

    def _add_output_paths(self, config_dict: dict) -> None:
        self.data_path = Path(config_dict["paths"]["data"])

        self.columns_file = Path(config_dict["paths"]["columns_file"])
        self.output_path = Path(config_dict["paths"]["output"])
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(config_dict["paths"]["log"])
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.log_name = config_dict["paths"]["log_file"]

        del config_dict["paths"]

    def _parse_config_dict(self, config_dict: dict) -> None:
        for k, v in config_dict.items():
            if isinstance(v, dict):
                setattr(self, k, ConfigCategory(v))
            else:
                setattr(self, k, v)

    def _save_config(self) -> None:
        def path_representer(
            dumper: Dumper,
            data: pathlib.PosixPath | pathlib.WindowsPath | pathlib.Path,
        ) -> ScalarNode:
            return dumper.represent_scalar("tag:yaml.org,2002:str", str(data))

        yaml.add_representer(pathlib.PosixPath, path_representer)
        yaml.add_representer(pathlib.WindowsPath, path_representer)
        with self.output_path.joinpath("config.yml").open("w") as outfile:
            yaml.dump(self.as_dict(), outfile, default_flow_style=False)

    def as_dict(self) -> dict:
        d = {}
        for k, v in vars(self).items():
            if isinstance(v, ConfigCategory):
                d[k] = getattr(self, k).as_dict()
            else:
                d[k] = v
        return d

    def get(self, key: str, default: Any | None = None) -> Any | None:  # noqa: ANN401
        d = self.as_dict()
        return d.get(key, default)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        # This is the officially recommended way to model dynamic attribute
        # containers in mypy.
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:  # noqa: ANN401
        if hasattr(self, name):
            logging.info(  # noqa: LOG015
                "Setting config value %s from %s to %s",
                name,
                getattr(self, name),
                value,
            )
        self.__dict__[name] = value
        object.__setattr__(self, name, value)


class ConfigCategory(Configuration):
    def __init__(self, category_properties: dict) -> None:
        for k, v in category_properties.items():
            if v == "none":
                v = None  # noqa: PLW2901
            setattr(self, k, v)

    def as_dict(self) -> dict:
        return self.__dict__

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({vars(self)})"
