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
"""Tests for configuration loading and persistence, using temporary files only."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from imagine_your_future_ai.config import ConfigCategory, Configuration


@pytest.fixture
def config_document(tmp_path):
    return {
        "paths": {
            "data": str(tmp_path / "data" / "responses.csv"),
            "columns_file": str(tmp_path / "data" / "columns.csv"),
            "output": str(tmp_path / "nested" / "reports"),
            "log": str(tmp_path / "nested" / "logs"),
            "log_file": "analysis.log",
        },
        "title": "UK–Japan analysis",
        "seed": 42,
        "enabled": False,
        "optional": None,
        "items": ["ATI01", "ATI02"],
        "analysis": {"estimator": "MLR", "missing": "none", "alpha": 0.05},
    }


@pytest.fixture
def config_path(tmp_path, config_document):
    path = tmp_path / "configuration_ä.yml"
    path.write_text(
        yaml.safe_dump(config_document, allow_unicode=True), encoding="utf-8"
    )
    return path


@pytest.fixture
def config(config_path):
    return Configuration(str(config_path))


def test_paths_and_output_directories(config, config_path, config_document):
    paths = config_document["paths"]
    assert config.config_path == config_path
    assert config.data_path == Path(paths["data"])
    assert config.columns_file == Path(paths["columns_file"])
    assert config.output_path == Path(paths["output"])
    assert config.log_path == Path(paths["log"])
    assert config.log_name == "analysis.log"
    assert config.output_path.is_dir()
    assert config.log_path.is_dir()
    assert not config.data_path.exists()  # Input files are not created.
    assert not config.columns_file.exists()


def test_parses_scalars_lists_and_categories(config):
    assert config.title == "UK–Japan analysis"
    assert config.seed == 42
    assert config.enabled is False
    assert config.optional is None
    assert config.items == ["ATI01", "ATI02"]
    assert isinstance(config.analysis, ConfigCategory)
    assert config.analysis.estimator == "MLR"
    assert config.analysis.missing is None
    assert config.analysis.alpha == 0.05
    assert not hasattr(config, "paths")


def test_saved_yaml_is_safe_loadable_with_plain_paths_and_categories(
    config, config_path
):
    saved = yaml.safe_load(
        (config.output_path / "config.yml").read_text(encoding="utf-8")
    )
    assert saved["config_path"] == str(config_path)
    assert saved["data_path"] == str(config.data_path)
    assert saved["columns_file"] == str(config.columns_file)
    assert saved["output_path"] == str(config.output_path)
    assert saved["log_path"] == str(config.log_path)
    assert saved["log_name"] == "analysis.log"
    assert saved["title"] == "UK–Japan analysis"
    assert saved["analysis"] == {"estimator": "MLR", "missing": None, "alpha": 0.05}
    assert "paths" not in saved


def test_loading_does_not_rewrite_source(config, config_path, config_document):
    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == config_document


def test_existing_directories_and_snapshot_are_supported(config_path):
    first = Configuration(str(config_path))
    sentinel = first.output_path / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    second = Configuration(str(config_path))

    assert second.output_path.is_dir()
    assert second.log_path.is_dir()
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_explicit_save_records_attribute_changes(config):
    config.seed = 7
    config.analysis.alpha = 0.01
    config._save_config()

    saved = yaml.safe_load(
        (config.output_path / "config.yml").read_text(encoding="utf-8")
    )
    assert saved["seed"] == 7
    assert saved["analysis"]["alpha"] == 0.01


def test_relative_paths_are_relative_to_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "settings"
    folder.mkdir()
    path = folder / "config.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "data": "data.csv",
                    "columns_file": "columns.csv",
                    "output": "reports",
                    "log": "logs",
                    "log_file": "run.log",
                }
            }
        ),
        encoding="utf-8",
    )

    config = Configuration(str(path))

    assert config.data_path == Path("data.csv")
    assert (tmp_path / "reports" / "config.yml").is_file()
    assert (tmp_path / "logs").is_dir()
    assert not (folder / "reports").exists()


def test_only_first_yaml_document_is_used(config_path, config_document):
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write("\n---\nsecond_document: true\n")

    config = Configuration(str(config_path))

    assert config.seed == config_document["seed"]
    assert not hasattr(config, "second_document")


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Configuration(str(tmp_path / "missing.yml"))


def test_invalid_yaml(tmp_path):
    path = tmp_path / "invalid.yml"
    path.write_text("paths: [unterminated", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        Configuration(str(path))


@pytest.mark.parametrize("key", ["data", "columns_file", "output", "log", "log_file"])
def test_missing_required_path(config_document, tmp_path, key):
    del config_document["paths"][key]
    path = tmp_path / "missing_key.yml"
    path.write_text(yaml.safe_dump(config_document), encoding="utf-8")
    with pytest.raises(KeyError, match=key):
        Configuration(str(path))


def test_missing_paths_section(tmp_path):
    path = tmp_path / "missing_paths.yml"
    path.write_text("seed: 42\n", encoding="utf-8")
    with pytest.raises(KeyError, match="paths"):
        Configuration(str(path))


def test_as_dict_and_get(config):
    values = config.as_dict()
    assert isinstance(values["config_path"], Path)
    assert values["analysis"] == {"estimator": "MLR", "missing": None, "alpha": 0.05}
    assert config.get("seed") == 42
    assert config.get("missing") is None
    assert config.get("missing", "fallback") == "fallback"
    assert config.get("enabled", True) is False
    assert config.get("optional", "fallback") is None
    assert config.analysis.get("estimator") == "MLR"
    assert config.analysis.get("unknown", 10) == 10


@pytest.mark.parametrize("nested", [False, True])
def test_unknown_attribute_raises_attribute_error(config, nested):
    target = config.analysis if nested else config
    assert not hasattr(target, "unknown")
    with pytest.raises(AttributeError, match="unknown"):
        _ = target.unknown


@pytest.mark.parametrize("nested", [False, True])
def test_existing_attribute_update_is_logged(config, caplog, nested):
    target = config.analysis if nested else config
    with caplog.at_level(logging.INFO):
        target.new_setting = 1
        assert not caplog.records
        target.new_setting = 2
    assert target.new_setting == 2
    assert target.get("new_setting") == 2
    assert caplog.messages == ["Setting config value new_setting from 1 to 2"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("none", None), (None, None), ("None", "None"), ("", ""), (False, False), (0, 0)],
)
def test_category_none_conversion(value, expected):
    category = ConfigCategory({"value": value})
    assert category.value == expected
    assert type(category.value) is type(expected)


def test_category_dictionary_and_representation():
    category = ConfigCategory({"alpha": 1, "beta": "none"})
    assert category.as_dict() == {"alpha": 1, "beta": None}
    assert repr(category) == "ConfigCategory({'alpha': 1, 'beta': None})"
