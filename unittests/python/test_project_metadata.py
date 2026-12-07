# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests the project dependency metadata."""

import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_project_version_consistency():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = metadata["project"]["version"]
    assert version == "0.2.13"

    for path, pattern in (
        ("setup.py", r'version="([^"]+)"'),
        ("CMakeLists.txt", r"project\(onnx_light_cpu VERSION ([\d.]+)"),
        (
            "ml_cpu_compute/CMakeLists.txt",
            r"project\(ml_cpu_compute VERSION ([\d.]+)",
        ),
        ("onnx_light_cpu/__init__.py", r'__version__ = "([^"]+)"'),
    ):
        text = (_ROOT / path).read_text(encoding="utf-8")
        match = re.search(pattern, text)
        assert match is not None, path
        assert match.group(1) == version, path

    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"Current development version: **{version}**" in readme


def test_onnx_light_version_pin():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "onnx-light==0.2.12" in metadata["project"]["dependencies"]

    changelog = (_ROOT / "CHANGELOGS.md").read_text(encoding="utf-8")
    assert "minimum onnx-light dependency to 0.2.8" in changelog
    assert "[#1156](https://github.com/xadupre/onnx-light-cpu/issues/1156)" in changelog


def test_builds_use_cmake_four_or_newer():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["tool"]["scikit-build"]["cmake"]["version"] == ">=4"
    assert "scikit-build-core>=0.8" in metadata["build-system"]["requires"]
    pixi = tomllib.loads((_ROOT / "pixi.toml").read_text(encoding="utf-8"))
    assert pixi["dependencies"]["cmake"] == ">=4"
    assert pixi["dependencies"]["scikit-build-core"] == ">=0.8"


def test_changelog_release_sections():
    changelog = (_ROOT / "CHANGELOGS.md").read_text(encoding="utf-8")
    sections = dict(
        re.findall(r"^## \[(\d+\.\d+\.\d+(?:\.\d+)?)\](.*?)(?=^## \[|\Z)", changelog, re.M | re.S)
    )
    assert "Unreleased" in sections["0.2.13"]
    assert list(sections)[:10] == [
        "0.2.13",
        "0.2.12",
        "0.2.11",
        "0.2.9",
        "0.2.8",
        "0.2.7",
        "0.2.6",
        "0.2.5",
        "0.2.4",
        "0.2.3",
    ]
    assert "[#1198](https://github.com/xadupre/onnx-light-cpu/issues/1198)" in sections["0.2.13"]
    assert "2026-12-07" in sections["0.2.12"]
    assert "[#1192](https://github.com/xadupre/onnx-light-cpu/issues/1192)" in sections["0.2.12"]
    assert "`onnx-light==0.2.11`" in sections["0.2.11"]
    assert "[#1190](https://github.com/xadupre/onnx-light-cpu/issues/1190)" in sections["0.2.11"]
    assert "0.2.9" in sections["0.2.9"]
    assert "[#1158](https://github.com/xadupre/onnx-light-cpu/issues/1158)" in sections["0.2.9"]
    for number in (1182, 1183):
        assert (
            f"[#{number}](https://github.com/xadupre/onnx-light-cpu/pull/{number})"
            in sections["0.2.9"]
        ), number
    assert "0.2.8" in sections["0.2.8"]
    assert "[#1139](https://github.com/xadupre/onnx-light-cpu/issues/1139)" in sections["0.2.8"]
    assert "0.2.7" in sections["0.2.7"]
    assert "[#1106](https://github.com/xadupre/onnx-light-cpu/issues/1106)" in sections["0.2.7"]
    assert "0.2.6" in sections["0.2.6"]
    assert "[#1090](https://github.com/xadupre/onnx-light-cpu/issues/1090)" in sections["0.2.6"]
    assert "0.2.5" in sections["0.2.5"]
    assert "[#1083](https://github.com/xadupre/onnx-light-cpu/issues/1083)" in sections["0.2.5"]
    assert "onnx-light 0.2.4.1" in sections["0.2.4"]
    assert "[#1076](https://github.com/xadupre/onnx-light-cpu/issues/1076)" in sections["0.2.4"]
    for number in (
        893,
        915,
        922,
        923,
        924,
        925,
        932,
        933,
        934,
        935,
        941,
        942,
        943,
        947,
        952,
        953,
        955,
        956,
        961,
        963,
        965,
        1053,
        1059,
        1060,
        1063,
        1067,
        1069,
        1071,
        1073,
    ):
        assert (
            f"[#{number}](https://github.com/xadupre/onnx-light-cpu/pull/{number})"
            in sections["0.2.3"]
        ), number
    assert "pinned CI and release builds to 0.1.32" not in sections["0.2.3"]
    assert "2026-10-05" in sections["0.1.20"]
    assert all(f"#{number}" in sections["0.1.20"] for number in (853, 859, 860))
    assert "2026-10-05" in sections["0.1.19"]
    assert "#854" in sections["0.1.19"]
    assert "2026-10-05" in sections["0.1.18"]
    assert "#846" in sections["0.1.18"]
    assert "2026-10-02" in sections["0.1.17"]
    assert "2026-10-01" in sections["0.1.16"]


def test_dev_dependencies_exclude_onnx_light_runtime():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = metadata["project"]["optional-dependencies"]["dev"]
    onnx_light = [
        dependency for dependency in dependencies if dependency.startswith("onnx-light")
    ]

    assert not onnx_light
