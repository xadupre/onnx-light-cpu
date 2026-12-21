# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests the project dependency metadata."""

import re
import tomllib
from itertools import pairwise
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_project_version_consistency():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = metadata["project"]["version"]
    assert version == "0.2.17"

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
    pin = "onnx-light==0.2.16"
    assert pin in metadata["project"]["dependencies"]

    for path in ("README.md", "docs/getting_started.rst"):
        assert pin in (_ROOT / path).read_text(encoding="utf-8"), path


def test_changelog_release_sections():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    changelog = (_ROOT / "CHANGELOGS.md").read_text(encoding="utf-8")
    releases = changelog.split("\n## ")[1:]
    assert releases[0].startswith(f"[{metadata['project']['version']}]")
    for index, section in enumerate(releases):
        heading, _, body = section.partition("\n")
        if index == 0 and heading.endswith(" \u2013 Unreleased") and not body.strip():
            continue
        assert any(line.startswith("- ") for line in body.splitlines()), heading


def test_changelog_omits_redundant_version_updates():
    changelog = (_ROOT / "CHANGELOGS.md").read_text(encoding="utf-8")
    redundant_update = (
        r"^- (?:bump(?:ed)?|updated?|upgraded?) (?:the )?"
        r"(?:(?:project )?version to\b|Python dependency pin to\b|"
        r"minimum onnx-light dependency to\b|"
        r"(?:CI and release builds|development and AVX2 parity workflows) to\b)"
    )
    for line in changelog.splitlines():
        assert not re.search(redundant_update, line, re.IGNORECASE), line


def test_changelog_entries_do_not_wrap():
    changelog = (_ROOT / "CHANGELOGS.md").read_text(encoding="utf-8")
    for line, next_line in pairwise(changelog.splitlines()):
        if line.startswith("- "):
            assert not next_line.startswith((" ", "\t")), line


def test_builds_use_cmake_four_or_newer():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["tool"]["scikit-build"]["cmake"]["version"] == ">=4"
    assert "scikit-build-core>=0.8" in metadata["build-system"]["requires"]
    pixi = tomllib.loads((_ROOT / "pixi.toml").read_text(encoding="utf-8"))
    assert pixi["dependencies"]["cmake"] == ">=4"
    assert pixi["dependencies"]["scikit-build-core"] == ">=0.8"


def test_dev_dependencies_exclude_onnx_light_runtime():
    metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = metadata["project"]["optional-dependencies"]["dev"]
    onnx_light = [
        dependency for dependency in dependencies if dependency.startswith("onnx-light")
    ]

    assert not onnx_light
