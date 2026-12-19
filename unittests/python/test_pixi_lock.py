# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the committed Pixi dependency resolution."""

import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_pixi_lock_covers_all_environments_and_pins_onnx_light():
    lock_path = _ROOT / "pixi.lock"
    assert lock_path.is_file(), f"Missing {lock_path}; run pixi lock"
    lock = lock_path.read_text(encoding="utf-8")
    manifest = tomllib.loads((_ROOT / "pixi.toml").read_text(encoding="utf-8"))
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    (version,) = [
        requirement.removeprefix("onnx-light==")
        for requirement in project["project"]["dependencies"]
        if requirement.startswith("onnx-light==")
    ]

    # Read the environment and package records written by Pixi without a YAML dependency.
    environment_block, package_block = lock.split("\nenvironments:\n", 1)[1].split(
        "\npackages:\n", 1
    )
    environments = dict(
        re.findall(r"(?m)^  ([\w-]+):\n((?:    .*\n)*)", environment_block + "\n")
    )
    wheel_versions = dict(
        re.findall(
            r"(?m)^- pypi: (direct\+\S+)\n  name: onnx-light\n  version: (\S+)$", package_block
        )
    )
    assert environments.keys() == manifest["environments"].keys()

    for environment, block in environments.items():
        platforms = dict(re.findall(r"(?m)^      ([\w-]+):\n((?:      - .*\n)*)", block))
        assert platforms.keys() == set(manifest["workspace"]["platforms"]), environment
        for platform, packages in platforms.items():
            url = manifest["target"][platform]["pypi-dependencies"]["onnx-light"]["url"]
            wheel = f"direct+{url}"
            assert f"      - pypi: {wheel}" in packages.splitlines(), (environment, platform)
            assert wheel_versions.get(wheel) == version, (environment, platform, wheel)
