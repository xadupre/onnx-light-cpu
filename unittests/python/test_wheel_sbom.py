import json
import runpy
import shutil
import tomllib
from pathlib import Path
from zipfile import ZipFile

_ROOT = Path(__file__).resolve().parents[2]
_INVENTORY = _ROOT / "sbom.cdx.json"
_write_wheel_sbom = runpy.run_path(str(_ROOT / "cmake/wheel_sbom.py"))["write_wheel_sbom"]
_read_wheel_sbom = runpy.run_path(str(_ROOT / ".github/scripts/check_wheel_sbom.py"))[
    "read_wheel_sbom"
]


def test_inventory_tracks_external_onnx_light_pin():
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pin = next(
        req.split("==")[1] for req in project["dependencies"] if req.startswith("onnx-light==")
    )
    inventory = json.loads(_INVENTORY.read_text(encoding="utf-8"))
    root_ref = inventory["metadata"]["component"]["bom-ref"]
    root_dependencies = next(dep for dep in inventory["dependencies"] if dep["ref"] == root_ref)
    assert f"pkg:pypi/onnx-light@{pin}" in root_dependencies["dependsOn"]
    assert "onnx-light" not in {component["name"] for component in inventory["components"]}


def test_embed_and_check_full_wheel_identity(tmp_path):
    template = tmp_path / _INVENTORY.name
    shutil.copyfile(_INVENTORY, template)
    original = template.read_bytes()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "Example_Package"\n', encoding="utf-8"
    )
    output = tmp_path / "wheel.cdx.json"
    _write_wheel_sbom(tmp_path, "1.02.3rc1+local", "3.1.0", output)

    expected = json.loads(original)
    expected["metadata"]["component"].update(
        name="Example_Package",
        version="1.2.3rc1+local",
        purl="pkg:pypi/example-package@1.2.3rc1%2Blocal",
    )
    next(c for c in expected["components"] if c["name"] == "nanobind").update(
        version="3.1.0", purl="pkg:pypi/nanobind@3.1.0"
    )
    assert json.loads(output.read_bytes()) == expected
    assert template.read_bytes() == original

    wheel = tmp_path / "example_package-1.2.3rc1+local-1test-py3-none-any.whl"
    dist = "example_package-1.2.3rc1+local.dist-info"
    for version, should_match in [("1.2.3rc1+local", True), ("1.2.3rc1", False)]:
        with ZipFile(wheel, "w") as archive:
            archive.writestr(f"{dist}/METADATA", f"Name: Example_Package\nVersion: {version}\n")
            archive.write(output, f"{dist}/sboms/sbom.cdx.json")
        try:
            assert _read_wheel_sbom(wheel) == output.read_bytes()
        except ValueError as exc:
            assert not should_match
            assert "expected SBOM identity" in str(exc)
        else:
            assert should_match
