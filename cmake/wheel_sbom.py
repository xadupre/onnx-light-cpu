"""Generate the wheel SBOM from the repository inventory."""

import json
import re
import sys
import tomllib
from pathlib import Path
from urllib.parse import quote

from packaging.version import Version


def write_wheel_sbom(
    project_root: Path, full_version: str, nanobind_version: str, output: Path
) -> None:
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    name = project["project"]["name"]
    version = str(Version(full_version))
    pypi_name = re.sub(r"[-_.]+", "-", name).lower()

    bom = json.loads((project_root / "sbom.cdx.json").read_text(encoding="utf-8"))
    bom["metadata"]["component"].update(
        name=name, version=version, purl=f"pkg:pypi/{pypi_name}@{quote(version, safe='')}"
    )
    for component in bom["components"]:
        if component["bom-ref"] == "nanobind":
            component.update(
                version=nanobind_version,
                purl=f"pkg:pypi/nanobind@{quote(nanobind_version, safe='')}",
            )
    output.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_wheel_sbom(
        Path(__file__).resolve().parents[1], sys.argv[1], sys.argv[2], Path(sys.argv[3])
    )
