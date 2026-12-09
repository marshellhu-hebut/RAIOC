"""Build a Python-only source archive from this directory."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="archive path outside this directory")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    output = Path(args.output).resolve()
    if output.is_relative_to(root):
        raise ValueError("write the archive outside the source directory")
    if output.exists():
        raise FileExistsError(output)
    unexpected = [
        path for path in root.rglob("*")
        if path.is_file() and path.suffix != ".py"
    ]
    if unexpected:
        raise ValueError(f"remove non-Python files before packaging: {unexpected}")

    sources = sorted(root.rglob("*.py"))
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("symbolic links are not allowed")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            archive.write(
                source,
                arcname=str(Path(root.name) / source.relative_to(root)),
            )
    with zipfile.ZipFile(output) as archive:
        if any(not name.endswith(".py") for name in archive.namelist()):
            raise AssertionError("archive contains a non-Python file")
        if archive.testzip() is not None:
            raise AssertionError("archive integrity check failed")
    print(f"Created {output} with {len(sources)} Python files")


if __name__ == "__main__":
    main()
