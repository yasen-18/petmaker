"""Gather the licence texts of everything PetMaker ships, for build\\licenses.

Usage: python packaging/collect_licenses.py OUTPUT_FOLDER
Offline: copies texts from the installed packages and the Python install.
"""
from __future__ import annotations

import importlib.metadata as md
import shutil
import sys
from pathlib import Path, PurePosixPath

NOTICE = """PetMaker - third-party software

PetMaker includes the following software. Their licences are in this folder.

  Qt 6 and PySide6 / Shiboken6   LGPL-3.0 (The Qt Company)   https://www.qt.io
      PetMaker uses Qt unmodified, as separate DLL files inside the app folder,
      which you may replace with your own build. Source: https://download.qt.io
  Python {py}                    PSF License                 https://www.python.org
  NumPy                          BSD-3-Clause                https://numpy.org
  Pillow                         MIT-CMU                     https://python-pillow.org
  ONNX Runtime                   MIT (Microsoft)             https://onnxruntime.ai
  FlatBuffers                    Apache-2.0                  https://github.com/google/flatbuffers
  Protocol Buffers               BSD-3-Clause                https://github.com/protocolbuffers/protobuf
  packaging                      Apache-2.0 or BSD-2-Clause  https://github.com/pypa/packaging
  U-2-Net "u2netp" model         Apache-2.0                  https://github.com/xuebinqin/U-2-Net
      Qin, Zhang, Huang, Dehghan, Zaiane, Jagersand: "U2-Net: Going Deeper with
      Nested U-Structure for Salient Object Detection", Pattern Recognition 2020.
      The ONNX export used is the one published by the rembg project.

{missing}"""

DISTS = {"numpy": "NumPy", "pillow": "Pillow", "onnxruntime": "ONNXRuntime", "flatbuffers": "FlatBuffers",
         "protobuf": "Protobuf", "packaging": "packaging"}
KEYWORDS = ("LICEN", "COPYING", "NOTICE")
URLS = {
    "LGPL-3.0.txt": "https://www.gnu.org/licenses/lgpl-3.0.txt",
    "GPL-3.0.txt": "https://www.gnu.org/licenses/gpl-3.0.txt",
    "Apache-2.0.txt": "https://www.apache.org/licenses/LICENSE-2.0.txt",
}


def dist_licence_files(dist: str) -> list[tuple[Path, PurePosixPath]]:
    """(installed file, tidy relative name) for each licence file of a package."""
    try:
        files = md.distribution(dist).files or []
    except md.PackageNotFoundError:
        return []
    found = []
    for f in files:
        if not any(k in f.name.upper() for k in KEYWORDS):
            continue
        path = Path(f.locate())
        if not path.is_file():
            continue
        parts = list(PurePosixPath(str(f)).parts)
        if parts and parts[0].endswith(".dist-info"):
            parts = parts[1:]
        if parts and parts[0] == "licenses":
            parts = parts[1:]
        found.append((path, PurePosixPath(*parts)))
    return found


def find_text(roots: list[Path], must: tuple[str, ...], must_not: tuple[str, ...] = ()) -> Path | None:
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not any(k in path.name.upper() for k in ("LICEN", "COPYING", "GPL")):
                continue
            try:
                if not path.is_file() or path.stat().st_size > 120_000:
                    continue
                head = path.read_text(encoding="utf-8", errors="ignore")[:600]
            except OSError:
                continue
            if all(m in head for m in must) and not any(m in head for m in must_not):
                return path
    return None


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/licenses")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    copied = 0
    for dist, folder in DISTS.items():
        for src, rel in dist_licence_files(dist):
            dest = out / folder / Path(*rel.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            copied += 1

    py_license = Path(sys.base_prefix) / "LICENSE.txt"
    singles: dict[str, Path | None] = {"Python-LICENSE.txt": py_license if py_license.is_file() else None}
    roots = [Path(p) for p in sys.path if p.endswith("site-packages")] + [Path(sys.base_prefix)]
    singles["Apache-2.0.txt"] = next((s for s, r in dist_licence_files("packaging") if r.name == "LICENSE.APACHE"), None)
    singles["LGPL-3.0.txt"] = find_text(roots, ("GNU LESSER GENERAL PUBLIC LICENSE", "Version 3, 29 June 2007"))
    singles["GPL-3.0.txt"] = find_text(roots, ("GNU GENERAL PUBLIC LICENSE", "Version 3, 29 June 2007"), ("LESSER",))

    missing = [name for name, src in singles.items() if src is None]
    for name, src in singles.items():
        if src is not None:
            shutil.copyfile(src, out / name)
            copied += 1
    missing_text = ""
    if missing:
        missing_text = "Not found on the build machine (read them online):\n" + "\n".join(
            f"  {name}: {URLS.get(name, 'see the project website above')}" for name in missing) + "\n"
    (out / "THIRD-PARTY-NOTICES.txt").write_text(
        NOTICE.format(py=".".join(map(str, sys.version_info[:3])), missing=missing_text), encoding="utf-8")
    print(f"licences: {copied} files copied to {out}" + (f"; missing: {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
