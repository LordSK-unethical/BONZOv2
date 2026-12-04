"""Restore the application-local MSVC runtime needed by Numba on this image.

Windows 11 LTSC normally ships the Visual C++ runtime in System32.  This
particular image has neither the VC++ redistributable nor ``MSVCP140.dll``, so
``import numba`` fails with "DLL load failed".  Installing the redistributable
needs administrator rights, which the benchmark session does not have.

This script copies the Microsoft-signed x64 ``MSVCP140.dll`` that ships with
Microsoft Edge (or another Microsoft application) into ``vendor/msvc``.  The
package adds that directory with ``os.add_dll_directory`` before importing
Numba.  The change is local to the repository and can be undone by deleting
``vendor/msvc``.

Usage (from the repository root):

    .\\.venv\\Scripts\\python.exe BONZO\\scripts\\bootstrap_windows_runtime.py
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "vendor" / "msvc" / "msvcp140.dll"

# Microsoft Edge / WebView2 / Lenovo Vantage all carry a signed x64 copy.
CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application",
    r"C:\Program Files\Microsoft\Edge\Application",
    r"C:\Program Files (x86)\Microsoft\EdgeWebView\Application",
    r"C:\Program Files (x86)\Microsoft\EdgeCore",
    r"C:\Program Files (x86)\Microsoft\Edge\Application",
    r"C:\ProgramData\Lenovo\Vantage\Addins",
]


def machine_of(path: Path) -> int:
    with path.open("rb") as fh:
        head = fh.read(0x40)
        if head[:2] != b"MZ":
            return 0
        offset = struct.unpack_from("<I", head, 0x3C)[0]
        fh.seek(offset)
        sig = fh.read(6)
        if sig[:4] != b"PE\0\0":
            return 0
        return struct.unpack_from("<H", sig, 4)[0]


def find_candidates() -> list[Path]:
    found: list[Path] = []
    for raw in CANDIDATES:
        base = Path(raw)
        if not base.is_dir():
            continue
        if base.name == "Application":
            found.extend(sorted(base.glob("*/msvcp140.dll"), reverse=True))
        else:
            found.extend(sorted(base.rglob("msvcp140.dll")))
    # Only x64 (0x8664) images are useful for a 64-bit interpreter.
    return [p for p in found if machine_of(p) == 0x8664]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    if not sys.platform == "win32":
        print("not Windows; nothing to do")
        return 0

    if DEST.is_file():
        print(f"already present: {DEST}")
        print(f"sha256: {sha256(DEST)}")
        return 0

    candidates = find_candidates()
    if not candidates:
        print("No x64 msvcp140.dll found. Install the Microsoft VC++ redistributable:")
        print("  https://aka.ms/vs/17/release/vc_redist.x64.exe")
        return 1

    source = candidates[0]
    DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, DEST)
    print(f"copied: {source}")
    print(f"    to: {DEST}")
    print(f"sha256: {sha256(DEST)}")
    print("This is an application-local runtime shim; delete vendor/msvc to undo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
