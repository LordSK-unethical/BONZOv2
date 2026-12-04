"""BONZO market-structure research package.

On Windows the package adds an application-local copy of the Microsoft C++
runtime (``vendor/msvc``) to the DLL search path.  This machine is a stripped
Windows 11 LTSC image without the system-wide VC++ redistributable, so Numba's
extension modules cannot load ``MSVCP140.dll`` otherwise.  The handle is kept
alive for the lifetime of the process because closing it removes the directory
from the search path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "0.1.0"

_DLL_HANDLE = None

if sys.platform == "win32":
    _vendor = Path(__file__).resolve().parents[2] / "vendor" / "msvc"
    if (_vendor / "msvcp140.dll").is_file():
        try:
            _DLL_HANDLE = os.add_dll_directory(str(_vendor))
        except (AttributeError, OSError):  # pragma: no cover - very old Windows
            _DLL_HANDLE = None
