"""Check the Python environment before a run (mixed installations, torch / NCCL, versions).

    python -m drbert.env_check

Typical problem on clusters: a site module (e.g. IDRIS ``pytorch-gpu``) and a personal
venv/conda env active at the same time. Python then picks up packages of another Python
version (PYTHONPATH) and torch loads an older NCCL than the one it was built with
(LD_LIBRARY_PATH), e.g. ``libtorch_cuda.so: undefined symbol: ncclCommResume``.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

PACKAGES = ["torch", "transformers", "tokenizers", "numpy", "yaml"]


def foreign_python_paths(paths: Optional[List[str]] = None, version: Optional[str] = None) -> List[str]:
    """Entries of sys.path that belong to another Python version (e.g. lib/python3.11 under 3.12)."""
    version = version or f"{sys.version_info.major}.{sys.version_info.minor}"
    found = []
    for path in sys.path if paths is None else paths:
        match = re.search(r"python(\d+\.\d+)", path)
        if match and match.group(1) != version:
            found.append(path)
    return found


def torch_import_hint(message: str) -> Optional[str]:
    if "nccl" in message.lower():
        return ("torch finds an NCCL library older than the one it was built with: another libnccl, usually "
                "added to LD_LIBRARY_PATH by a loaded module (pytorch-gpu, nccl, cuda...), shadows the one "
                "installed with torch. Do not mix a module and a personal env: run `module purge` before "
                "activating the env (or set DRBERT_ENV for the SLURM scripts).")
    if "undefined symbol" in message or "cannot open shared object" in message:
        return ("a shared library loaded by torch does not match it: check LD_LIBRARY_PATH and the loaded "
                "modules (`module list`).")
    return None


def _nccl_resolution() -> List[str]:
    """Which libnccl the dynamic loader picks for this torch (Linux, without importing torch)."""
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return []
    lib = Path(list(spec.submodule_search_locations)[0]) / "lib" / "libtorch_cuda.so"
    if not lib.exists():
        return []
    try:
        out = subprocess.run(["ldd", str(lib)], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if "nccl" in line]


def main() -> int:
    problems: List[str] = []
    print(f"python         {sys.version.split()[0]}  {sys.executable}")
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH", "PYTHONUSERBASE", "PYTHONNOUSERSITE"):
        if os.environ.get(var):
            print(f"{var:<14} {os.environ[var]}")
    nccl_dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if "nccl" in d.lower()]
    if nccl_dirs:
        print(f"{'LD_LIBRARY_PATH':<14} NCCL entries: {', '.join(nccl_dirs)}")
    foreign = foreign_python_paths()
    if foreign:
        problems.append(
            f"sys.path holds packages of another Python version than {sys.version_info.major}."
            f"{sys.version_info.minor}: {', '.join(foreign)} (check PYTHONPATH and loaded modules)"
        )

    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - report any import failure
            message = f"{type(exc).__name__}: {exc}"
            problems.append(f"import {name} failed: {message}")
            hint = torch_import_hint(message) if name == "torch" or "torch" in message else None
            if hint:
                problems.append(hint)
                for line in _nccl_resolution():
                    problems.append(f"libnccl used by torch: {line}")
            continue
        version = getattr(module, "__version__", "?")
        print(f"{name:<14} {version:<12} {Path(module.__file__).parent}")

    torch = sys.modules.get("torch")
    if torch is not None:
        cuda = torch.cuda.is_available()
        line = f"cuda           available={cuda}"
        if cuda:
            line += f" devices={torch.cuda.device_count()} ({torch.cuda.get_device_name(0)}) cuda={torch.version.cuda}"
        try:
            nccl = torch.cuda.nccl.version()
            line += f" nccl={'.'.join(map(str, nccl)) if isinstance(nccl, tuple) else nccl}"
        except Exception:  # noqa: BLE001 - CPU-only builds
            pass
        print(line)

    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nEnvironment OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
