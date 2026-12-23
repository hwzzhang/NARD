"""Compile the standalone solver during install or via python -m nard.build_fortran."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile


def build(destination):
    source = Path(__file__).resolve().parent / "_vendor"
    compiler = shlex.split(os.environ.get("FC", "gfortran"))
    if not compiler or not shutil.which(compiler[0]):
        raise RuntimeError("NARD requires gfortran to build from source. Install it or set FC.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Use the destination filesystem so the final replacement is atomic.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="nard-fortran-") as tmp:
        output = Path(tmp) / "glassofast.so"
        subprocess.run(compiler + [
            "-O3", "-fPIC", "-shared", str(source / "glassofast.f90"),
            str(source / "bridge.f90"), "-o", str(output),
        ], check=True)
        output.chmod(0o644)
        output.replace(destination)


def main():
    destination = Path(__file__).resolve().parent / "_vendor" / "glassofast.so"
    build(destination)
    print(destination)


if __name__ == "__main__":
    main()
