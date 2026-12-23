"""Build the ctypes solver from source for both wheel and editable installs."""

import os
from pathlib import Path
from runpy import run_path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class FortranBuild(build_ext):
    def get_ext_filename(self, fullname):
        # ctypes loads a fixed filename, not a Python extension module.
        return os.path.join(*fullname.split(".")) + ".so"

    def build_extension(self, ext):
        # Isolated builds do not have the numerical runtime dependencies yet.
        builder = Path(__file__).resolve().parent / "nard" / "build_fortran.py"
        run_path(str(builder))["build"](Path(self.get_ext_fullpath(ext.name)))


setup(
    ext_modules=[
        Extension(
            "nard._vendor.glassofast",
            sources=[
                "nard/_vendor/glassofast.f90",
                "nard/_vendor/bridge.f90",
            ],
        )
    ],
    cmdclass={"build_ext": FortranBuild},
)
