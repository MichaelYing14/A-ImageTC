# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# Adapted for an isolated extension name in A-ImageTC.

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="aimage_rans",
    version="0.1.0",
    ext_modules=[
        Pybind11Extension(
            "aimage_rans",
            sources=["py_rans/py_rans.cpp", "py_rans/rans.cpp"],
            cxx_std=17,
        )
    ],
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.12",
)
