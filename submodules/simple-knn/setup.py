#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension, CUDA_HOME
import os

cxx_compiler_flags = []

if os.name == 'nt':
    cxx_compiler_flags.append("/wd4624")

# Add the CUDA folders under targets/<arch>, where conda-forge CUDA 12 on Linux keeps its headers and libraries
include_dirs = []
library_dirs = []
for target in ("targets/x86_64-linux", "targets/sbsa-linux"):
    if CUDA_HOME and os.path.exists(os.path.join(CUDA_HOME, target, "include", "cuda_runtime.h")):
        include_dirs.append(os.path.join(CUDA_HOME, target, "include"))
        library_dirs.append(os.path.join(CUDA_HOME, target, "lib"))

setup(
    name="simple_knn",
    ext_modules=[
        CUDAExtension(
            name="simple_knn._C",
            sources=[
            "spatial.cu", 
            "simple_knn.cu",
            "ext.cpp"],
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            extra_compile_args={"nvcc": [], "cxx": cxx_compiler_flags})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
