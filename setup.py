# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

import os
import re
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

ROOT_DIR = Path(__file__).resolve().parent


def _detect_soc_version() -> str:
    env_soc = os.environ.get("SOC_VERSION", "").strip()
    if env_soc:
        return env_soc.lower()
    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-l"], stderr=subprocess.DEVNULL, text=True
        )
        m = re.search(r"NPU ID\s*:\s*(\d+)", out)
        npu_id = m.group(1) if m else "0"
        board = subprocess.check_output(
            ["npu-smi", "info", "-t", "board", "-i", npu_id],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        chip = re.search(r"Chip Name\s*:\s*(\S+)", board)
        if chip:
            name = chip.group(1).lower()
            if name.startswith("910b"):
                return f"ascend{name}"
            if name.startswith("910_93"):
                return f"ascend{name}"
            if name.startswith("ascend"):
                return name
            return f"ascend{name}"
    except Exception:
        pass
    return "ascend910b1"


def _detect_ascend_home() -> str:
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH"):
        val = os.environ.get(key, "").strip()
        if val and os.path.isdir(val):
            return val
    default_path = "/usr/local/Ascend/ascend-toolkit/latest"
    if os.path.isdir(default_path):
        return default_path
    return default_path


def _detect_torch_npu_path() -> str:
    env_path = os.environ.get("TORCH_NPU_PATH", "").strip()
    if env_path and os.path.isdir(env_path):
        return env_path
    try:
        import torch_npu  # type: ignore

        return str(Path(torch_npu.__file__).resolve().parent)
    except Exception:
        return ""


class CMakeExtension(Extension):
    def __init__(self, name: str, source_dir: str = ""):
        super().__init__(name, sources=[])
        self.source_dir = os.path.abspath(source_dir)


class AscendCMakeBuildExt(build_ext):
    def run(self):
        if os.environ.get("STEPQUANT_ASCEND_SKIP_EXT", "0") == "1":
            print("[stepquant-ascend] Skipping Ascend C extension build (STEPQUANT_ASCEND_SKIP_EXT=1).")
            return
        for ext in self.extensions:
            self.build_cmake(ext)

    def build_cmake(self, ext: CMakeExtension):
        build_temp = Path(self.build_temp).resolve()
        build_temp.mkdir(parents=True, exist_ok=True)

        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        install_dir = ext_fullpath.parent
        install_dir.mkdir(parents=True, exist_ok=True)

        soc_version = _detect_soc_version()
        ascend_home = _detect_ascend_home()
        torch_npu_path = _detect_torch_npu_path()

        import pybind11

        cmake_args = [
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DPYTHON_INCLUDE_PATH={sysconfig.get_paths()['include']}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
            f"-DSOC_VERSION={soc_version}",
            f"-DASCEND_HOME_PATH={ascend_home}",
            f"-DTORCH_NPU_PATH={torch_npu_path}",
            f"-DCMAKE_INSTALL_PREFIX={install_dir}",
            "-DCMAKE_BUILD_TYPE=Release",
        ]

        env = os.environ.copy()
        jobs = env.get("MAX_JOBS", str(max(1, os.cpu_count() or 4)))

        subprocess.check_call(
            ["cmake", ext.source_dir, *cmake_args],
            cwd=str(build_temp),
            env=env,
        )
        subprocess.check_call(
            ["cmake", "--build", ".", "--target", "install", f"-j{jobs}"],
            cwd=str(build_temp),
            env=env,
        )


setup(
    packages=find_packages(include=["stepquant_ascend*"]),
    ext_modules=[
        CMakeExtension("stepquant_ascend._stepquant_ascend_C", source_dir=str(ROOT_DIR)),
    ],
    cmdclass={"build_ext": AscendCMakeBuildExt},
    zip_safe=False,
)
