# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

ROOT_DIR = Path(__file__).resolve().parent


def _get_value_from_lines(lines: list[str], key: str) -> str:
    for line in lines:
        cleaned = " ".join(line.split())
        if key in cleaned:
            return cleaned.split(":")[-1].strip()
    return ""


def _normalize_soc_version(raw: str) -> str:
    soc = raw.strip().replace(" ", "").lower()
    if soc.startswith("ascendascend"):
        soc = soc[len("ascend") :]
    if not soc.startswith("ascend"):
        soc = f"ascend{soc}"
    # ascendc.cmake expects e.g. ascend910b4 (not ascend910b4-1)
    if soc.startswith("ascend910b") and "-" in soc:
        soc = soc.split("-", 1)[0]
    return soc


def _detect_soc_version() -> str:
    env_soc = os.environ.get("SOC_VERSION", "").strip()
    if env_soc:
        return _normalize_soc_version(env_soc)

    # Match vllm-ascend-0.23.0 two-stage npu-smi detection (A2/A3/310P require `-c 0`)
    try:
        npu_info_lines = subprocess.check_output(
            ["npu-smi", "info", "-l"], stderr=subprocess.DEVNULL, text=True
        ).strip().splitlines()
        npu_id_str = _get_value_from_lines(npu_info_lines, "NPU ID")
        npu_id = str(int(npu_id_str)) if npu_id_str.isdigit() else "0"

        board_lines = subprocess.check_output(
            ["npu-smi", "info", "-t", "board", "-i", npu_id],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip().splitlines()
        chip_name = _get_value_from_lines(board_lines, "Chip Name")
        if not chip_name:
            chip_lines = subprocess.check_output(
                ["npu-smi", "info", "-t", "board", "-i", npu_id, "-c", "0"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip().splitlines()
        else:
            chip_lines = board_lines

        chip_name = _get_value_from_lines(chip_lines, "Chip Name").replace(" ", "")
        chip_type = _get_value_from_lines(chip_lines, "Chip Type").replace(" ", "")
        npu_name = _get_value_from_lines(chip_lines, "NPU Name").replace(" ", "")

        if "310" in chip_name:
            return _normalize_soc_version(chip_name if chip_name.lower().startswith("ascend") else f"{chip_type}{chip_name}")
        if "910" in chip_name:
            if npu_name:
                # Atlas A3 (e.g. Chip Name=Ascend910, NPU Name=9392 -> ascend910_9392)
                return _normalize_soc_version(f"{chip_name}_{npu_name}")
            if chip_name.lower().startswith("ascend"):
                return _normalize_soc_version(chip_name)
            return _normalize_soc_version(f"{chip_type}{chip_name}")
        if "950" in chip_name and npu_name:
            return _normalize_soc_version(f"{chip_name}_{npu_name}")
        if "a2g3" in chip_name.lower():
            return "ascend910b1"
    except Exception:
        pass

    # Secondary fallback via torch_npu device name (e.g. "Ascend910B4" -> "ascend910b4")
    try:
        import torch  # type: ignore
        import torch_npu  # noqa: F401, type: ignore

        if torch.npu.is_available():
            dev_name = str(torch.npu.get_device_name(0)).strip()
            if dev_name:
                return _normalize_soc_version(dev_name)
    except Exception:
        pass

    return "ascend910b1"


def _detect_ascend_home() -> str:
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH"):
        val = os.environ.get(key, "").strip()
        if val and os.path.isdir(val):
            return val
    for candidate in (
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    ):
        if os.path.isdir(candidate):
            return candidate
    return "/usr/local/Ascend/ascend-toolkit/latest"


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

        pybind11_cmake_dir = pybind11.get_cmake_dir()
        env = os.environ.copy()
        env["ASCEND_HOME_PATH"] = ascend_home
        env["SOC_VERSION"] = soc_version
        existing_prefix = env.get("CMAKE_PREFIX_PATH", "")
        env["CMAKE_PREFIX_PATH"] = (
            f"{pybind11_cmake_dir}{os.pathsep}{existing_prefix}"
            if existing_prefix
            else pybind11_cmake_dir
        )

        cmake_args = [
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DPYTHON_INCLUDE_PATH={sysconfig.get_paths()['include']}",
            f"-Dpybind11_DIR={pybind11_cmake_dir}",
            f"-DCMAKE_PREFIX_PATH={env['CMAKE_PREFIX_PATH']}",
            f"-DSOC_VERSION={soc_version}",
            f"-DASCEND_HOME_PATH={ascend_home}",
            f"-DTORCH_NPU_PATH={torch_npu_path}",
            f"-DCMAKE_INSTALL_PREFIX={install_dir}",
            "-DCMAKE_BUILD_TYPE=Release",
        ]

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
