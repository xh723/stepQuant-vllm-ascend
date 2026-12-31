cmake_minimum_required(VERSION 3.16)
project(stepquant_ascend_C LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/utils.cmake)

append_cmake_prefix_path("pybind11" "pybind11.get_cmake_dir()")
find_package(pybind11 REQUIRED)

append_cmake_prefix_path("torch" "torch.utils.cmake_prefix_path")
find_package(Torch REQUIRED)

set(RUN_MODE "npu" CACHE STRING "cpu/sim/npu")
set(SOC_VERSION "${SOC_VERSION}" CACHE STRING "Ascend SOC version (e.g. ascend910b4, ascend910_9392)")
if(NOT SOC_VERSION AND DEFINED ENV{SOC_VERSION} AND NOT "$ENV{SOC_VERSION}" STREQUAL "")
  set(SOC_VERSION "$ENV{SOC_VERSION}")
endif()
string(TOLOWER "${SOC_VERSION}" SOC_VERSION)

set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root path")
if(NOT ASCEND_HOME_PATH OR NOT EXISTS "${ASCEND_HOME_PATH}")
  if(DEFINED ENV{ASCEND_HOME_PATH} AND EXISTS "$ENV{ASCEND_HOME_PATH}")
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
  elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}")
    set(ASCEND_HOME_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
  elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  elseif(EXISTS "/usr/local/Ascend/cann")
    set(ASCEND_HOME_PATH "/usr/local/Ascend/cann")
  endif()
endif()
set(ENV{ASCEND_HOME_PATH} "${ASCEND_HOME_PATH}")

set(TORCH_NPU_PATH "${TORCH_NPU_PATH}" CACHE PATH "torch_npu installation path")
if(NOT TORCH_NPU_PATH OR NOT EXISTS "${TORCH_NPU_PATH}")
  run_python(TORCH_NPU_PATH
    "import os, torch_npu; print(os.path.dirname(os.path.abspath(torch_npu.__file__)))"
    "Failed to locate torch_npu path")
endif()
set(STEPQUANT_INSTALL_PATH "${CMAKE_INSTALL_PREFIX}")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type Release/Debug" FORCE)
endif()

message(STATUS "[stepquant-ascend] SOC_VERSION       = ${SOC_VERSION}")
message(STATUS "[stepquant-ascend] ASCEND_HOME_PATH  = ${ASCEND_HOME_PATH}")
message(STATUS "[stepquant-ascend] TORCH_NPU_PATH    = ${TORCH_NPU_PATH}")

# Locate CANN Ascend C CMake module (version-agnostic across CANN 8.x/9.1/9.2.1/10.x)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
if(EXISTS "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake/ascendc.cmake")
  set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake")
elseif(EXISTS "${ASCEND_HOME_PATH}/cmake/asc/ascendc.cmake")
  set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/cmake/asc")
elseif(EXISTS "${ASCEND_HOME_PATH}/share/cmake/ascendc/ascendc.cmake")
  set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/share/cmake/ascendc")
else()
  message(FATAL_ERROR
    "Could not find ascendc.cmake under ASCEND_HOME_PATH=${ASCEND_HOME_PATH}. "
    "Please source CANN set_env.sh and set ASCEND_HOME_PATH.")
endif()

include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

set(STEPQUANT_ASCENDC_KERNELS
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/stepquant_recurrent_gdn_kernel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/stepquant_recurrent_readout_kernel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/stepquant_recurrent_writeback_kernel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/stepquant_encode_state_kernel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/stepquant_decode_state_kernel.cpp
)

ascendc_library(stepquant_ascend_kernels SHARED
  ${STEPQUANT_ASCENDC_KERNELS}
)

set(STEPQUANT_BINDING_SRC
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/torch_binding.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/torch_binding_meta.cpp
)

include_directories(
  ${pybind11_INCLUDE_DIRS}
  ${PYTHON_INCLUDE_PATH}
  ${TORCH_INCLUDE_DIRS}
  # Prefer selected CANN toolkit headers (e.g. CANN 9.2.1) over any ACL snapshot
  # bundled inside torch_npu wheels (matches vllm-ascend 0.30.0 CMakeLists.txt).
  ${ASCEND_HOME_PATH}/include
  ${TORCH_NPU_PATH}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

pybind11_add_module(_stepquant_ascend_C ${STEPQUANT_BINDING_SRC})

target_link_directories(
  _stepquant_ascend_C
  PRIVATE
  ${TORCH_LIBRARY_DIRS}
  ${TORCH_NPU_PATH}/lib
  ${ASCEND_HOME_PATH}/lib64
)

target_link_libraries(
  _stepquant_ascend_C
  PUBLIC
  stepquant_ascend_kernels
  ${TORCH_LIBRARIES}
  torch_npu
  ascendcl
  runtime
  dl
)

target_link_options(
  _stepquant_ascend_C
  PRIVATE
  "-Wl,-rpath,$ORIGIN:$ORIGIN/lib"
)

install(
  TARGETS _stepquant_ascend_C stepquant_ascend_kernels
  DESTINATION ${STEPQUANT_INSTALL_PATH}
)
