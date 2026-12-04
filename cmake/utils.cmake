# Utility helpers mirroring vllm-ascend-0.23.0 cmake/utils.cmake

function(run_python out_var python_code error_msg)
  if(NOT PYTHON_EXECUTABLE)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    set(PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
  endif()
  execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" -c "${python_code}"
    OUTPUT_VARIABLE _out
    RESULT_VARIABLE _res
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(NOT _res EQUAL 0)
    message(FATAL_ERROR "${error_msg} (exit=${_res})")
  endif()
  set(${out_var} "${_out}" PARENT_SCOPE)
endfunction()

function(append_cmake_prefix_path pkg attr)
  run_python(_path
    "import ${pkg}; print(${attr})"
    "Failed to locate ${pkg} cmake prefix path")
  list(APPEND CMAKE_PREFIX_PATH "${_path}")
  set(CMAKE_PREFIX_PATH "${CMAKE_PREFIX_PATH}" PARENT_SCOPE)
endfunction()
