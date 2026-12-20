cmake_minimum_required(VERSION 3.15)
project(ml_cpu_compute_consumer LANGUAGES CXX)

if(NOT TARGET ml_cpu_compute::ml_cpu_compute)
  find_package(ml_cpu_compute CONFIG REQUIRED)
endif()
enable_testing()

if(ML_CPU_COMPUTE_BUILD_TESTS)
  if(NOT TARGET GTest::gtest_main)
    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP ON
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()
  # Ignore empty test launchers when GoogleTest discovers the cases.
  if(POLICY CMP0178)
    cmake_policy(SET CMP0178 OLD)
  endif()
  include(GoogleTest)

  file(GLOB _compute_test_sources CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/*/test_*.cc")
  add_executable(ml_cpu_compute_tests ${_compute_test_sources}
      consumer.cc heap_allocation_tracker.cc traditionalml/tree_ensemble_corpus.cc)
  set_property(SOURCE consumer.cc APPEND PROPERTY COMPILE_DEFINITIONS
      ML_CPU_COMPUTE_CONSUMER_GTEST)
  target_link_libraries(ml_cpu_compute_tests PRIVATE ml_cpu_compute::ml_cpu_compute GTest::gtest_main)
  target_include_directories(ml_cpu_compute_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  if(DEFINED _ml_cpu_compute_max_simd_level_value)
    target_compile_definitions(ml_cpu_compute_tests PRIVATE
        ML_CPU_COMPUTE_MAX_SIMD_LEVEL=${_ml_cpu_compute_max_simd_level_value})
  else()
    target_compile_definitions(ml_cpu_compute_tests PRIVATE ML_CPU_COMPUTE_MAX_SIMD_LEVEL=4)
  endif()
  foreach(_src IN LISTS _compute_test_sources)
    get_filename_component(_name "${_src}" NAME_WE)
    set(_definitions)
    if(_name STREQUAL "test_binary_comparison_int64")
      if(ML_CPU_COMPUTE_HAVE_AVX2_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX2=1)
      endif()
      if(ML_CPU_COMPUTE_HAVE_AVX512F_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX512=1)
      endif()
    endif()
    if((_name STREQUAL "test_binary_kernel_descriptor" OR
        _name STREQUAL "test_binary_broadcast_plan") AND ML_CPU_COMPUTE_HAVE_AVX2_FLAG)
      list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX2=1)
    endif()
    if(_name STREQUAL "test_binary_broadcast_plan" AND ML_CPU_COMPUTE_HAVE_AVX512BW_FLAG)
      list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX512BW=1)
    endif()
    if(_name STREQUAL "test_cast_kernel")
      if(ML_CPU_COMPUTE_HAVE_F16C_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX_F16C=1)
      endif()
      if(ML_CPU_COMPUTE_HAVE_AVX2_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX2=1)
      endif()
      if(ML_CPU_COMPUTE_HAVE_AVX2_FLAG AND ML_CPU_COMPUTE_HAVE_F16C_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX2_F16C=1)
      endif()
      if(ML_CPU_COMPUTE_HAVE_AVX512DQ_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX512DQ=1)
      endif()
    endif()
    if(_name STREQUAL "test_matmul_nbits")
      foreach(_isa IN ITEMS AVX2 AVXVNNI AVX512VNNI AVX512BW)
        if(ML_CPU_COMPUTE_HAVE_${_isa}_FLAG)
          list(APPEND _definitions ML_CPU_COMPUTE_HAVE_${_isa}=1)
        endif()
      endforeach()
    endif()
    if(_name STREQUAL "test_integer_gemm_vnni")
      # Mirror the private definitions for the optional kernels called by this test.
      foreach(_isa IN ITEMS AVXVNNI AVX512VNNI AVX512BW AMX_INT8)
        if(ML_CPU_COMPUTE_HAVE_${_isa}_FLAG)
          list(APPEND _definitions ML_CPU_COMPUTE_HAVE_${_isa}=1)
        endif()
      endforeach()
      if(ML_CPU_COMPUTE_HAVE_AVX2_FMA_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX2_INTEGER=1)
      endif()
      if(ML_CPU_COMPUTE_HAVE_NEON_DOTPROD_INTRINSICS)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_NEON_DOTPROD=1)
      endif()
    endif()
    if((_name STREQUAL "test_gemm_kernel" OR
        _name STREQUAL "test_attention_plan" OR
        _name STREQUAL "test_exp_log_kernel" OR
        _name STREQUAL "test_tanh_kernel") AND ML_CPU_COMPUTE_HAVE_AVX2_FMA_FLAG)
      list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX2_FMA=1)
      if(_name STREQUAL "test_gemm_kernel" AND ML_CPU_COMPUTE_HAVE_F16C_FLAG)
        list(APPEND _definitions ML_CPU_COMPUTE_HAVE_F16C=1)
      endif()
    endif()
    if((_name STREQUAL "test_exp_log_kernel" OR
        _name STREQUAL "test_tanh_kernel" OR
        _name STREQUAL "test_gemm_kernel" OR
        _name STREQUAL "test_abs_kernel" OR
        _name STREQUAL "test_abs_avx512_kernel") AND ML_CPU_COMPUTE_HAVE_AVX512F_FLAG)
      list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX512=1)
    endif()
    if(_name STREQUAL "test_abs_kernel" AND ML_CPU_COMPUTE_HAVE_SSSE3_FLAG)
      list(APPEND _definitions ML_CPU_COMPUTE_HAVE_SSSE3=1)
    endif()
    if(_name STREQUAL "test_abs_avx512_kernel" AND ML_CPU_COMPUTE_HAVE_AVX512BW_FLAG)
      list(APPEND _definitions ML_CPU_COMPUTE_HAVE_AVX512BW=1)
    endif()
    if(_name STREQUAL "test_rms_normalization_kernel" AND ML_CPU_COMPUTE_HAVE_F16C_FLAG)
      list(APPEND _definitions ML_CPU_COMPUTE_HAVE_RMS_F16C=1)
    endif()
    if(_definitions)
      set_property(SOURCE "${_src}" APPEND PROPERTY COMPILE_DEFINITIONS ${_definitions})
    endif()
  endforeach()
  # Delay discovery until ctest, so cross-builds need not execute target binaries.
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
    gtest_discover_tests(ml_cpu_compute_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 60)
  else()
    gtest_discover_tests(ml_cpu_compute_tests)
  endif()
  if(COMMAND ml_cpu_compute_apply_hardening)
    ml_cpu_compute_apply_hardening(ml_cpu_compute_tests)
  endif()

  if(ML_CPU_COMPUTE_X86 AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_OBJDUMP)
    set(_avx_checks)
    foreach(_isa IN ITEMS AVX AVX2 AVX2_FMA F16C AVXVNNI AVX512F AVX512BW AVX512BF16
                          AVX512FP16 AVX512VNNI)
      if(ML_CPU_COMPUTE_HAVE_${_isa}_FLAG)
        list(APPEND _avx_checks ${_isa})
      endif()
    endforeach()
    if(_avx_checks)
      add_test(NAME compute_avx_instructions
          COMMAND "${CMAKE_COMMAND}"
              "-DOBJDUMP=${CMAKE_OBJDUMP}"
              "-DLIBRARY=$<TARGET_FILE:ml_cpu_compute>"
              "-DISAS=${_avx_checks}"
              "-DCHECK_REGISTER_ALLOCATION=$<AND:$<CONFIG:Release>,$<NOT:$<BOOL:${ML_CPU_COMPUTE_ENABLE_COVERAGE}>>>"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/check_avx_instructions.cmake")
    endif()
  else()
    add_executable(compute_consumer consumer.cc)
    target_link_libraries(compute_consumer PRIVATE ml_cpu_compute::ml_cpu_compute)
    add_test(NAME compute_consumer COMMAND compute_consumer)
  endif()
endif()
