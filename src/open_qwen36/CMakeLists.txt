# open_qwen36_cli â€” the open Qwen3.6-MoE engine driven without the OFLM app
# (see cli.cpp). The engine's core (core.cpp, pools.cpp, manifest.cpp,
# q4nx_file.cpp) is also compiled into oflm by src/CMakeLists.txt; engine.cpp
# (the causal_lm adapter) only there. manifest_test (no XRT) is the
# OPEN-MANIFEST unit test: `ctest` runs it against the checked-in fixture.
#
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Windows:     build.cmd (MSVC against the system XRT)
#
# XRT is located the same way open_kernels/harness does it: XRT_INCLUDE_DIR /
# XRT_LIB_DIR cache vars, else $XILINX_XRT, else /opt/xilinx/xrt.
cmake_minimum_required(VERSION 3.22)
project(open_qwen36 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED XRT_INCLUDE_DIR OR NOT DEFINED XRT_LIB_DIR)
    set(_xrt_root "$ENV{XILINX_XRT}")
    if(_xrt_root STREQUAL "")
        set(_xrt_root "/opt/xilinx/xrt")
    endif()
    if(NOT DEFINED XRT_INCLUDE_DIR)
        set(XRT_INCLUDE_DIR "${_xrt_root}/include" CACHE PATH "XRT headers")
    endif()
    if(NOT DEFINED XRT_LIB_DIR)
        set(XRT_LIB_DIR "${_xrt_root}/lib" CACHE PATH "XRT libraries")
    endif()
endif()

set(_inc
    "${CMAKE_CURRENT_SOURCE_DIR}/.."            # open_qwen36/*.hpp
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"    # nlohmann/json.hpp
    "${CMAKE_CURRENT_SOURCE_DIR}/../../open_kernels/harness"  # stream_patch.hpp
)

add_executable(open_qwen36_cli cli.cpp core.cpp block_host.cpp pools.cpp manifest.cpp q4nx_file.cpp gguf_file.cpp omp_policy.cpp
               vision/vit.cpp vision/prompt.cpp dflash2.cpp dflash2_host.cpp dflash2_pack.cpp)
target_include_directories(open_qwen36_cli PRIVATE "${XRT_INCLUDE_DIR}" ${_inc})
target_link_directories(open_qwen36_cli PRIVATE "${XRT_LIB_DIR}")
target_link_libraries(open_qwen36_cli PRIVATE xrt_coreutil)
target_compile_definitions(open_qwen36_cli PRIVATE DISABLE_ABI_CHECK=1)
if(MSVC)
    target_link_options(open_qwen36_cli PRIVATE /DELAYLOAD:VCOMP140.DLL)
    target_link_libraries(open_qwen36_cli PRIVATE delayimp)
endif()

# DFlash 2 drafter host stages, taps and GGUF packing (no XRT)
add_executable(dflash2_test dflash2_test.cpp dflash2_host.cpp)
add_executable(taps_test taps_test.cpp)
add_executable(dflash2_pack_test dflash2_pack_test.cpp dflash2_pack.cpp gguf_file.cpp)
foreach(t dflash2_test taps_test dflash2_pack_test)
    target_include_directories(${t} PRIVATE ${_inc})
endforeach()

add_executable(manifest_test manifest_test.cpp manifest.cpp gguf_file.cpp q4nx_file.cpp)
add_executable(pools_test pools_test.cpp pools.cpp manifest.cpp q4nx_file.cpp gguf_file.cpp)
target_include_directories(pools_test PRIVATE ${_inc})
add_executable(gguf_pack_test gguf_pack_test.cpp gguf_file.cpp pools.cpp manifest.cpp q4nx_file.cpp)
foreach(t gguf_pack_test)
    target_include_directories(${t} PRIVATE ${_inc})
endforeach()
target_include_directories(manifest_test PRIVATE ${_inc})

# vit_test (no XRT): the host vision tower against open_kernels/model/replica_vit.py's fixture
add_executable(vit_test vision/vit_test.cpp vision/vit.cpp q4nx_file.cpp gguf_file.cpp)
target_include_directories(vit_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${_inc})
add_executable(vit_gguf_test vision/vit_gguf_test.cpp vision/vit.cpp q4nx_file.cpp gguf_file.cpp)
target_include_directories(vit_gguf_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${_inc})
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    target_link_libraries(gguf_pack_test PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(pools_test PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(vit_test PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(vit_gguf_test PRIVATE OpenMP::OpenMP_CXX)
endif()

# Compare the Inkling 2 Mini host route with independent GGUF references (no XRT).
add_executable(inkling2_host_check inkling2_host_check.cpp inkling2_host.cpp gguf_file.cpp)
target_include_directories(inkling2_host_check PRIVATE ${_inc})

add_executable(inkling2_verify_check inkling2_verify_check.cpp inkling2_host.cpp gguf_file.cpp)
target_include_directories(inkling2_verify_check PRIVATE ${_inc})

add_executable(inkling2_dspark_check inkling2_dspark_check.cpp inkling2_dspark.cpp gguf_file.cpp)
target_include_directories(inkling2_dspark_check PRIVATE ${_inc})

add_executable(inkling2_npu_check inkling2_host_check.cpp inkling2_host.cpp inkling2_npu.cpp
               gguf_file.cpp pools.cpp manifest.cpp q4nx_file.cpp)
target_compile_definitions(inkling2_npu_check PRIVATE INKLING2_NPU_CHECK)
target_include_directories(inkling2_npu_check PRIVATE "${XRT_INCLUDE_DIR}" ${_inc})
target_link_directories(inkling2_npu_check PRIVATE "${XRT_LIB_DIR}")
target_link_libraries(inkling2_npu_check PRIVATE xrt_coreutil)

add_executable(inkling2_vision_check vision/inkling2_vision_check.cpp vision/inkling2_vision.cpp
               vision/vit.cpp gguf_file.cpp q4nx_file.cpp)
target_include_directories(inkling2_vision_check PRIVATE ${_inc})
target_link_libraries(inkling2_vision_check PRIVATE OpenMP::OpenMP_CXX)

add_executable(inkling2_vision_npu_check vision/inkling2_vision_check.cpp vision/inkling2_vision.cpp
               vision/inkling2_vision_npu.cpp vision/vit.cpp gguf_file.cpp q4nx_file.cpp)
target_compile_definitions(inkling2_vision_npu_check PRIVATE INKLING2_VISION_NPU_CHECK)
target_include_directories(inkling2_vision_npu_check PRIVATE "${XRT_INCLUDE_DIR}" ${_inc})
target_link_directories(inkling2_vision_npu_check PRIVATE "${XRT_LIB_DIR}")
target_link_libraries(inkling2_vision_npu_check PRIVATE OpenMP::OpenMP_CXX xrt_coreutil)

# block_host_test (no XRT): the block prefill's host stages against replica_block.py's fixture
add_executable(block_host_test block_host_test.cpp block_host.cpp)
target_include_directories(block_host_test PRIVATE ${_inc})
# attn_window_test (no XRT, no fixture): the block attention's host half with Gemma 4's options
add_executable(attn_window_test attn_window_test.cpp block_host.cpp)
target_include_directories(attn_window_test PRIVATE ${_inc})
# kvslice_patch_test (no XRT): attnpos over per-core window fills (OPEN-ATTN-KVSLICE)
add_executable(kvslice_patch_test kvslice_patch_test.cpp)
target_include_directories(kvslice_patch_test PRIVATE ${_inc})
add_executable(omp_policy_test omp_policy_test.cpp omp_policy.cpp)
target_include_directories(omp_policy_test PRIVATE ${_inc})
target_link_libraries(omp_policy_test PRIVATE OpenMP::OpenMP_CXX)

# spec_lookup_test (no XRT): the lookup drafter against tests/fixtures/spec_lookup_cases.json
add_executable(spec_lookup_test spec_lookup_test.cpp)
target_include_directories(spec_lookup_test PRIVATE ${_inc})

# block_host.cpp uses AVX2/FMA intrinsics in both targets. The parent app and
# Windows build.cmd already enable them; the standalone CMake build must too.
# The Inkling model checks use the same CPU projections as the external runtime.
foreach(t open_qwen36_cli block_host_test attn_window_test inkling2_host_check inkling2_verify_check
          inkling2_dspark_check inkling2_npu_check dflash2_test dflash2_pack_test)
    target_link_libraries(${t} PRIVATE OpenMP::OpenMP_CXX)
    if(MSVC)
        target_compile_options(${t} PRIVATE /arch:AVX2)
    else()
        target_compile_options(${t} PRIVATE -mavx2 -mfma)
    endif()
endforeach()

# GCC contracts a*b+c into FMA by default in C++ (MSVC does not), and the contraction can differ between the
# one-row decode and multi-row verify loops. The Inkling sources keep verify bit-equal to decode only without it.
if(NOT MSVC)
    set_source_files_properties(inkling2_host.cpp inkling2_npu.cpp inkling2_dspark.cpp
        vision/inkling2_vision.cpp vision/inkling2_vision_npu.cpp
        PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()

foreach(t open_qwen36_cli manifest_test gguf_pack_test vit_test block_host_test attn_window_test
          kvslice_patch_test spec_lookup_test omp_policy_test pools_test vit_gguf_test
          inkling2_host_check inkling2_verify_check inkling2_dspark_check
          inkling2_npu_check inkling2_vision_check inkling2_vision_npu_check)
    if(MSVC)
        target_compile_options(${t} PRIVATE /EHsc /Zc:__cplusplus /bigobj)
        target_compile_definitions(${t} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
endforeach()

enable_testing()
add_test(NAME OPEN-VISION-VIT-CONFIG COMMAND vit_test --configs
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures")
add_test(NAME OPEN-VISION-VIT-WINDOWED COMMAND vit_test --window-index)
add_test(NAME OMP-POLICY COMMAND omp_policy_test model)
add_test(NAME POOLS COMMAND pools_test)
add_test(NAME VIT-GGUF COMMAND vit_gguf_test)
add_test(NAME GGUF-PACK COMMAND gguf_pack_test)
add_test(NAME OPEN-PREFILL-ATTN-WINDOW COMMAND attn_window_test)
add_test(NAME OPEN-ATTN-KVSLICE-PATCH COMMAND kvslice_patch_test)
add_test(NAME OPEN-SPEC-LOOKUP COMMAND spec_lookup_test
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/spec_lookup_cases.json")
add_test(NAME OPEN-MANIFEST COMMAND manifest_test
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/manifest_qwen36.json"
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/manifest_qwen3_4b.json"
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/manifest_gemma3_4b.json"
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/manifest_hy_mt2_7b.json"
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/manifest_qwen35_9b.json"
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/manifest_phi4_mini_4b.json"
         "${CMAKE_CURRENT_SOURCE_DIR}/../../specs/open-engine/tests/fixtures/manifest_gemma4_e4b.json")

# block_host.cpp without FP contraction, as phlegm's bridge build compiles it (benchmarks/reference/build.py): the CLI
# then computes the block prefill's host stages with the same bits as the server
if(NOT MSVC)
    set_source_files_properties(block_host.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
