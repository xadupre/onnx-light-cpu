# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.15)

execute_process(
    COMMAND "${OBJDUMP}" -d -C --no-show-raw-insn -M intel "${LIBRARY}"
    RESULT_VARIABLE status OUTPUT_VARIABLE assembly ERROR_VARIABLE error)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Cannot disassemble ${LIBRARY}: ${status}\n${error}")
endif()

function(require_instruction isa kernel opcode register)
  if(NOT "${isa}" IN_LIST ISAS)
    return()
  endif()
  string(TOUPPER "${register}" register_upper)
  string(REGEX MATCH
      "\n[0-9a-f]+ <ml_cpu_compute::${kernel}\\([^\n]*\\)>:[ \t]*\n([ \t]+[0-9a-f]+:[^\n]*\n)*"
      body "${assembly}")
  if(NOT body)
    message(SEND_ERROR "${isa}: ${kernel} not found in ${LIBRARY}")
  elseif(NOT body MATCHES
         ":[ \t]+(\\{vex\\}[ \t]+)?${opcode}[ \t]+[^\n]*(${register}[0-9]+|${register_upper}WORD)")
    message(SEND_ERROR "${isa}: ${kernel} must contain ${opcode} operating on ${register}")
  endif()
endfunction()

foreach(op IN ITEMS Add Sub Mul Div)
  string(TOLOWER "${op}" mnemonic)
  foreach(layout IN ITEMS "" Left Right)
    require_instruction(AVX Binary${op}Float32${layout}_AVX v${mnemonic}ps ymm)
    require_instruction(AVX Binary${op}Float64${layout}_AVX v${mnemonic}pd ymm)
    require_instruction(AVX512F Binary${op}Float32${layout}_AVX512 v${mnemonic}ps zmm)
    require_instruction(AVX512F Binary${op}Float64${layout}_AVX512 v${mnemonic}pd zmm)
  endforeach()
endforeach()
require_instruction(AVX GemmMicroTile_AVX_F32 vmulps ymm)
require_instruction(AVX2 AbsInt32_AVX2 vpabsd ymm)
require_instruction(AVX2_FMA ExpFloat32_AVX2_FMA "vfmadd[0-9]+ps" ymm)
require_instruction(F16C detail::CastFloat32ToFloat16_F16C vcvtps2ph ymm)
require_instruction(AVXVNNI MatMulNBitsInt8TileAvxVnni vpdpbusd ymm)
require_instruction(AVX512F GemmMicroTile_AVX512_F32_MR12_NR16 "vfmadd[0-9]+ps" zmm)
require_instruction(AVX512BW AbsInt8_AVX512 vpabsb zmm)
require_instruction(AVX512BF16 GemmMicroTile_AVX512BF16 vdpbf16ps zmm)
require_instruction(AVX512FP16 BinaryAddFloat16_AVX512FP16 vaddph zmm)
require_instruction(AVX512VNNI MatMulNBitsInt8TileAvx512Vnni vpdpbusd zmm)

function(read_gemm_kernel isa kernel result)
  string(REGEX MATCH
      "\n[0-9a-f]+ <void ml_cpu_compute::${kernel}\\([^\n]*\\)( \\[clone [^\n]+\\])?>:[ \t]*\n([ \t]+[0-9a-f]+:[^\n]*\n)*"
      body "${assembly}")
  if(NOT body)
    message(FATAL_ERROR "${isa}: ${kernel} not found in ${LIBRARY}")
  endif()
  set(${result} "${body}" PARENT_SCOPE)
endfunction()

function(count_fma_destinations body register result)
  string(REGEX MATCHALL
      ":[ \t]+vfmadd[0-9]+ps[ \t]+${register}[0-9]+[ \t]*," destinations "${body}")
  list(TRANSFORM destinations REPLACE ".*[ \t](${register}[0-9]+)[ \t]*,$" "\\1")
  list(REMOVE_DUPLICATES destinations)
  list(LENGTH destinations count)
  set(${result} "${count}" PARENT_SCOPE)
endfunction()

function(require_fma_destinations isa kernel register minimum)
  if(NOT CHECK_REGISTER_ALLOCATION OR NOT "${isa}" IN_LIST ISAS)
    return()
  endif()
  read_gemm_kernel("${isa}" "${kernel}" body)
  count_fma_destinations("${body}" "${register}" count)
  if(count LESS minimum)
    string(TOUPPER "${register}" register_upper)
    message(FATAL_ERROR
        "${isa}: ${kernel} uses ${count} distinct ${register_upper} FMA destinations; expected at least ${minimum}")
  endif()
endfunction()

function(require_avx2_accumulation_loop kernel minimum)
  if(NOT CHECK_REGISTER_ALLOCATION OR NOT "AVX2_FMA" IN_LIST ISAS)
    return()
  endif()
  read_gemm_kernel(AVX2_FMA "${kernel}" body)
  string(TOLOWER "${body}" body)
  set(stack_base rsp)
  if(body MATCHES ":[ \t]+mov[ \t]+rbp,[ \t]*rsp[ \t\r\n]")
    set(stack_base "(rsp|rbp)")
  endif()

  # Look for the full-width K loop, not register names in disjoint tails or
  # epilogues. The prologue and final stores may legitimately use the stack.
  string(REGEX MATCHALL "[ \t]+[0-9a-f]+:[^\n]*" instructions "${body}")
  set(index 0)
  foreach(instruction IN LISTS instructions)
    string(REGEX MATCH "[ \t]+([0-9a-f]+):" address "${instruction}")
    set(offset_${CMAKE_MATCH_1} "${index}")
    if(instruction MATCHES ":[ \t]+j[a-z]+[ \t]+(0x)?([0-9a-f]+)([ \t]|$)")
      set(target "offset_${CMAKE_MATCH_2}")
      if(DEFINED ${target} AND ${target} LESS index)
        math(EXPR length "${index} - ${${target}} + 1")
        list(SUBLIST instructions "${${target}}" "${length}" loop_lines)
        list(JOIN loop_lines "\n" loop)
        count_fma_destinations("${loop}" ymm count)
        if(count GREATER_EQUAL minimum
            AND NOT loop MATCHES ":[ \t]+callq?[ \t]"
            AND NOT loop MATCHES "[xy]mmword[ \t]+ptr[ \t]+\\[[ \t]*${stack_base}[^a-z0-9_]")
          return()
        endif()
      endif()
    endif()
    math(EXPR index "${index} + 1")
  endforeach()
  message(FATAL_ERROR
      "AVX2_FMA: ${kernel} has no accumulation loop with ${minimum} distinct YMM FMA destinations without calls or vector stack traffic")
endfunction()

# The 5-by-16 tile is the default on Intel Core; each row needs two accumulators.
require_avx2_accumulation_loop("GemmMicroTile_AVX2FMA_F32Impl<5ul, float>" 10)
require_fma_destinations(AVX2_FMA "GemmMicroTile_AVX2FMA_F32Impl<6ul, float>" ymm 12)
if("F16C" IN_LIST ISAS)
  require_avx2_accumulation_loop("GemmMicroTile_AVX2FMA_F32Impl<5ul, unsigned short>" 10)
  require_fma_destinations(AVX2_FMA "GemmMicroTile_AVX2FMA_F32Impl<6ul, unsigned short>" ymm 12)
endif()
require_fma_destinations(AVX512F "GemmMicroTile_AVX512_F32_MR12<true>" zmm 24)
