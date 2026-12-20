.. _l-design-fuzzing:

Fuzzing
=======

Structured `libFuzzer <https://llvm.org/docs/LibFuzzer.html>`_ harnesses in
``fuzz/`` check the optimized kernels against the onnx-light built-in kernels
under AddressSanitizer and UndefinedBehaviorSanitizer.

* ``fuzz_kernels`` generates a bounded node (element type, shape including empty
  dimensions, attributes and values) for one of the registered ``ai.onnx``
  kernels, runs it once with the built-in kernel and once with the
  onnx-light-cpu kernel registered on the session, and compares the outputs.
* ``fuzz_compute_isa`` calls scalar, SSE2, SSSE3, AVX, AVX2, AVX2/FMA and
  AVX-512 ``ml_cpu_compute`` paths the host supports, and ``CastConvert`` at each
  ``SimdLevel`` ceiling, with counts around the vector widths and unaligned
  buffers, then checks the results and the bytes around each output.

Outputs must have the same element type and shape. Values are compared bitwise
for data movement, identity casts, Abs, integer and boolean results, and within a per-operator
tolerance for floating-point arithmetic. Validation errors raised by onnx-light
are expected; the optimized kernel may only reject inputs made invalid on
purpose or element types its registration does not declare.

Build them with ``-DONNX_LIGHT_CPU_BUILD_FUZZERS=ON`` and Clang. The ``acq - fuzz``
workflow runs a bounded smoke check from the generated seed corpora. The
`fuzz README <https://github.com/xadupre/onnx-light-cpu/blob/main/fuzz/README.md>`_
lists the covered kernels and the commands to run them locally.
