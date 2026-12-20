.. _l-next-steps:

Next Steps
==========

Performance roadmaps for the kernels that ``onnx-light-cpu`` plans to
optimize next.
Completed plans are kept in the :doc:`2026 archive <2026/index>`.

.. toctree::
    :maxdepth: 1
    :hidden:

    2026/2026_09_avx2_gemm_matmul
    2026/2026_08_qwen3_inference
    2026/2026_09_qwen3_operator_slice
    2026/2026_09_avx2_activation_normalization
    2026/2026_09_qwen3_missing_kernels
    2026/2026_08_conv
    2026/2026_08_unary_elementwise
    2026/2026_08_elementwise_kernel_tuning
    2026/2026_08_svm
    2026/2026_08_kv_cache
    2026/2026_09_avx2_performance
    2026/2026_09_avx2_diagnostic_baseline
    2026/2026_09_avx2_matrix_kernel_improvements
    2026/index

December 2026 review
--------------------

* **Qwen3:** The individual CPU kernels now include INT64 ``ReduceSum``
  and prepared INT4 ``MatMulNBits`` for eligible decode and prefill paths.
  The next correctness milestone is a deterministic decoder block with FP32
  projections, explicit execution ownership, and ONNX Runtime comparisons.
  Then validate the same block with INT4 projections and the existing
  tensor-based GQA cache across prefill and consecutive decode calls. The
  frozen-model benchmark and persistent-cache work remain separate milestones.
* **AVX2:** The activation corpus has been measured, and native AVX2 matrix
  follow-ups have reproduced and reduced specific gaps. Neither result closes
  the full parity gate. Remeasure the remaining cases with isolated runtimes
  on pinned AVX2 hardware before choosing further kernel work.

Started
-------

.. list-table::
    :header-rows: 1
    :widths: 35 65
    :class: sphinx-datatable

    * - Plan
      - Contribution
    * - :doc:`AVX2 performance <2026/2026_09_avx2_performance>`
      - Uses the explicit AVX2 SIMD ceiling to measure and rank the remaining
        gaps below the completed AVX-512 paths before optimizing matrix,
        Attention, activation, normalization, unary, and binary workloads.
        The :doc:`isolated-runtime diagnostic baseline
        <2026/2026_09_avx2_diagnostic_baseline>` identifies matrix and Attention
        priorities and a thread-pool interference bias in the existing runner.
        The :doc:`matrix kernel follow-up
        <2026/2026_09_avx2_matrix_kernel_improvements>` delivers measured
        FP16 packing and FP16/FP32 single-row improvements; full ORT parity
        remains open.
    * - :doc:`AVX2 activation and normalization gap closure
        <2026/2026_09_avx2_activation_normalization>`
      - Fixes a serialized Float16 RMSNormalization reduction. The later
        :doc:`isolated activation audit <2026/2026_09_avx2_performance>`
        covers the full activation selection; eight supported benchmark
        combinations trailed ONNX Runtime in that run.
    * - :doc:`AVX2 Gemm and MatMul gap closure <2026/2026_09_avx2_gemm_matmul>`
      - Records native AVX2 follow-up measurements and targeted FP32/FP16
        improvements. Residual shape gaps and dedicated-machine multithread
        acceptance remain open.
    * - :doc:`Qwen3 missing kernels <2026/2026_09_qwen3_missing_kernels>`
      - Tracks the delivered INT4 projection paths and individual Qwen3
        operators, and the remaining block-level correctness and performance
        evidence.
    * - :doc:`Qwen3 non-MatMulNBits operators
        <2026/2026_09_qwen3_operator_slice>`
      - The input, layout, activation, and normalization kernels are
        available. The FP32-projection block and metadata/view acceptance
        remain open.

Planned
-------

.. list-table::
    :header-rows: 1
    :widths: 35 65
    :class: sphinx-datatable

    * - Plan
      - Contribution
    * - :doc:`Qwen3 inference <2026/2026_08_qwen3_inference>`
      - Freezes the audited end-to-end model benchmark, then builds the
        canonical batch-1 INT4 and persistent-decode path on top of the
        delivered GQA, RMSNormalization, and Sigmoid primitives.

Discussion
----------

.. list-table::
    :header-rows: 1
    :widths: 35 65
    :class: sphinx-datatable

    * - Plan
      - Contribution
    * - :doc:`Conv <2026/2026_08_conv>`
      - Defines prepared convolution plans and specialized algorithms that
        avoid a universal materialized ``im2col`` path.
    * - :doc:`Unary elementwise <2026/2026_08_unary_elementwise>`
      - Unifies scalar, SIMD, traversal, and scheduling implementations across
        unary operators.
    * - :doc:`Processor-aware tuning
        <2026/2026_08_elementwise_kernel_tuning>`
      - Defines calibration and persistence of processor-specific elementwise
        thresholds.
    * - :doc:`SVM <2026/2026_08_svm>`
      - Defines prepared SVM classification and regression kernels.
    * - :doc:`Persistent KV cache <2026/2026_08_kv_cache>`
      - Defines mutable, paged, and optionally quantized cache storage that
        avoids copying complete past K/V tensors during decode.
