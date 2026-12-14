# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Packed-constant INT4 parity; enable the full model matrix with OLC_MUSE_INT4_FULL=1."""

import os
import unittest

from onnx_light.ext_test_case import ExtTestCase

from tools_ol_cpu.benchmark_matmul_nbits_parity import (
    BLOCK_SIZE,
    DTYPES,
    QWEN_INT8_PROJECTIONS,
    ROWS,
    VOCABULARY,
    fingerprint,
    make_inputs,
    make_model,
    memory_accounting,
    parse_args,
    projections,
    run_case,
)


class TestMatMulNBitsBenchmarkContract(ExtTestCase):
    def test_exact_projection_families(self):
        self.assertEqual(
            projections(),
            {
                "q": (6656, 4096),
                "attention_gate": (6656, 4096),
                "k": (6656, 256),
                "v": (6656, 256),
                "attention_output": (4096, 6656),
                "gate": (6656, 19968),
                "up": (6656, 19968),
                "down": (19968, 6656),
                "lm_head": (6656, VOCABULARY),
            },
        )
        self.assertEqual(VOCABULARY, 202048)
        self.assertEqual(ROWS, (1, 8, 128))
        self.assertEqual(DTYPES, ("float32", "float16", "bfloat16"))

    def test_workspace_bound_is_independent_of_projection_and_dtype(self):
        for dtype in DTYPES:
            for m in ROWS:
                for k, n in projections().values():
                    with self.subTest(dtype=dtype, m=m, k=k, n=n):
                        memory = memory_accounting(m, k, n, dtype)
                        self.assertEqual(memory["kernel_panel_workspace_bytes_per_worker"], 6144)
                        self.assertEqual(memory["kernel_full_weight_copy_bytes_per_run"], 0)
                        self.assertEqual(
                            memory["kernel_full_input_conversion_copy_bytes_per_run"], 0
                        )
                        self.assertEqual(memory["packed_initializer_bytes"], k * n // 2)
                        self.assertEqual(memory["avoided_full_float_weight_bytes"], k * n * 4)
                        self.assertIn("analytical", memory["kind"])
                        self.assertNotIn("rss", memory)

    def test_cli_defaults_are_small_and_expensive_matrix_is_explicit(self):
        args = parse_args([])
        self.assertFalse(args.full)
        self.assertEqual(args.threads, 1)
        self.assertGreater(args.repeat, 1)
        args = parse_args(["--full", "--projection", "down", "--m", "128", "--dtype", "float16"])
        self.assertTrue(args.full)
        self.assertEqual(args.projection, ["down"])
        self.assertEqual(args.m, [128])
        self.assertEqual(args.dtype, ["float16"])
        args = parse_args(["--accuracy-level", "4"])
        self.assertEqual(args.accuracy_level, 4)
        self.assertTrue(parse_args(["--qwen-int8"]).qwen_int8)
        self.assertTrue(parse_args(["--qwen-int8-decode"]).qwen_int8_decode)
        self.assertEqual(len(QWEN_INT8_PROJECTIONS), 6)

    def test_qwen_int8_graph_uses_symmetric_packed_weights(self):
        a, packed, scales = make_inputs(128, 512, 13, "float32", bits=8)
        self.assertEqual(a.shape, (128, 512))
        self.assertEqual(packed.shape, (13, 16, 32))
        model = make_model(128, 512, 13, "float32", packed, scales, accuracy_level=4, bits=8)
        attributes = {attribute.name: attribute.i for attribute in model.graph.node[0].attribute}
        self.assertEqual(attributes["bits"], 8)
        self.assertEqual(attributes["accuracy_level"], 4)

    def test_total_workspace_bound_respects_threads_tiles_and_participant_cap(self):
        for m, n, threads, participants in (
            (1, 1, 64, 1),
            (9, 33, 64, 4),
            (128, 202048, 4, 4),
            (128, 202048, 64, 32),
        ):
            with self.subTest(m=m, n=n, threads=threads):
                memory = memory_accounting(m, 6656, n, "float16", threads=threads)
                self.assertEqual(memory["kernel_workspace_bound_participants"], participants)
                self.assertEqual(
                    memory["kernel_panel_workspace_bytes_total_upper_bound"], 6144 * participants
                )
                self.assertIn("analytical", memory["kernel_workspace_bound_scope"])

    def test_accuracy4_prepared_storage_accounting(self):
        memory = memory_accounting(128, 6656, 256, "float32", threads=1, accuracy_level=4)
        self.assertEqual(memory["kernel_prepared_packed_weight_bytes"], 6656 * 256 // 2)
        self.assertEqual(memory["kernel_prepared_weight_sum_bytes"], 256 * 208 * 4)
        self.assertEqual(memory["kernel_prepared_scale_bytes"], 256 * 208 * 4)
        self.assertEqual(
            memory["kernel_accuracy4_workspace_bytes_per_worker"], 8 * 6656 + 8 * 208 * 4
        )
        self.assertEqual(
            memory["kernel_accuracy4_workspace_bytes_total_upper_bound"],
            8 * 6656 + 8 * 208 * 4,
        )

    def test_depth_pairs_prepared_storage_is_shared(self):
        k, n = 1536, 8960
        decode, prefill = (
            memory_accounting(m, k, n, "float32", threads=8, accuracy_level=4, depth_pairs=True)
            for m in (1, 128)
        )
        for memory in (decode, prefill):
            self.assertEqual(memory["kernel_prepared_packed_weight_bytes"], k * n // 2)
            self.assertEqual(memory["kernel_prepared_weight_sum_bytes"], 0)
        scratch = k + (k // 32) * 8
        self.assertEqual(decode["kernel_accuracy4_workspace_bytes_total_upper_bound"], scratch)
        self.assertEqual(
            prefill["kernel_accuracy4_workspace_bytes_total_upper_bound"], scratch * 32
        )


class TestMatMulNBitsConstantParity(ExtTestCase):
    def test_supported_quantization_contracts_match_ort(self):
        import numpy as np
        import onnxruntime as ort
        from onnx_light.onnx import numpy_helper
        from onnx_light.onnx.reference import ReferenceEvaluator
        from onnx_light_cpu import register_kernel_for_session

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        for name, block_size, zero in (("block_size", 64, None), ("zero_points", 32, 0x77)):
            with self.subTest(option=name):
                a, packed, scales = make_inputs(1, 64, 3, "float32", block_size=block_size)
                model = make_model(1, 64, 3, "float32", packed, scales, block_size=block_size)
                if zero is not None:
                    model.graph.node[0].input.append("zero_points")
                    model.graph.initializer.append(
                        numpy_helper.from_array(
                            np.full((3, 1), zero, dtype=np.uint8), name="zero_points"
                        )
                    )
                oracle = ort.InferenceSession(
                    model.SerializeToString(),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                expected = oracle.run(None, {"A": a})[0]
                session = ReferenceEvaluator(model)
                register_kernel_for_session(session, "com.microsoft", "MatMulNBits")
                actual = session.run(None, {"A": a})[0]
                self.assertEqualArray(expected, actual, rtol=3e-5, atol=3e-5)

    def test_rejects_unsupported_quantization_contracts(self):
        import numpy as np
        from onnx_light.onnx import helper, numpy_helper
        from onnx_light.onnx.reference import ReferenceEvaluator
        from onnx_light_cpu import register_kernel_for_session

        cases = (
            ("g_idx", 0, "g_idx is not supported"),
            ("block_size", 24, "power-of-two block_size"),
            ("accuracy_level", -1, "accuracy_level in"),
            ("accuracy_level", 5, "accuracy_level in"),
            ("weight_prepacked", 1, "weight_prepacked=0"),
        )
        for option, value, message in cases:
            with self.subTest(option=option, value=value):
                a, packed, scales = make_inputs(1, 64, 3, "float32")
                model = make_model(1, 64, 3, "float32", packed, scales)
                node = model.graph.node[0]
                if option == "g_idx":
                    node.input.extend(["", "g_idx"])
                    model.graph.initializer.append(
                        numpy_helper.from_array(np.arange(64, dtype=np.int32) // 32, name="g_idx")
                    )
                elif option in {"block_size", "accuracy_level"}:
                    for attribute in node.attribute:
                        if attribute.name == option:
                            attribute.i = value
                elif option == "weight_prepacked":
                    node.attribute.append(helper.make_attribute("weight_prepacked", value))
                with self.assertRaisesRegex((ValueError, RuntimeError), message):
                    session = ReferenceEvaluator(model)
                    register_kernel_for_session(session, "com.microsoft", "MatMulNBits")
                    session.run(None, {"A": a})

    def test_deterministic_packed_initializers_not_graph_inputs(self):
        import numpy as np
        from onnx_light.onnx import TensorProto

        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                a, packed, scales = make_inputs(8, 65, 33, dtype)
                self.assertEqual(
                    fingerprint(a, packed, scales), fingerprint(*make_inputs(8, 65, 33, dtype))
                )
                self.assertEqual(packed.dtype, np.uint8)
                self.assertEqual(packed.shape, (33, 3, BLOCK_SIZE // 2))
                self.assertEqual(scales.shape, (33, 3))
                self.assertLess(packed.nbytes + scales.nbytes, 65 * 33 * 4)
                model = make_model(8, 65, 33, dtype, packed, scales)
                self.assertEqual([value.name for value in model.graph.input], ["A"])
                self.assertEqual(
                    [value.name for value in model.graph.initializer], ["B", "scales"]
                )
                self.assertEqual(model.graph.initializer[0].data_type, TensorProto.UINT8)
                self.assertEqual(list(model.graph.initializer[0].dims), list(packed.shape))
                self.assertEqual(len(model.graph.node), 1)
                self.assertEqual(model.graph.node[0].op_type, "MatMulNBits")

    def test_ort_parity_constant_reuse_and_panel_tails(self):
        for dtype in DTYPES:
            for m, k, n in ((1, 33, 31), (8, 65, 32), (9, 97, 33), (128, 64, 17)):
                with self.subTest(dtype=dtype, m=m, k=k, n=n):
                    result = run_case("panel_tail", m, k, n, dtype, repeat=2, warmup=0)
                    self.assertTrue(result["constants_unchanged"])
                    self.assertGreater(len(result["cpu_samples_seconds"]), 0)
                    self.assertGreater(result["cpu_session_preparation_seconds"], 0)
                    self.assertGreater(result["cpu_first_run_seconds"], 0)
                    self.assertGreater(result["ort_first_run_seconds"], 0)
                    self.assertFalse(result["ort_allow_spinning"])
                    if dtype == "bfloat16" and result["ort_bfloat16_rejection"]:
                        self.assertIn("BF16-rounded", result["oracle"])

    def test_int8_bfloat16_oracle_preserves_bit_width(self):
        result = run_case(
            "int8_bfloat16",
            1,
            64,
            13,
            "bfloat16",
            repeat=1,
            warmup=0,
            accuracy_level=4,
            bits=8,
        )
        self.assertEqual(result["bits"], 8)
        self.assertEqual(result["memory"]["prepared_bytes"], 0)
        self.assertTrue(result["constants_unchanged"])

    def test_muse_key_projection_all_rows_and_dtypes(self):
        for dtype in DTYPES:
            for m in ROWS:
                with self.subTest(dtype=dtype, m=m):
                    result = run_case("k", m, *projections()["k"], dtype, repeat=2, warmup=0)
                    self.assertTrue(result["constants_unchanged"])

    @unittest.skipUnless(os.environ.get("OLC_MUSE_INT4_FULL") == "1", "expensive model matrix")
    def test_full_muse_projection_matrix(self):
        for name, (k, n) in projections().items():
            for m in ROWS:
                for dtype in DTYPES:
                    with self.subTest(projection=name, dtype=dtype, m=m):
                        result = run_case(name, m, k, n, dtype, repeat=2, warmup=0)
                        self.assertTrue(result["constants_unchanged"])


if __name__ == "__main__":
    unittest.main()
