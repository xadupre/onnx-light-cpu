# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""ORT parity of the contrib FusedMatMul kernel, including constant weights."""

import unittest

import numpy as np
import onnxruntime

from onnx_light.ext_test_case import ExtTestCase
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx import TensorProto
from onnx_light.onnx.reference import ReferenceEvaluator
from onnx_light_cpu import register_kernels_global


def _fused_model(elem_type, a_shape, b_shape, b_value=None, **attributes):
    initializers = [] if b_value is None else [onh.from_array(b_value, "B")]
    inputs = [oh.make_tensor_value_info("A", elem_type, a_shape)]
    if b_value is None:
        inputs.append(oh.make_tensor_value_info("B", elem_type, b_shape))
    return oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "FusedMatMul", ["A", "B"], ["Y"], domain="com.microsoft", **attributes
                )
            ],
            "fused_matmul",
            inputs,
            [oh.make_tensor_value_info("Y", elem_type, None)],
            initializers,
        ),
        ir_version=10,
        opset_imports=[oh.make_opsetid("", 20), oh.make_opsetid("com.microsoft", 1)],
    )


def _ort(model):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


class TestFusedMatMul(ExtTestCase):
    def test_constant_weight_parity(self):
        register_kernels_global()
        rng = np.random.default_rng(1273)
        for dtype, elem_type, tolerance in (
            (np.float32, TensorProto.FLOAT, 1e-4),
            (np.float16, TensorProto.FLOAT16, 2e-2),
        ):
            for alpha in (1.0, 0.25):
                with self.subTest(dtype=dtype, alpha=alpha):
                    a = rng.standard_normal((3, 16, 64)).astype(dtype)
                    b = rng.standard_normal((48, 64)).astype(dtype)
                    model = _fused_model(elem_type, a.shape, b.shape, b, transB=1, alpha=alpha)
                    actual = ReferenceEvaluator(model).run(None, {"A": a})[0]
                    expected = _ort(model).run(None, {"A": a})[0]
                    self.assertEqual(actual.dtype, dtype)
                    self.assertEqualArray(expected, actual, atol=tolerance, rtol=tolerance)
                    reference = alpha * (a.astype(np.float64) @ b.astype(np.float64).T)
                    self.assertEqualArray(
                        reference.astype(dtype), actual, atol=tolerance * 10, rtol=tolerance
                    )

    def test_decode_attention_scores_parity(self):
        register_kernels_global()
        rng = np.random.default_rng(6326)
        q = rng.standard_normal((1, 2, 1, 32)).astype(np.float16)
        k = rng.standard_normal((1, 2, 7, 32)).astype(np.float16)
        model = _fused_model(TensorProto.FLOAT16, q.shape, k.shape, transB=1, alpha=0.125)
        feeds = {"A": q, "B": k}
        actual = ReferenceEvaluator(model).run(None, feeds)[0]
        expected = _ort(model).run(None, feeds)[0]
        self.assertEqual(actual.shape, (1, 2, 1, 7))
        self.assertEqualArray(expected, actual, atol=2e-3, rtol=2e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
