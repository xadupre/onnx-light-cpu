# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

import numpy

import onnx_light.onnx.helper as oh
from onnx_light.ext_test_case import ExtTestCase
from onnx_light.onnx import TensorProto
from onnx_light.onnx.reference import ReferenceEvaluator
from onnx_light_cpu import register_kernels, set_kernel_usage_recording, used_kernel_names


def _special_mean_case(dtype, proto):
    """Returns a ReduceMean model, an input with special values and the output of
    onnx-light's built-in kernel, computed before ``register_kernels`` replaces it."""
    big = numpy.finfo(dtype).max
    x = numpy.array(
        [
            [-numpy.inf] + [big] * 15,
            [big] * 15 + [-numpy.inf],
            [numpy.inf] + [1] * 14 + [-numpy.inf],
            [numpy.nan] + [big] * 15,
            [big] * 16,
        ],
        dtype=dtype,
    )
    model = oh.make_model(
        oh.make_graph(
            [oh.make_node("ReduceMean", ["X", "axes"], ["Y"], keepdims=0)],
            "special_mean",
            [oh.make_tensor_value_info("X", proto, x.shape)],
            [oh.make_tensor_value_info("Y", proto, [x.shape[0]])],
            [oh.make_tensor("axes", TensorProto.INT64, [1], [-1])],
        ),
        opset_imports=[oh.make_opsetid("", 18)],
    )
    (expected,) = ReferenceEvaluator(model).run(None, {"X": x})
    return model, x, expected


_SPECIAL_MEAN_CASES = {
    dtype.__name__: _special_mean_case(dtype, proto)
    for dtype, proto in (
        (numpy.float64, TensorProto.DOUBLE),
        (numpy.float32, TensorProto.FLOAT),
        (numpy.float16, TensorProto.FLOAT16),
    )
}


class TestTransformerTensorKernels(ExtTestCase):
    def run_kernel(self, node, value, dtype, output_shape, initializers=()):
        actual, used = self.run_graph(
            node, {"X": value}, {"X": dtype}, dtype, output_shape, initializers
        )
        self.assertEqual(actual.dtype, value.dtype)
        return actual, used

    def run_graph(self, node, feeds, input_types, dtype, output_shape, initializers=()):
        register_kernels()
        graph = oh.make_graph(
            [node],
            node.op_type,
            [oh.make_tensor_value_info(k, input_types[k], v.shape) for k, v in feeds.items()],
            [oh.make_tensor_value_info("Y", dtype, output_shape)],
            initializers,
        )
        model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])
        session = ReferenceEvaluator(model, cpu_execution={"num_threads": 4})
        set_kernel_usage_recording(session, True)
        (actual,) = session.run(None, feeds)
        return actual, used_kernel_names(session)

    def test_attention_transposes(self):
        x = numpy.arange(7 * 13 * 5, dtype=numpy.float16).reshape(1, 7, 13, 5)
        for perm in ([0, 2, 1, 3], [0, 1, 3, 2], [2, 1, 3, 0], None):
            with self.subTest(perm=perm):
                expected = x.transpose(perm)
                attrs = {} if perm is None else {"perm": perm}
                node = oh.make_node("Transpose", ["X"], ["Y"], **attrs)
                actual, used = self.run_kernel(node, x, TensorProto.FLOAT16, expected.shape)
                self.assertEqualArray(expected, actual)
                self.assertIn("onnx_light_cpu::Transpose", used)

    def test_reduce_mean_axes(self):
        x = (numpy.arange(79 * 521, dtype=numpy.int32) % 17).astype(numpy.float16)
        x = x.reshape(79, 1, 521)
        for axes in ([-1], [0], [0, 2]):
            with self.subTest(axes=axes):
                expected = x.mean(axis=tuple(axes), keepdims=False)
                node = oh.make_node("ReduceMean", ["X", "axes"], ["Y"], keepdims=0)
                init = oh.make_tensor("axes", TensorProto.INT64, [len(axes)], axes)
                actual, used = self.run_kernel(
                    node, x, TensorProto.FLOAT16, expected.shape, [init]
                )
                self.assertEqualArray(expected, actual)
                self.assertIn("onnx_light_cpu::ReduceMean", used)

    def test_reduce_mean_special_values(self):
        for dtype, (model, x, expected) in _SPECIAL_MEAN_CASES.items():
            with self.subTest(dtype=dtype):
                register_kernels()
                session = ReferenceEvaluator(model, cpu_execution={"num_threads": 4})
                set_kernel_usage_recording(session, True)
                (actual,) = session.run(None, {"X": x})
                self.assertEqualArray(expected, actual)
                self.assertIn("onnx_light_cpu::ReduceMean", used_kernel_names(session))

    def test_where_strings(self):
        cases = [
            ((2, 3), (), (2, 3)),
            ((3, 1), (1, 4), (3, 1)),
            ((0, 2), (1, 2), ()),
        ]
        for cond_shape, x_shape, y_shape in cases:
            with self.subTest(cond=cond_shape, x=x_shape, y=y_shape):
                cond = (numpy.arange(int(numpy.prod(cond_shape))) % 2 == 0).reshape(cond_shape)
                x = numpy.array(
                    [f"x{i}" for i in range(int(numpy.prod(x_shape)))], dtype=object
                ).reshape(x_shape)
                y = numpy.array(
                    [f"y{i}" for i in range(int(numpy.prod(y_shape)))], dtype=object
                ).reshape(y_shape)
                expected = numpy.where(cond, x, y)
                node = oh.make_node("Where", ["C", "X", "Z"], ["Y"])
                actual, used = self.run_graph(
                    node,
                    {"C": cond, "X": x, "Z": y},
                    {"C": TensorProto.BOOL, "X": TensorProto.STRING, "Z": TensorProto.STRING},
                    TensorProto.STRING,
                    expected.shape,
                )
                self.assertEqual(expected.shape, actual.shape)
                self.assertEqual(expected.tolist(), actual.tolist())
                self.assertIn("onnx_light_cpu::Where", used)

    def test_where_broadcasting(self):
        rng = numpy.random.default_rng(3)
        cases = [
            ((1, 1, 33, 1029), (), ()),
            ((3, 1, 17), (1, 5, 1), (3, 5, 17)),
            ((7,), (2, 1, 7), (1,)),
        ]
        for cond_shape, x_shape, y_shape in cases:
            with self.subTest(cond=cond_shape, x=x_shape, y=y_shape):
                cond = rng.random(cond_shape) > 0.5
                x = rng.standard_normal(x_shape).astype(numpy.float16)
                y = rng.standard_normal(y_shape).astype(numpy.float16)
                expected = numpy.where(cond, x, y)
                node = oh.make_node("Where", ["C", "X", "Z"], ["Y"])
                actual, used = self.run_graph(
                    node,
                    {"C": cond, "X": x, "Z": y},
                    {"C": TensorProto.BOOL, "X": TensorProto.FLOAT16, "Z": TensorProto.FLOAT16},
                    TensorProto.FLOAT16,
                    expected.shape,
                )
                self.assertEqualArray(expected, actual)
                self.assertIn("onnx_light_cpu::Where", used)
