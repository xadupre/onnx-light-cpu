import argparse
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

from tools_ol_cpu._model_generation import (
    _ensure_generated,
    generated_model_path,
    resolve_model,
    resolve_model_precisions,
)


def _generate(destination, started, entered, release):
    def build():
        destination.write_text("model")
        entered.set()
        if not release.wait(10):
            raise TimeoutError("generation was not released")
        checkpoint = destination.parent / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "weights").write_text("weights")

    started.set()
    _ensure_generated(destination, build)


def _resolve(cache, started, finished):
    args = argparse.Namespace(
        model=None,
        model_id="org/model",
        pretrained=False,
        model_dtype="float32",
        num_hidden_layers=-1,
        model_cache=cache,
    )
    started.set()
    resolve_model(args, argparse.ArgumentParser(), lambda message: None)
    finished.set()


def test_concurrent_generation_reuses_published_model():
    context = multiprocessing.get_context("spawn")
    with TemporaryDirectory() as workdir:
        destination = Path(workdir) / "cache" / "model.onnx"
        started = [context.Event(), context.Event()]
        entered = [context.Event(), context.Event()]
        release = context.Event()
        processes = [
            context.Process(target=_generate, args=(destination, started[i], entered[i], release))
            for i in range(2)
        ]
        try:
            processes[0].start()
            assert entered[0].wait(10)
            processes[1].start()
            assert started[1].wait(10)
            assert not entered[1].wait(1)
        finally:
            release.set()
            for process in processes:
                if process.pid is not None:
                    process.join(15)
                    if process.is_alive():
                        process.terminate()
                        process.join()
        assert [process.exitcode for process in processes] == [0, 0]
        assert not entered[1].is_set()
        assert destination.read_text() == "model"
        assert (destination.parent / "checkpoint" / "weights").read_text() == "weights"


def test_existing_model_is_not_reused_before_export_finishes():
    context = multiprocessing.get_context("spawn")
    with TemporaryDirectory() as workdir:
        destination = generated_model_path("org/model", False, -1, "float32", workdir)
        started, entered, release = context.Event(), context.Event(), context.Event()
        resolving, finished = context.Event(), context.Event()
        producer = context.Process(
            target=_generate, args=(destination, started, entered, release)
        )
        consumer = context.Process(target=_resolve, args=(workdir, resolving, finished))
        try:
            producer.start()
            assert entered.wait(10)
            consumer.start()
            assert resolving.wait(10)
            assert not finished.wait(1)
        finally:
            release.set()
            for process in (producer, consumer):
                if process.pid is not None:
                    process.join(15)
                    if process.is_alive():
                        process.terminate()
                        process.join()
        assert (producer.exitcode, consumer.exitcode) == (0, 0)
        assert finished.is_set()


def test_lock_is_released_after_failure():
    with TemporaryDirectory() as workdir:
        destination = Path(workdir) / "model.onnx"

        def fail():
            raise ValueError("export failed")

        try:
            _ensure_generated(destination, fail)
        except ValueError as exc:
            assert str(exc) == "export failed"
        else:
            raise AssertionError("export failure was not propagated")
        _ensure_generated(destination, lambda: destination.write_text("model"))
        assert destination.read_text() == "model"


def test_generated_precision_cache_reused():
    with TemporaryDirectory() as workdir:
        model = Path(workdir) / "model.onnx"
        paths = {}
        for dtype in ("float16", "bfloat16"):
            path = model.parent / f"precision-{dtype}" / "model.onnx"
            path.parent.mkdir()
            path.write_text(dtype)
            paths[dtype] = path
        assert resolve_model_precisions(model, paths, lambda message: None) == paths


def test_generated_precision_requires_source_checkpoint():
    with TemporaryDirectory() as workdir:
        model = Path(workdir) / "model.onnx"
        try:
            resolve_model_precisions(model, ("float16",), lambda message: None)
        except FileNotFoundError as exc:
            assert str(model.parent / "checkpoint") in str(exc)
        else:
            raise AssertionError("missing checkpoint was not reported")
