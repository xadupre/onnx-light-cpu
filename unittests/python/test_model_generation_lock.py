import argparse
import multiprocessing
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools_ol_cpu._model_generation import _ensure_generated, generated_model_path, resolve_model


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


class TestModelGenerationLock(unittest.TestCase):
    def test_concurrent_generation_reuses_published_model(self):
        context = multiprocessing.get_context("spawn")
        with TemporaryDirectory() as workdir:
            destination = Path(workdir) / "cache" / "model.onnx"
            started = [context.Event(), context.Event()]
            entered = [context.Event(), context.Event()]
            release = context.Event()
            processes = [
                context.Process(
                    target=_generate, args=(destination, started[i], entered[i], release)
                )
                for i in range(2)
            ]
            try:
                processes[0].start()
                self.assertTrue(entered[0].wait(10))
                processes[1].start()
                self.assertTrue(started[1].wait(10))
                self.assertFalse(entered[1].wait(1))
            finally:
                release.set()
                for process in processes:
                    if process.pid is not None:
                        process.join(15)
                        if process.is_alive():
                            process.terminate()
                            process.join()
            self.assertEqual([process.exitcode for process in processes], [0, 0])
            self.assertFalse(entered[1].is_set())
            self.assertEqual(destination.read_text(), "model")
            self.assertEqual(
                (destination.parent / "checkpoint" / "weights").read_text(), "weights"
            )

    def test_existing_model_is_not_reused_before_export_finishes(self):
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
                self.assertTrue(entered.wait(10))
                consumer.start()
                self.assertTrue(resolving.wait(10))
                self.assertFalse(finished.wait(1))
            finally:
                release.set()
                for process in (producer, consumer):
                    if process.pid is not None:
                        process.join(15)
                        if process.is_alive():
                            process.terminate()
                            process.join()
            self.assertEqual((producer.exitcode, consumer.exitcode), (0, 0))
            self.assertTrue(finished.is_set())

    def test_lock_is_released_after_failure(self):
        with TemporaryDirectory() as workdir:
            destination = Path(workdir) / "model.onnx"

            def fail():
                raise ValueError("export failed")

            with self.assertRaisesRegex(ValueError, "export failed"):
                _ensure_generated(destination, fail)
            _ensure_generated(destination, lambda: destination.write_text("model"))
            self.assertEqual(destination.read_text(), "model")


if __name__ == "__main__":
    unittest.main()
