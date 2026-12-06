import ast
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "train_3B_colab.ipynb"
CELLS = {
    cell["id"]: "".join(cell["source"])
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
}


class ColabGpuProfile(unittest.TestCase):
    def setUp(self):
        self.ns = {}
        exec(CELLS["colab-gpu-profile"].split("\n", 1)[1], self.ns)
        self.gib = self.ns["GIB"]
        self.torch = Mock(float16="torch.float16")
        self.torch.cuda.is_available.return_value = True
        torch_module = patch.dict(sys.modules, torch=self.torch)
        torch_module.start()
        self.addCleanup(torch_module.stop)

    def device(self, name, total, free):
        self.torch.cuda.get_device_properties.return_value = SimpleNamespace(
            name=name, total_memory=total * self.gib
        )
        self.torch.cuda.mem_get_info.return_value = (free * self.gib, total * self.gib)
        return self.ns["gpu_identity"](self.ns["cuda_hardware"]())

    def test_t4_preserves_existing_limits(self):
        expected = self.device("Tesla T4", 15, 14)
        for workload, cap in [("training", 12), ("comparison", 10)]:
            with self.subTest(workload=workload):
                dtype, hardware = self.ns["cuda_settings"](
                    "fp16", expected_gpu=expected, workload=workload
                )
                self.assertEqual(dtype, self.torch.float16)
                self.assertEqual(
                    hardware["pytorch_allocator_limit_bytes"], cap * self.gib
                )
                self.torch.cuda.set_per_process_memory_fraction.assert_called_with(
                    cap / 15, device=0
                )

    def test_a100_uses_detected_free_memory_for_both_capacities(self):
        for total, free in [(40, 35), (80, 72)]:
            with self.subTest(total=total):
                expected = self.device(f"NVIDIA A100-SXM4-{total}GB", total, free)
                self.assertEqual(
                    expected, {"family": "A100", "memory_bytes": total * self.gib}
                )
                for workload in ("training", "comparison"):
                    _, hardware = self.ns["cuda_settings"](
                        "fp16", expected_gpu=expected, workload=workload
                    )
                    cap = free - 4
                    self.assertEqual(
                        hardware["pytorch_allocator_limit_bytes"], cap * self.gib
                    )
                    self.torch.cuda.set_per_process_memory_fraction.assert_called_with(
                        cap / total, device=0
                    )
                resources = {"peak_cuda_reserved_bytes": cap * self.gib}
                self.assertEqual(
                    self.ns["check_preflight_memory"](resources, hardware),
                    cap * self.gib,
                )
                resources["peak_cuda_reserved_bytes"] += 1
                with self.assertRaisesRegex(RuntimeError, "A100.*allocator limit"):
                    self.ns["check_preflight_memory"](resources, hardware)

    def test_l4_memory_caps_and_minimum_free_memory(self):
        for workload, minimum, reserve in [("training", 16, 2), ("comparison", 14, 4)]:
            with self.subTest(workload=workload):
                for free in [22, minimum]:
                    expected = self.device("NVIDIA L4", 22, free)
                    self.assertEqual(
                        expected, {"family": "L4", "memory_bytes": 22 * self.gib}
                    )
                    dtype, hardware = self.ns["cuda_settings"](
                        "fp16", expected_gpu=expected, workload=workload
                    )
                    self.assertEqual(dtype, self.torch.float16)
                    self.assertEqual(
                        hardware["pytorch_allocator_limit_bytes"],
                        (free - reserve) * self.gib,
                    )
                    self.torch.cuda.set_per_process_memory_fraction.assert_called_with(
                        (free - reserve) / 22, device=0
                    )
                self.device("NVIDIA L4", 22, minimum - 1)
                self.torch.cuda.set_per_process_memory_fraction.reset_mock()
                with self.assertRaisesRegex(
                    RuntimeError, f"{workload} requires at least {minimum} GiB"
                ):
                    self.ns["cuda_settings"](
                        "fp16", expected_gpu=expected, workload=workload
                    )
                self.torch.cuda.set_per_process_memory_fraction.assert_not_called()

    def test_l4_training_allows_reported_preflight_allocation(self):
        total, initial_free = int(22.03 * self.gib), int(21.66 * self.gib)
        expected = self.device("NVIDIA L4", 22, 21)
        self.torch.cuda.get_device_properties.return_value.total_memory = total
        self.torch.cuda.mem_get_info.return_value = (initial_free, total)
        _, hardware = self.ns["cuda_settings"](
            "fp16",
            expected_gpu={**expected, "memory_bytes": total},
            workload="training",
        )
        reserved_and_requested = 18_360_565_760 + 656 * 1024**2
        self.assertLess(initial_free - 4 * self.gib, reserved_and_requested)
        self.assertLessEqual(
            reserved_and_requested, hardware["pytorch_allocator_limit_bytes"]
        )

    def test_resume_rejects_different_gpu_family_or_capacity(self):
        t4 = self.device("Tesla T4", 15, 14)
        a100 = self.device("NVIDIA A100-SXM4-40GB", 40, 35)
        with self.assertRaisesRegex(ValueError, "start a new RUN_ID"):
            self.ns["require_gpu"](self.ns["cuda_hardware"](), t4)
        self.device("NVIDIA A100-SXM4-80GB", 80, 75)
        with self.assertRaisesRegex(ValueError, "start a new RUN_ID"):
            self.ns["require_gpu"](self.ns["cuda_hardware"](), a100)

    def check_notebook_resume(self, name, total, free):
        source = CELLS["colab-run-storage"]
        with tempfile.TemporaryDirectory() as drive:
            scope = {
                "Path": lambda _: Path(drive),
                "drive": Mock(),
                "time": Mock(),
                "re": re,
                "json": json,
                "RUN_ID": "resume-example",
                "RUN_MODE": "new",
                "BUDGET_SECONDS": 3600,
                "TRY_CHALLENGER": True,
            }
            scope["time"].time.return_value = 100
            expected = self.device(name, total, free)
            with patch.dict(sys.modules, colab_gpu=SimpleNamespace(**self.ns)):
                exec(source, scope)
                self.assertEqual(scope["clock"]["gpu"], expected)
                self.assertFalse((scope["EXPERIMENT"] / "selection.json").exists())
                scope["RUN_MODE"] = "resume"
                scope["time"].time.return_value = 500
                self.device(name, total, free - 1)
                exec(source, scope)
                self.assertEqual(scope["DEADLINE"], 3700)
                self.device("Tesla T4", 15, 14)
                with self.assertRaisesRegex(ValueError, "start a new RUN_ID"):
                    exec(source, scope)

    def test_notebook_keeps_a100_profile_and_deadline_on_resume(self):
        self.check_notebook_resume("NVIDIA A100-SXM4-40GB", 40, 35)

    def test_notebook_keeps_l4_profile_and_deadline_on_resume(self):
        self.check_notebook_resume("NVIDIA L4", 22, 21)

    def test_training_uses_fixed_16k_context_without_reducing_patch_cap(self):
        config_cell = ast.parse(CELLS["c8867761"])
        assignment = next(
            node
            for node in config_cell.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "CONFIG"
                for target in node.targets
            )
        )
        ns = {"GPU": {"family": "L4"}}
        exec(
            compile(ast.Module(body=[assignment], type_ignores=[]), "<config>", "exec"),
            ns,
        )
        self.assertEqual(ns["CONFIG"]["max_seq_length"], 16_384)
        self.assertEqual(ns["CONFIG"]["max_patch_tokens"], 2048)

    def test_rejects_unsupported_gpu_or_insufficient_free_memory(self):
        with self.assertRaisesRegex(ValueError, "found NVIDIA H100"):
            self.device("NVIDIA H100", 80, 79)
        expected = self.device("NVIDIA A100-SXM4-40GB", 40, 15)
        with self.assertRaisesRegex(RuntimeError, "training requires at least 16 GiB"):
            self.ns["cuda_settings"]("fp16", expected_gpu=expected, workload="training")
        self.torch.cuda.set_per_process_memory_fraction.assert_not_called()
        self.torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Change runtime type"):
            self.ns["cuda_hardware"]()


class ColabTraining(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.output = self.root / "train"
        self.output.mkdir()
        self.checkpoints = self.output / "checkpoints"
        self.ns = {}
        exec(CELLS["t4-training-state"].split("\n", 1)[1], self.ns)

    def save(self, step, loss=None, scaler=True, epoch=1):
        source = self.root / f"local-{step}"
        source.mkdir()
        for name in self.ns["REQUIRED"] | {"scaler.pt"}:
            (source / name).write_bytes(str(step).encode())
        self.ns["atomic_json"](
            source / "trainer_state.json",
            {
                "global_step": step,
                "epoch": epoch,
                "max_steps": 12,
                "log_history": [{"step": step, "loss": 1.0}],
            },
        )
        path, record = self.ns["publish_checkpoint"](
            source, self.checkpoints, step, epoch, scaler
        )
        if loss is not None:
            self.ns["atomic_json"](path / "score.json", {"eval_loss": loss})
        return path, record

    def test_restore_falls_back_to_complete_unmodified_training_state(self):
        first, _ = self.save(1)
        newer, _ = self.save(2)
        (newer / "state" / "optimizer.pt").write_bytes(b"corrupt")
        (self.checkpoints / "checkpoint-3-interrupted").mkdir()
        scratch = self.root / "resume"
        scratch.mkdir()
        local, state = self.ns["restore_latest"](self.checkpoints, scratch)
        self.assertEqual(local, scratch / "checkpoint-1")
        self.assertEqual(state["global_step"], 1)
        for name in self.ns["REQUIRED"] | {"scaler.pt"}:
            self.assertEqual(
                (local / name).read_bytes(), (first / "state" / name).read_bytes()
            )
        self.assertTrue((newer / "rejected.json").exists())
        (first / "state" / "scheduler.pt").unlink()
        with self.assertRaisesRegex(ValueError, "refusing to restart"):
            self.ns["restore_latest"](self.checkpoints, self.root / "resume-again")

    def test_selection_pins_best_scored_checkpoint_and_exports_idempotently(self):
        best, _ = self.save(1, 0.5)
        self.save(2, 0.5)
        self.save(3, 0.7)
        self.save(4)
        self.ns["prune"](self.checkpoints)
        self.assertEqual(
            [row["step"] for _, row in self.ns["checkpoints"](self.checkpoints)],
            [4, 3, 1],
        )
        selection, state = self.ns["export_best"](self.output)
        self.assertEqual(selection["step"], 1)
        self.assertEqual(selection["checkpoint"], best.name)
        self.assertEqual(selection["eval_loss"], 0.5)
        self.assertEqual(
            self.ns["export_best"](self.output),
            (selection, state),
        )
        self.assertFalse((self.output / "adapter" / "optimizer.pt").exists())
        self.assertTrue((self.output / "adapter" / "tokenizer.json").exists())

    def test_unscored_deadline_export_and_log_rollback(self):
        self.save(1)
        self.save(2, epoch=0.25)
        selection, latest = self.ns["export_best"](self.output)
        self.assertIsNone(selection["eval_loss"])
        self.assertEqual(selection["step"], 2)
        self.ns["atomic_json"](
            self.output / "validation_history.json",
            {"1": {"eval_loss": 0.8}, "3": {"eval_loss": 0.1}},
        )
        (self.output / "metrics.jsonl").write_text('{"step":3,"loss":0.1}\n')
        self.ns["publish_logs"](self.output, latest, latest)
        rows = [
            json.loads(line)
            for line in (self.output / "metrics.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            rows, [{"step": 1, "eval_loss": 0.8}, {"step": 2, "loss": 1.0}]
        )
        self.assertEqual(self.ns["export_best"](self.output, 5), (None, None))

    def test_changed_run_inputs_are_rejected(self):
        path = self.output / "resume_identity.json"
        self.ns["require_identity"](path, {"train": "original"})
        self.ns["require_identity"](path, {"train": "original"})
        with self.assertRaisesRegex(ValueError, "refusing to resume"):
            self.ns["require_identity"](path, {"train": "changed order"})

    def test_deadline_and_challenger_promotion(self):
        has_time = self.ns["has_time"]
        self.assertTrue(has_time(100, 20, now=10))
        self.assertFalse(has_time(100, 20, now=10.1))
        costs = dict(startup=5, step=4, eval=20, save=3, export=2)
        self.assertEqual(self.ns["challenger_cost"](6, costs, 5), 60)
        primary = {"step": 9, "eval_loss": 0.5}
        choose = self.ns["choose_arm"]
        self.assertEqual(choose(primary, {"step": 9, "eval_loss": 0.49}), "challenger")
        for step, loss in [(8, 0.4), (9, 0.5), (9, None), (9, float("nan"))]:
            self.assertEqual(
                choose(primary, {"step": step, "eval_loss": loss}), "primary"
            )

    def load_callback(self):
        script = ast.parse(CELLS["0a978c1e"].split("\n", 1)[1])
        classes = [
            node
            for node in script.body
            if getattr(node, "name", "") in {"BudgetCallback", "InvalidValidationLoss"}
        ]
        torch = Mock()
        torch.cuda.max_memory_allocated.return_value = 10
        torch.cuda.max_memory_reserved.return_value = 12
        self.ns.update(TrainerCallback=object, math=math, torch=torch)
        exec(
            compile(ast.Module(body=classes, type_ignores=[]), "<callback>", "exec"),
            self.ns,
        )
        return self.ns["BudgetCallback"]

    def test_preflight_and_training_keep_gradient_checkpointing_enabled(self):
        body = ast.parse(CELLS["0a978c1e"].split("\n", 1)[1]).body
        main = next(node for node in body if getattr(node, "name", "") == "main")
        options = next(
            idx
            for idx, node in enumerate(main.body)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "options"
                for target in node.targets
            )
        )
        setup = ast.Module(body=main.body[options : options + 2], type_ignores=[])
        for smoke, max_steps in [(False, -1), (True, 1)]:
            scope = {
                "config": {
                    "training": {"gradient_checkpointing": True, "max_steps": -1}
                },
                "smoke": smoke,
            }
            exec(compile(setup, "<trainer options>", "exec"), scope)
            self.assertTrue(scope["options"]["gradient_checkpointing"])
            self.assertEqual(scope["options"]["max_steps"], max_steps)
            self.assertEqual(scope["config"]["training"]["max_steps"], -1)

    def test_checkpointing_guard_requires_each_decoder_layer_to_be_ready(self):
        klass = self.load_callback()
        self.ns["GradientCheckpointingLayer"] = SimpleNamespace
        callback = klass(self.output, self.root, 1000, {}, None, 5, True)
        args = SimpleNamespace(gradient_checkpointing=True)
        active = SimpleNamespace(
            gradient_checkpointing=True, _gradient_checkpointing_func=lambda: None
        )
        disabled = SimpleNamespace(gradient_checkpointing=False)
        missing_function = SimpleNamespace(gradient_checkpointing=True)
        for layers in ([], [active, disabled], [active, missing_function]):
            model = SimpleNamespace(modules=lambda: layers)
            with self.assertRaisesRegex(RuntimeError, "not active on the Qwen decoder"):
                callback.on_train_begin(args, None, None, model)
        with redirect_stdout(StringIO()) as output:
            callback.on_train_begin(
                args, None, None, SimpleNamespace(modules=lambda: [active])
            )
        self.assertIn(
            "Gradient checkpointing active on 1 decoder layers", output.getvalue()
        )

    def test_callback_requests_checkpoint_before_any_validation(self):
        klass = self.load_callback()
        costs = dict(step=0, save=1, eval=2, export=1)
        control = SimpleNamespace(should_training_stop=False, should_evaluate=False)
        state = SimpleNamespace(global_step=1, epoch=0.25, max_steps=12)
        cb = klass(self.output, self.root, 1000, costs, None, 5, False)
        with patch.dict(self.ns, has_time=lambda *_: True):
            cb.on_step_begin(None, state, control)
            cb.on_step_end(None, state, control)
            self.assertTrue(control.should_save)
            self.assertFalse(cb.score)
            self.assertFalse(control.should_evaluate)
            state.global_step, state.epoch = 4, 1.0
            cb.on_step_end(None, state, control)
            self.assertTrue(control.should_save)
            self.assertTrue(cb.score)
            self.assertFalse(control.should_evaluate)
        with patch.dict(self.ns, has_time=lambda *_: False):
            state.global_step, state.epoch = 6, 1.5
            cb.on_step_end(None, state, control)
            self.assertTrue(control.should_training_stop)
            self.assertTrue(control.should_save)
            self.assertEqual(cb.reason, "deadline")

    def test_invalid_validation_leaves_the_newest_checkpoint_recoverable(self):
        klass = self.load_callback()
        prior, _ = self.save(2, 0.6)
        latest, _ = self.save(3, epoch=1.5)
        shutil.move(latest / "state", self.root / "checkpoint-3")
        (latest / "complete.json").unlink()
        latest.rmdir()
        cb = klass(
            self.output,
            self.root,
            1000,
            dict(step=1, save=1, eval=1, export=1),
            None,
            5,
            False,
        )
        cb.score = True

        def evaluate():
            path, record = self.ns["checkpoints"](self.checkpoints)[0]
            self.assertEqual(record["step"], 3)
            self.ns["verify_checkpoint"](path, record)
            return {"eval_loss": float("nan")}

        cb.trainer = SimpleNamespace(
            accelerator=SimpleNamespace(scaler=object()), evaluate=evaluate
        )
        with patch.dict(self.ns, has_time=lambda *_: True):
            with self.assertRaises(self.ns["InvalidValidationLoss"]):
                cb.on_save(
                    None,
                    SimpleNamespace(global_step=3, epoch=1.5),
                    SimpleNamespace(should_training_stop=True),
                )
        selection, _ = self.ns["export_best"](self.output)
        self.assertEqual(selection["checkpoint"], prior.name)
        self.assertEqual(self.ns["checkpoints"](self.checkpoints)[0][1]["step"], 3)

    def test_frozen_winner_never_relaunches_a_trial(self):
        self.save(2, 0.7)
        selection, _ = self.ns["export_best"](self.output)
        challenger = self.root / "challenger"
        challenger.mkdir()
        self.output.rename(challenger / "train")
        self.ns["atomic_json"](
            self.root / "selection.json",
            {
                "winner": "challenger",
                "primary": {"status": "target_reached"},
                "challenger_status": "target_reached",
            },
        )
        launch = Mock()
        self.ns.update(
            EXPERIMENT=self.root,
            subprocess=SimpleNamespace(run=launch),
            state_read=self.ns["read"],
            read_config=lambda _: {},
            check_adapter=Mock(),
            file_digest=self.ns["file_hash"],
            bundle=object(),
        )
        for _ in range(2):
            exec(CELLS["fdd7ca90"], self.ns)
        launch.assert_not_called()
        self.assertEqual(self.ns["RUN"], challenger)
        self.assertEqual(self.ns["selected"], selection)

    def test_failed_dependency_install_shows_pip_error(self):
        run = Mock(
            return_value=SimpleNamespace(
                returncode=1,
                stdout="ERROR: No matching distribution found for xformers",
            )
        )
        constraints = self.root / "torch-constraints.txt"
        ns = {
            "sys": sys,
            "Path": lambda _: constraints,
            "subprocess": SimpleNamespace(
                run=run, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT
            ),
            "distributions": lambda: [SimpleNamespace(metadata={"Name": "triton"})],
            "version": {"torch": "2.9.0", "triton": "3.5.0"}.__getitem__,
        }
        with self.assertRaisesRegex(
            RuntimeError, "No matching distribution found for xformers"
        ):
            exec(CELLS["4e12c073"], ns)
        self.assertEqual(constraints.read_text(), "torch==2.9.0\ntriton==3.5.0\n")
        self.assertEqual(
            run.call_args.args[0][:4], [sys.executable, "-m", "pip", "install"]
        )

    def test_subprocess_failure_reports_traceback_and_preserves_attempt_logs(self):
        body = ast.parse(CELLS["fdd7ca90"]).body
        launcher = ast.Module(body=body[:3], type_ignores=[])
        ns = {
            "sys": sys,
            "WORK": self.root,
            "DATA": self.root,
            "sequences": self.root,
            "DEADLINE": 1,
            "subprocess": subprocess,
            "tempfile": tempfile,
        }
        exec(compile(launcher, "<training launcher>", "exec"), ns)
        script = self.root / "train_adapter.py"
        script.write_text(
            'print("starting preflight", flush=True)\n'
            'raise RuntimeError("actual CUDA or import error")\n',
            encoding="utf-8",
        )
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(
            ns["TrainingProcessError"]
        ) as failure:
            ns["run_training"](self.root, "smoke")
        self.assertIn("smoke subprocess exited with code 1", str(failure.exception))
        self.assertIn(
            "RuntimeError: actual CUDA or import error", str(failure.exception)
        )
        self.assertIn("starting preflight", output.getvalue())
        logs = list((self.root / "memory_preflight").glob("attempt-*.log"))
        self.assertEqual(len(logs), 1)
        self.assertIn(str(logs[0]), str(failure.exception))
        self.assertIn("RuntimeError: actual CUDA or import error", logs[0].read_text())

        script.write_text('print("retry success")\n', encoding="utf-8")
        with redirect_stdout(output):
            ns["run_training"](self.root, "smoke")
        self.assertEqual(len(list(logs[0].parent.glob("attempt-*.log"))), 2)
        self.assertIn("RuntimeError: actual CUDA or import error", logs[0].read_text())


if __name__ == "__main__":
    unittest.main()
