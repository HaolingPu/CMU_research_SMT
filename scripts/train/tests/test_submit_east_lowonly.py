import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TRAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN))
import submit_east_lowonly_ablation as submit


class SubmissionTest(unittest.TestCase):
    def exercise(self, queue, execute=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged = root / "code/scripts/train"
            staged.mkdir(parents=True)
            (staged / "train_consensus_s.sh").write_bytes((TRAIN / "train_consensus_s.sh").read_bytes())
            argv = ["submit", "--run-root", directory, "--variant", "new-low-only",
                    "--exclude", "node-a,node-b", "--pilot-job", "10", "--prior-eval-gate", "20",
                    "--allowed-existing-gpu-jobs", "10,30"]
            if execute:
                argv.append("--submit")
            calls, releases = [], []

            def output(command, **kwargs):
                if command[0] == "squeue":
                    return queue
                calls.append((command, kwargs["env"]))
                return str(100 + len(calls))

            with patch.object(sys, "argv", argv), patch.object(submit.subprocess, "check_output", output), \
                    patch.object(submit.subprocess, "run", lambda command, **kw: releases.append(command)), \
                    contextlib.redirect_stdout(io.StringIO()):
                submit.main()
                manifest = root / "run_manifest.txt"
                if execute:
                    self.assertTrue(manifest.exists())
                    with self.assertRaisesRegex(RuntimeError, "Manifest already exists"):
                        submit.main()
                else:
                    self.assertFalse(manifest.exists())
            return calls, releases

    def test_dependencies_and_both_evaluations(self):
        calls, releases = self.exercise("30_8|RUNNING|gres/gpu:L40S:1|(null)\n")
        self.assertEqual(len(calls), 4)
        self.assertIn("--dependency=afterok:101,afterany:10", calls[1][0])
        self.assertIn("--dependency=afterok:102:20", calls[2][0])
        self.assertIn("--dependency=afterany:103", calls[3][0])
        self.assertEqual(calls[1][1]["VARIANT_TAG"], "new-low-only")
        self.assertEqual(calls[2][1]["RUN_SIMULTST"], "1")
        self.assertEqual(calls[2][1]["CHILD_EXCLUDE_ENCODED"], "node-a;node-b")
        self.assertTrue(all("--requeue" in call[0] and "--hold" in call[0] for call in calls))
        self.assertEqual([r[-1] for r in releases], ["104", "103", "102", "101"])

    def test_unknown_gpu_job_blocks_submission(self):
        with self.assertRaisesRegex(RuntimeError, "Unaccounted GPU job"):
            self.exercise("99_0|PENDING|gres/gpu:L40S:4|(null)\n")

    def test_dry_run_does_not_submit(self):
        self.assertEqual(self.exercise("", execute=False), ([], []))


if __name__ == "__main__":
    unittest.main()
