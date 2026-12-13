import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "run_infer_after_train_generic.sbatch"


class LauncherTest(unittest.TestCase):
    def run_launcher(self, both):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ckpts/test-exp/v0-test-hf").mkdir(parents=True)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            mock = bin_dir / "sbatch"
            mock.write_text("#!/usr/bin/env python3\nimport json,os,sys\n"
                            "with open(os.environ['CALLS'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                            "print('12345')\n")
            mock.chmod(0o755)
            script = SCRIPT.read_text().replace(
                "cd /home/haolingp/CMU_research_SMT/scripts/infer", f'cd "{root}"').replace(
                "BASE=/data/user_data/haolingp/ckpts/infinisst-omni/${EXP}", f'BASE="{root}/ckpts/${{EXP}}"').replace(
                "/tmp/${EXP}_infer_eval_jids.txt", str(root / "job_ids.txt"))
            env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
                   "EXP": "test-exp", "RUN_SIMULTST": "1" if both else "0",
                   "CHILD_EXCLUDE_ENCODED": "babel-o9-24;babel-q9-32;babel-t5-28",
                   "CHILD_PARTITION": "preempt", "CHILD_GPU_QOS": "preempt_qos",
                   "CKPTS_FILE": str(root / "acl.txt"), "CKPTS_SIMULTST_FILE": str(root / "tst.txt"),
                   "PIPELINE_MANIFEST": str(root / "manifest.txt"), "CALLS": str(root / "calls.jsonl")}
            subprocess.run(["bash"], input=script, text=True, env=env, check=True, capture_output=True)
            return [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]

    def test_all_four_jobs_inherit_exclusions_and_requeue(self):
        calls = self.run_launcher(True)
        self.assertEqual(len(calls), 4)
        for args in calls:
            self.assertIn("--exclude=babel-o9-24,babel-q9-32,babel-t5-28", args)
            self.assertIn("--requeue", args)
            self.assertIn("--partition=preempt", args)
            self.assertIn("--qos=preempt_qos", args)
        for index in (0, 2):
            self.assertEqual(calls[index][-1], "Standard")
        for index in (1, 3):
            self.assertIn("--dependency=afterok:12345", calls[index])
        self.assertEqual(calls[1][-1], "run_eval_all_ckpts.sbatch")
        self.assertEqual(calls[3][-1], "run_eval_all_ckpts_simultst.sbatch")

    def test_acl_only_preserved(self):
        self.assertEqual(len(self.run_launcher(False)), 2)


if __name__ == "__main__":
    unittest.main()
