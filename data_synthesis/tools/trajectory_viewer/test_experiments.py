import copy
import json
from pathlib import Path
import tempfile
import unittest

from manage_experiments import by_id, sha, validate_new


class PublishGuardTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "root"
        self.incoming = Path(self.temp.name) / "incoming"
        self.old_path = self.root / "source_only_boundary/data/review.json"
        self.new_path = self.incoming / "suffix_icl_v3/data/review.json"
        self.input_path = self.incoming / "input_50.tsv"
        self.incoming.mkdir()
        self.input_path.write_text("frozen input")
        self.ids = [f"case_{i}" for i in range(50)]
        self.registry = {"case_ids": self.ids, "input_sha256": sha(self.input_path),
                         "experiments": [{"id": "suffix_icl_v3", "run_name": "test"}]}
        self.cases = [{"utt_id": uid, "source_full_text": "Hello.", "src_text_full": ["Hello."],
                       "reference_text": "translation", "prediction": "translation",
                       "decoder_settings": {"targeted_sampler_context": "source-only"},
                       "steps": [{"step": 1, "source_chunk": "Hello.", "translation_delta": "translation", "action": "WRITE"}]}
                      for uid in self.ids]
        self.save(self.old_path, {"cases": self.cases})
        self.new = copy.deepcopy(self.cases)
        for case in self.new:
            case["decoder_settings"]["targeted_prompt_version"] = "future_set_v3_suffix_icl"
            raw = {**case, "src_trajectory": ["Hello."], "target_trajectory": ["translation"], "actions": ["WRITE"]}
            self.save(self.incoming / "suffix_icl_v3/raw/per_utt" / (case["utt_id"] + ".json"), raw)
            log = self.incoming / "suffix_icl_v3/raw/verbose" / ("verbose_" + case["utt_id"] + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("test verbose evidence")
            self.save(self.incoming / "suffix_icl_v3/data/consensus" / (case["utt_id"] + ".json"), {})
        self.save(self.new_path, {"cases": self.new})
        self.save(self.incoming / "READY.json", {"run_name": "test", "input_sha256": self.registry["input_sha256"]})
        self.save(self.incoming / "pilot_summary.json", {"summary": {"suffix_icl_v3": {"valid_cases": 50}}})

    def save(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def test_complete_bundle_validates_without_modifying_old(self):
        before = sha(self.old_path)
        validate_new(self.root, self.incoming, self.registry)
        self.assertEqual(before, sha(self.old_path))

    def test_partial_and_duplicate_bundles_rejected(self):
        for cases in (self.cases[:-1], self.cases[:-1] + [self.cases[0]]):
            with self.assertRaises(ValueError):
                by_id({"cases": cases}, self.ids)

    def test_changed_source_or_settings_rejected(self):
        for key, value in (("source_full_text", "changed"), ("reference_text", "changed"),
                           ("prediction", "incomplete"), ("decoder_settings", {"targeted_prompt_version": "future_set_v2_two_groups"})):
            changed = copy.deepcopy(self.new)
            changed[0][key] = value
            self.save(self.new_path, {"cases": changed})
            with self.assertRaises(ValueError, msg=key):
                validate_new(self.root, self.incoming, self.registry)

    def test_changed_input_bytes_rejected(self):
        self.input_path.write_text("new selection")
        with self.assertRaises(ValueError):
            validate_new(self.root, self.incoming, self.registry)

    def test_missing_log_rejected(self):
        (self.incoming / "suffix_icl_v3/raw/verbose/verbose_case_0.log").unlink()
        with self.assertRaises(ValueError):
            validate_new(self.root, self.incoming, self.registry)

    def test_raw_settings_mismatch_rejected(self):
        raw = self.incoming / "suffix_icl_v3/raw/per_utt/case_0.json"
        data = json.loads(raw.read_text())
        data["decoder_settings"]["targeted_sampler_context"] = "source-and-target"
        self.save(raw, data)
        with self.assertRaises(ValueError):
            validate_new(self.root, self.incoming, self.registry)


if __name__ == "__main__":
    unittest.main()
