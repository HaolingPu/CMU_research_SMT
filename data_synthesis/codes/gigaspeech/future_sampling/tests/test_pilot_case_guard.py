import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimental"))
import pilot_case_guard as guard


class PilotGuardTest(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "case", "src_text": "Hello.", "src_trajectory": "['Hello.']"}
        self.settings = guard.expected_settings('', 1015, 1)
        self.result = {"utt_id": "case", "source_full_text": "Hello.",
                       "src_trajectory": ['Hello.'], "target_trajectory": ['translation'],
                       "actions": ['WRITE'], "prediction": 'translation',
                       "decoder_settings": self.settings}

    def test_complete_case_validates(self):
        guard.validate_result(self.result, self.row, self.settings)

    def test_missing_chunks_cannot_complete(self):
        self.result['target_trajectory'] = []
        with self.assertRaises(ValueError):
            guard.validate_result(self.result, self.row, self.settings)

    def test_legacy_missing_version_is_only_v2(self):
        self.result['decoder_settings'] = dict(self.settings)
        del self.result['decoder_settings']['targeted_prompt_version']
        guard.validate_result(self.result, self.row, self.settings)
        with self.assertRaises(ValueError):
            guard.validate_result(self.result, self.row, guard.expected_settings(
                '--targeted-prompt-version future_set_v3_suffix_icl', 1015, 1))

    def test_explicit_v3_requires_matching_version(self):
        expected = guard.expected_settings('--targeted-prompt-version future_set_v3_suffix_icl', 1015, 1)
        with self.assertRaises(ValueError):
            guard.validate_result(self.result, self.row, expected)
        self.result['decoder_settings'] = expected
        guard.validate_result(self.result, self.row, expected)

    def test_wrong_settings_cannot_complete(self):
        with self.assertRaises(ValueError):
            guard.validate_result(self.result, self.row,
                                  guard.expected_settings('--targeted-sampler-context source-only', 1015, 1))

    def test_done_marker_without_json_is_not_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_tsv = root / 'input.tsv'
            with input_tsv.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=self.row.keys(), delimiter='\t')
                writer.writeheader()
                writer.writerow(self.row)
            task = root / 'task'
            task.mkdir()
            (task / 'DONE.txt').write_text('false completion')
            args = argparse.Namespace(command='validate', input_tsv=str(input_tsv), row_idx=0,
                                      task_dir=str(task), extra_args='', seed=1015, window=1)
            self.assertEqual(guard.guard_case(args), 1)
            self.assertTrue((task / 'DONE.txt').exists())
            args.command = 'prepare'
            self.assertEqual(guard.guard_case(args), 0)
            self.assertEqual(len(list((task / 'attempts').glob('*/DONE.txt'))), 1)


if __name__ == '__main__':
    unittest.main()
