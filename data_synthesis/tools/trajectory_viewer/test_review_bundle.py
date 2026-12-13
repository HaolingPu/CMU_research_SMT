"""Input provenance and before/after semantics for the trajectory review table."""

import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import build_review_bundle as bundle


class ReviewInputsTest(unittest.TestCase):
    def parse_log(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'verbose.log'
            path.write_text(text, encoding='utf-8')
            return bundle.parse_future_log(path)

    def test_skipped_sampling_is_not_a_used_prefix(self):
        steps = self.parse_log(
            "Chunk 1/3\nfuture_source_prefix: 'Done.'\n  [SentenceEnd] delta='done'\n"
            "Chunk 2/3\nfuture_source_prefix: 'Done.'\n[NoNewSource] -> READ; no future sampling\n"
            "Chunk 3/3\nfuture_source_prefix: 'Next!'\n  [Final] delta='next'\n")
        for step, reason in zip(steps, ['source_sentence_end', 'no_new_source', 'final_chunk']):
            sampling = bundle.sampling_input(step, {})
            self.assertEqual(sampling['status'], 'skipped')
            self.assertEqual(sampling['reason'], reason)
            self.assertIsNone(sampling['input_source_prefix'])
            self.assertIsNotNone(sampling['prepared_source_prefix'])

    def test_zero_futures_does_not_mean_sampler_was_skipped(self):
        steps = self.parse_log("Chunk 1/2\nfuture_source_prefix: ' This'\n[Step 1-2] future_sampling total=0\n  -> READ (too few futures)\n")
        sampling = bundle.sampling_input(steps[0], {'targeted_sampler_context': 'source-only'})
        self.assertEqual(sampling['status'], 'invoked')
        self.assertEqual(sampling['input_source_prefix'], ' This')
        self.assertEqual(sampling['committed_target_context'], '')
        self.assertTrue(bundle.summarize_consensus(steps[0])['too_few_futures'])

    def test_prefix_alone_and_last_index_are_not_call_evidence(self):
        decoded = {'src_trajectory': ['This'], 'target_trajectory': ['']}
        case, _ = bundle.merge_case(0, {}, decoded, [{'step': 1, 'future_source_prefix': 'This'}], 'test')
        self.assertEqual(case['steps'][0]['sampling']['status'], 'unknown')
        self.assertIsNone(case['steps'][0]['sampling']['input_source_prefix'])

    def test_explicit_log_and_boundary_json_survive_bundle(self):
        event = {'chunk': 1, 'status': 'skipped', 'reason': 'source_sentence_end', 'input_source_prefix': None}
        boundary = {'chunk': 1, 'raw_delta': 'text,', 'delta': 'text.', 'terminal': '.', 'reason': 'replaced'}
        steps = self.parse_log('Chunk 1/1\n[FutureSampling] ' + json.dumps(event)
                               + '\n[BoundaryClose] ' + json.dumps(boundary) + '\n  [SentenceEnd] delta=\'text.\'\n')
        decoded = {'src_trajectory': ['Done.'], 'target_trajectory': ['text.'],
                   'decoder_settings': {'targeted_sampler_context': 'source-only'}, 'boundary_audit': [boundary]}
        case, detail = bundle.merge_case(0, {}, decoded, steps, 'test')
        self.assertEqual(case['steps'][0]['sampling'], event)
        self.assertEqual(detail['steps'][0]['boundary_close'], boundary)
        self.assertTrue(case['steps'][0]['consensus_summary']['sentence_completion'])
        self.assertEqual(case['decoder_settings'], decoded['decoder_settings'])

    def test_pilot_arm_isolation_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for row, arm in [(0, 'baseline'), (0, 'source_only_boundary')]:
                task = root / f'row_{row}' / arm / 'task_00'
                (task / 'per_utt').mkdir(parents=True)
                (task / 'verbose').mkdir()
                (task / 'per_utt/case.json').write_text('{}')
                (task / 'verbose/verbose_case.log').write_text('log')
            indexed = bundle.index_complete_cases(root, 'baseline')
            self.assertEqual(len(indexed), 1)
            self.assertIn('/baseline/', str(indexed['case'][0]))
            import shutil
            shutil.copytree(root / 'row_0', root / 'row_1')
            with self.assertRaisesRegex(ValueError, 'Duplicate pilot output'):
                bundle.index_complete_cases(root, 'baseline')

    def test_require_complete_cannot_substitute_later_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input.tsv').write_text('id\nmissing\nready\n')
            task = root / 'decode/task_00'
            (task / 'per_utt').mkdir(parents=True)
            (task / 'verbose').mkdir()
            (task / 'per_utt/ready.json').write_text('{}')
            (task / 'verbose/verbose_ready.log').write_text('log')
            with patch('sys.argv', ['builder', '--decode-root', str(root / 'decode'), '--input-tsv', str(root / 'input.tsv'),
                                   '--output-dir', str(root / 'output'), '--limit', '1', '--require-complete']):
                with self.assertRaisesRegex(RuntimeError, 'missing'):
                    bundle.main()

    def test_window_reset_keeps_full_translator_context_and_before_state(self):
        decoded = {
            "utt_id": "case",
            "src_text_full": ["The fork broke.", "This giant was angry."],
            "src_trajectory": ["The fork", "broke. ", "This"],
            "target_trajectory": ["A", "B", "C"],
        }
        parsed = [
            {"step": 1, "future_source_prefix": "The fork", "committed_before": ""},
            {"step": 2, "future_source_prefix": "The fork broke.", "committed_before": "A"},
            {"step": 3, "future_source_prefix": " This", "source_observed_full": "The fork broke. This", "committed_before": "AB"},
        ]
        case, _ = bundle.merge_case(0, {}, decoded, parsed, "test")
        self.assertEqual(case["src_text_full"], decoded["src_text_full"])
        step = case["steps"][2]
        self.assertEqual(step["future_source_prefix"], " This")
        self.assertEqual(step["source_cumulative"], "The fork broke. This")
        self.assertEqual(step["source_input_provenance"], "logged")
        self.assertEqual(step["committed_before"], "AB")
        self.assertEqual(step["translation_delta"], "C")
        self.assertEqual(step["translation_cumulative"], "ABC")

    def test_missing_prefix_is_not_fabricated_and_empty_is_preserved(self):
        decoded = {"src_trajectory": ["", "The fork", "flew", "."], "target_trajectory": ["", "", "", ""]}
        case, _ = bundle.merge_case(0, {}, decoded, [{"step": 1, "future_source_prefix": ""}], "test")
        self.assertEqual(case["steps"][0]["future_source_prefix"], "")
        self.assertIsNone(case["steps"][1]["future_source_prefix"])
        self.assertEqual(case["steps"][3]["source_cumulative"], "The fork flew.")
        self.assertEqual(case["steps"][3]["source_input_provenance"], "reconstructed from chunks")

    def test_log_parser_preserves_full_source_and_whitespace(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "verbose.log"
            log.write_text("Chunk 1/1\nsource_observed: 'This'\nfuture_source_prefix: ' This'\nsource_observed_full: 'The fork broke. This'\ncommitted_before: ''\n", encoding="utf-8")
            step = bundle.parse_future_log(log)[0]
            self.assertEqual(step["source_observed_full"], "The fork broke. This")
            self.assertEqual(step["future_source_prefix"], " This")

    def test_overwrite_rejects_deleting_its_own_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            with patch("sys.argv", ["builder", "--raw-dir", str(raw), "--output-dir", directory, "--overwrite"]):
                with self.assertRaisesRegex(ValueError, "containing the input data"):
                    bundle.main()
            self.assertTrue(raw.is_dir())


if __name__ == "__main__":
    unittest.main()
