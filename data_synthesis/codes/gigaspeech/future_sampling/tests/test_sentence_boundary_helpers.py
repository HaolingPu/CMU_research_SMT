from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sentence_boundary_helpers import (
    close_translation_delta, observed_sentence_is_complete,
    sentence_anchored_prefix, source_terminal_mark,
)


class SentenceBoundaryTest(unittest.TestCase):
    def test_completion_at_unambiguous_ends(self):
        for source in ['The fork broke.', 'Who is there?', 'Stop!"', 'She said "Go."']:
            with self.subTest(source=source):
                self.assertTrue(observed_sentence_is_complete(source))

    def test_defer_ambiguous_and_incomplete_ends(self):
        for source in ['', 'I spoke to Dr.', 'Mr.', 'The U.S.', 'J.', 'Maybe...',
                       'The value is 3.', 'The value is 3.14', 'Although it rained,']:
            with self.subTest(source=source):
                self.assertFalse(observed_sentence_is_complete(source))

    def test_comma_units_do_not_reset_anchor(self):
        source = 'The fork broke. This giant was furious, and words were'
        self.assertEqual(sentence_anchored_prefix(source), 'This giant was furious, and words were')

    def test_complete_sentence_is_not_empty(self):
        self.assertEqual(sentence_anchored_prefix('First sentence. Second sentence.'), 'Second sentence.')

    def test_abbreviations_do_not_reset_anchor(self):
        self.assertEqual(sentence_anchored_prefix('Before. I spoke to Dr. Smith'), 'I spoke to Dr. Smith')
        self.assertEqual(sentence_anchored_prefix('Before. The U.S. economy'), 'The U.S. economy')

    def test_only_observed_text_and_word_cap(self):
        self.assertEqual(sentence_anchored_prefix('Before. This'), 'This')
        self.assertEqual(sentence_anchored_prefix('one two three four', 2), 'three four')
        self.assertEqual(sentence_anchored_prefix('one two three four', 0), 'one two three four')

    def test_terminal_mapping_is_conservative(self):
        for source, expected in [('Done.', '\u3002'), ('Stop!', '\uFF01'),
                                 ('Why?"', '\uFF1F'), ('Dr.', ''), ('Wait...', ''),
                                 ('Done. Next', ''), ('Count 3.', '')]:
            self.assertEqual(source_terminal_mark(source), expected)

    def test_closure_changes_new_delta_only(self):
        self.assertEqual(close_translation_delta('tail,', 'prefix', '\u3002')[0], 'tail\u3002')
        self.assertEqual(close_translation_delta('tail?"', 'prefix', '\uFF01')[0], 'tail\uFF01"')
        self.assertEqual(close_translation_delta('', 'prefix', '\u3002')[0], '\u3002')
        self.assertEqual(close_translation_delta('\u3002', 'prefix\u3002', '\u3002')[0], '')
        self.assertEqual(close_translation_delta('', 'prefix,', '\u3002'),
                         ('', 'immutable_prefix_punctuation_conflict'))
        self.assertEqual(close_translation_delta('', '', '\u3002'), ('', 'empty_translation'))


if __name__ == '__main__':
    unittest.main()
