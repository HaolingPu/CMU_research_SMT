"""The oracle-future audit must observe without ever voting.

The whole point of the audit is to measure how often the sampled futures miss the
real ambiguity, WITHOUT letting the true continuation influence a commit -- a
decoder that reads the future stops being a function of what the student can see.
"""
import re
import unittest

SRC = "consensus_decoding_token_id_level_instruct.py"


def _lift(*names):
    src = open(SRC, encoding="utf-8").read()
    ns = {"List": list, "Any": object, "re": re}
    for name in names:
        m = re.search(rf"^def {name}\(.*?\n(?=\ndef |\n# ---|\n@)", src, re.S | re.M)
        assert m, f"could not lift {name}"
        exec(m.group(0), ns)  # noqa: S102 - test helper
    return ns


class OracleSuffix(unittest.TestCase):
    def setUp(self):
        self.f = _lift("append_text_continuation", "oracle_future_suffix")["oracle_future_suffix"]
        self.units = ["And the fork flew into a dozen pieces.",
                      "The giant was even angrier than the first."]

    def test_returns_the_rest_of_the_current_sentence(self):
        self.assertEqual(self.f(self.units, "And the fork flew"), "into a dozen pieces.")
        self.assertEqual(self.f(self.units, "And the fork flew into a"), "dozen pieces.")

    def test_empty_when_the_unit_is_already_fully_observed(self):
        self.assertEqual(self.f(self.units, "And the fork flew into a dozen pieces."), "")

    def test_empty_on_missing_inputs(self):
        self.assertEqual(self.f(self.units, ""), "")
        self.assertEqual(self.f([], "And the fork"), "")

    def test_truncates_to_max_chars(self):
        self.assertEqual(len(self.f(["x" + "a" * 500], "x", max_chars=200)), 200)


class WiringStaysAudit(unittest.TestCase):
    """Guards the property that makes this an audit and not a method change."""

    def setUp(self):
        self.src = open(SRC, encoding="utf-8").read()

    def test_oracle_is_sliced_off_before_the_vote(self):
        # batch_results must be cut back to the voting futures before the loop that
        # builds `distributions`, which is what choose_consensus_token sees.
        self.assertIn("batch_results = batch_results[:n_voting]", self.src)
        cut = self.src.index("batch_results = batch_results[:n_voting]")
        build = self.src.index("distributions: List[Dict[int, float]] = []")
        self.assertLess(cut, build, "the oracle must be removed before distributions are built")

    def test_oracle_never_reaches_choose_consensus_token(self):
        call = self.src[self.src.index("consensus_token_id, meta = choose_consensus_token("):][:400]
        self.assertNotIn("oracle", call)

    def test_flag_defaults_off(self):
        self.assertIn('"--oracle-future-audit", action="store_true"', self.src)

    def test_default_argument_is_inert(self):
        self.assertIn('oracle_future: str = ""', self.src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
