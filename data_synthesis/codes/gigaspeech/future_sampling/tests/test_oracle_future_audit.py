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
    # MAX_SUFFIX_CHARS is the sampler's own suffix budget, imported by the decoder;
    # the lifted function uses it as a default argument, so bind the real value.
    ns = {"List": list, "Any": object, "re": re, "MAX_SUFFIX_CHARS": 200}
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

    def test_returns_the_true_continuation(self):
        self.assertTrue(self.f(self.units, "And the fork flew").startswith("into a dozen pieces."))
        self.assertTrue(self.f(self.units, "And the fork flew into a").startswith("dozen pieces."))

    def test_spans_unit_boundaries(self):
        # About half the units of src_text_full end at a comma, so stopping at the unit
        # boundary would give the oracle a shorter horizon than the futures it is compared
        # against, and it would under-veto.
        units = ["And the fork flew into a dozen pieces,", "which nobody expected."]
        self.assertEqual(self.f(units, "And the fork flew"),
                         "into a dozen pieces, which nobody expected.")

    def test_empty_when_everything_is_already_observed(self):
        self.assertEqual(self.f(self.units, "And the fork flew into a dozen pieces. "
                                            "The giant was even angrier than the first."), "")

    def test_empty_on_missing_inputs(self):
        self.assertEqual(self.f(self.units, ""), "")
        self.assertEqual(self.f([], "And the fork"), "")

    def test_truncates_on_the_sampler_budget_at_a_word_boundary(self):
        units = ["x " + " ".join("word" for _ in range(200))]
        got = self.f(units, "x", max_chars=200)
        self.assertLessEqual(len(got), 200)
        self.assertTrue(got.endswith("word"), f"cut mid-token: {got[-12:]!r}")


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
