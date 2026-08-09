import tempfile
import unittest
from pathlib import Path

from bracket_metrics import (aggregate_generation_metrics, audit_caption_directory,
                             compute_bracket_sample_metrics, extract_bracket_occurrences,
                             validate_bracket_syntax)


class BracketMetricsTests(unittest.TestCase):
    def test_ordered_constructs_and_offsets(self):
        found = extract_bracket_occurrences("A [SIGH] then [UGH!]")
        self.assertEqual([item.value for item in found], ["[SIGH]", "[UGH!]"])
        self.assertEqual(found[0].start, 2)
        self.assertTrue(compute_bracket_sample_metrics("[A][B]", "[A][B]").exact_bracket_match)
        self.assertFalse(compute_bracket_sample_metrics("[A][B]", "[B][A]").exact_bracket_match)

    def test_missing_delimiters_and_punctuation_are_errors(self):
        metric = compute_bracket_sample_metrics("[UGH!]", "[UGH]")
        self.assertFalse(metric.exact_bracket_match)
        self.assertEqual(metric.mismatches, [("[UGH!]", "[UGH]")])
        self.assertEqual(compute_bracket_sample_metrics("[SIGH]", "SIGH").bracket_character_cer, 1.0)

    def test_no_reference_brackets_has_none_aggregate(self):
        result = aggregate_generation_metrics(["plain"], ["plain"])
        self.assertEqual(result.exact_match_accuracy, 1.0)
        self.assertIsNone(result.bracket_exact_accuracy)
        self.assertIsNone(result.bracket_character_cer)

    def test_malformed_and_corpus_audit(self):
        self.assertTrue(validate_bracket_syntax("[outer [inner]]"))
        self.assertTrue(validate_bracket_syntax("oops]"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.png").touch(); (root / "one.txt").write_text("[SIGH]", encoding="utf-8")
            (root / "two.jpg").touch(); (root / "two.txt").write_text("broken[", encoding="utf-8")
            stats = audit_caption_directory(root)
        self.assertEqual(stats.total_samples, 2)
        self.assertEqual(stats.construct_counts, {"[SIGH]": 1})
        self.assertEqual(stats.opening_brackets, 2)
        self.assertEqual(stats.closing_brackets, 1)
        self.assertEqual(len(stats.malformed_captions), 1)


if __name__ == "__main__":
    unittest.main()