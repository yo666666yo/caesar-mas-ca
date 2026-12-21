"""Evidence check, datasets, answer rules, config (no model): python -m unittest tests.test_evidence_data_judge -v"""
from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest

from rolemas import data as D
from rolemas import evidence as E
from rolemas import judge as J
from rolemas.config import Config, load_config
from rolemas.policy_batches import budget_batches

SHOWN = ["Christopher Nolan was born on 30 July 1970 in Westminster, London.",
         "Denis Villeneuve (born October 3, 1967) is a Canadian filmmaker."]


class EvidenceTest(unittest.TestCase):
    def test_verified(self):
        report = ('Finding: Nolan was born in 1970.\n'
                  'Evidence: "Christopher Nolan was born on 30 July 1970" [doc1]\nCandidate answer: unknown')
        self.assertEqual(E.check_report(report, SHOWN), E.VERIFIED)

    def test_case_whitespace_and_curly_quotes_are_ignored(self):
        report = 'Evidence: \u201cchristopher  nolan was born on\n30 july 1970\u201d [doc1]'
        self.assertEqual(E.extract_quotes(report), [])           # a quote may not span lines
        report = 'Evidence: \u201cchristopher  NOLAN was born on 30 july 1970\u201d [doc1]'
        self.assertEqual(E.check_report(report, SHOWN), E.VERIFIED)

    def test_fabricated(self):
        report = ('Finding: Nolan was born in 1971.\nEvidence: "Christopher Nolan was born on 30 July 1971" [doc1]\n'
                  'Evidence: "Denis Villeneuve (born October 3, 1967)" [doc2]')
        self.assertEqual(E.check_report(report, SHOWN), E.FABRICATED)   # one invented quote spoils the report

    def test_quote_from_a_page_the_worker_never_saw(self):
        report = 'Evidence: "Denis Villeneuve (born October 3, 1967) is a Canadian filmmaker" [doc2]'
        self.assertEqual(E.check_report(report, SHOWN[:1]), E.FABRICATED)

    def test_unsupported_and_empty(self):
        self.assertEqual(E.check_report("Finding: born in 1970.\nCandidate answer: 3", SHOWN), E.UNSUPPORTED)
        self.assertEqual(E.check_report('Evidence: "1970" [doc1]', SHOWN), E.UNSUPPORTED)   # too short to count
        self.assertEqual(E.check_report("   ", SHOWN), E.EMPTY)
        # quotes outside an Evidence line do not count as evidence
        self.assertEqual(E.check_report('Finding: he said "Christopher Nolan was born on 30 July 1970".', SHOWN),
                         E.UNSUPPORTED)

    def test_ellipsis(self):
        ok = 'Evidence: "Christopher Nolan was born ... in Westminster, London" [doc1]'
        bad = 'Evidence: "in Westminster, London ... Christopher Nolan was born" [doc1]'
        self.assertEqual(E.check_report(ok, SHOWN), E.VERIFIED)
        self.assertEqual(E.check_report(bad, SHOWN), E.FABRICATED)      # parts must occur in order


class BrowseCompTest(unittest.TestCase):
    def make_csv(self, d, n=40):
        path = os.path.join(d, "bc.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["problem", "answer", "problem_topic", "canary"])
            for i in range(n):
                canary = "canary-{}".format(i % 3)
                w.writerow([D.encrypt("Question number {}?".format(i), canary), D.encrypt("answer {}".format(i), canary),
                            "topic", canary])
        return path

    def test_decrypt_roundtrip(self):
        text = "Who wrote it \u2014 and when?"
        self.assertEqual(D.decrypt(D.encrypt(text, "pw"), "pw"), text)

    def test_subset_is_fixed_saved_and_excludes_training_questions(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.make_csv(d)
            rows = D.load_browsecomp(path)
            self.assertEqual(rows[7]["question"], "Question number 7?")
            train = ["question number 3?", "Question  number 11 ?", "something else"]
            rec = D.choose_subset(rows, 10, seed=2027, exclude_questions=train)
            self.assertEqual(rec, D.choose_subset(rows, 10, seed=2027, exclude_questions=train))
            self.assertEqual(len(rec["rows"]), 10)
            self.assertEqual(rec["excluded_as_training_overlap"], 2)
            self.assertFalse({3, 11} & set(rec["rows"]))
            self.assertNotEqual(rec["rows"], D.choose_subset(rows, 10, seed=1)["rows"])
            sub = os.path.join(d, "sub", "subset.json")
            a = D.browsecomp_subset(path, sub, n=10, seed=2027, exclude_questions=train)
            with open(sub) as f:
                saved = json.load(f)
            self.assertEqual(saved["seed"], 2027)
            self.assertEqual([r["row"] for r in a], saved["rows"])
            b = D.browsecomp_subset(path, sub, n=10, seed=999)        # the saved file wins over new arguments
            self.assertEqual([r["qid"] for r in a], [r["qid"] for r in b])
            with self.assertRaises(ValueError):                       # a saved subset that overlaps training is refused
                D.browsecomp_subset(path, sub, exclude_questions=[a[0]["question"]])
            with self.assertRaises(ValueError):
                D.choose_subset(rows, 50, seed=1)

    def test_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "q.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"qid": "a", "question": "Q?", "answer": 3}) + "\n\n")
            self.assertEqual(D.load_jsonl(path), [{"qid": "a", "question": "Q?", "answer": "3", "level": ""}])


class JudgeTest(unittest.TestCase):
    def test_rule_match(self):
        self.assertTrue(J.rule_match("The Eiffel Tower", "eiffel tower"))
        self.assertTrue(J.rule_match("It is the Eiffel Tower in Paris", "Eiffel Tower"))
        self.assertFalse(J.rule_match("Eiffel", "Eiffel Tower"))
        self.assertFalse(J.rule_match(None, "x"))
        self.assertFalse(J.rule_match("13", "3"))

    def test_gaia_match(self):
        self.assertTrue(J.gaia_match("3", "3"))
        self.assertTrue(J.gaia_match("$1,000", "1000"))
        self.assertFalse(J.gaia_match("three", "3"))
        self.assertTrue(J.gaia_match("apple, Banana", "apple,banana"))
        self.assertFalse(J.gaia_match("apple", "apple,banana"))
        self.assertTrue(J.gaia_match("St. Petersburg", "st petersburg"))

    def test_parse_grader_reply(self):
        self.assertIs(J.parse_correct("extracted_final_answer: 3\nreasoning: same\ncorrect: yes\nconfidence: 100"), True)
        self.assertIs(J.parse_correct("correct: **no**"), False)
        self.assertIsNone(J.parse_correct(""))

    def test_keys_come_from_the_environment_only(self):
        old = os.environ.pop("ROLEPO_TEST_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                J.LLMJudge(key_env="ROLEPO_TEST_KEY")
        finally:
            if old is not None:
                os.environ["ROLEPO_TEST_KEY"] = old


class ConfigTest(unittest.TestCase):
    def test_default_file_matches_the_dataclass(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(here, "configs", "default.json")) as f:
            values = json.load(f)
        values.pop("_comment", None)
        self.assertEqual(values, Config().to_dict())

    def test_overrides(self):
        cfg = load_config(None, ["rounds=1", "branches=1", "plans_per_question=12", "prune_threshold=0.02", "worker_credit=report"])
        self.assertEqual((cfg.plans_per_question, cfg.branches, cfg.prune_threshold, cfg.worker_credit),
                         (12, 1, 0.02, "report"))
        with self.assertRaises(AssertionError):
            load_config(None, ["rounds=1"])                      # a single round has no continuations
        with self.assertRaises(KeyError):
            load_config(None, ["no_such_key=1"])
        with self.assertRaises(AssertionError):
            load_config(None, ["worker_credit=magic"])


class BatchTest(unittest.TestCase):
    def test_budget(self):
        lengths = [100, 900, 300, 300, 50]
        batches = budget_batches(lengths, token_budget=1000)
        self.assertEqual(sorted(i for b in batches for i in b), [0, 1, 2, 3, 4])
        for b in batches:
            self.assertLessEqual(max(lengths[i] for i in b) * len(b), 1000)
        self.assertEqual(batches[0], [1])                       # longest first, alone
        rows = [10, 10, 10, 10, 10]
        for b in budget_batches(lengths, 10 ** 6, rows=rows, row_budget=20):
            self.assertLessEqual(sum(rows[i] for i in b), 20)
        self.assertEqual(budget_batches([], 100), [])


if __name__ == "__main__":
    unittest.main()
