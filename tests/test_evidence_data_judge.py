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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

    def test_the_two_parts(self):
        with tempfile.TemporaryDirectory() as d:
            path, subset = self.make_csv(d), os.path.join(d, "subset.json")
            with open(subset, "w") as f:
                json.dump({"rows": [3, 11, 39]}, f)
            self.assertEqual([r["question"] for r in D.load_browsecomp_part(path, subset)], ["Question number {}?".format(i) for i in (3, 11, 39)])
            rest = D.load_browsecomp_part(path, subset, rest=True)
            self.assertEqual([r["row"] for r in rest], [i for i in range(40) if i not in (3, 11, 39)])
        with open(os.path.join(ROOT, "data", "browsecomp_eval300_seed2027.json")) as f:
            self.assertEqual(len({r for r in json.load(f)["rows"] if 0 <= r < 1266}), 300)

    def test_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "q.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"qid": "a", "question": "Q?", "answer": 3}) + "\n\n")
            self.assertEqual(D.load_jsonl(path), [{"qid": "a", "question": "Q?", "answer": "3", "level": ""}])


class OpenResearcherTest(unittest.TestCase):
    def test_answers_are_cleaned(self):
        for raw, clean in (("\\boxed{Hawthorn}", "Hawthorn"), ("$$\\boxed{The\\ Walt\\ Disney\\ Company}$$", "The Walt Disney Company"),
                           ("\\boxed{\\text{Lagos State}}", "Lagos State"), ("\\boxed{11.6\\%}", "11.6%"), ("Albert Einstein.", "Albert Einstein"),
                           ("Washington, D.C.", "Washington, D.C."), ('"Vincent and the Doctor"', "Vincent and the Doctor"),
                           ("\u201cHeroes\u201d", "Heroes"), (" a\n b ", "a b"), ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}")):
            self.assertEqual(D.clean_answer(raw), clean)

    def test_which_questions_are_used(self):
        note = " You should follow the format instruction in the requestion strictly and wrap the final answer in \\boxed{}."
        rows = [(5, "Who directed it?" + note, "\\boxed{Nolan}"), (3, "Who  directed it", "Nolan"), (1, "What does it cost?", "$5 million"),
                (2, "How many are in the table? Note: A Excel file '/x/t.xlsx' is associated with this task.", "3"), (4, "\u8c01\uff1f", "Nolan"),
                (6, "Why?", "Because of the rain in the spring"), (7, "Is it?", "Yes"), (8, "Solve $x + 1 = 2$.", "1"), (9, "Half of one?", "\\frac{1}{2}")]
        kept, left = D.openresearcher_questions([{"qid": q, "question": t, "answer": a} for q, t, a in rows])
        self.assertEqual(kept, [{"qid": "1", "question": "What does it cost?", "answer": "$5 million"},
                                {"qid": "3", "question": "Who  directed it", "answer": "Nolan"}])
        self.assertEqual(left, {"needs a file": 1, "not in English": 1, "asked before": 1, "long answer": 1, "yes or no": 1, "formula": 2})
        self.assertEqual(kept, D.openresearcher_questions([{"qid": q, "question": t, "answer": a} for q, t, a in rows[::-1]])[0])

    def test_the_saved_choice(self):
        with open(os.path.join(ROOT, "data", "openresearcher_split_seed2027.json")) as f:
            split = json.load(f)
        train, monitor = split["train"], split["monitor"]
        self.assertEqual((len(set(train)), len(set(monitor)), len(set(train) & set(monitor))), (2873, 64, 0))
        self.assertEqual(sum(split["left_out"].values()) + len(train) + len(monitor), split["questions"])
        self.assertEqual(sorted(D.held_out(train + monitor, 64, split["seed"])), sorted(monitor))
        self.assertEqual(Config().dev_questions, len(monitor))


def script(name):
    """A program of scripts/ as a module."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RequestLimitTest(unittest.TestCase):
    def test_the_limit_follows_from_what_is_finished(self):
        limit = script("request_limit").limit
        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "cache")
            os.mkdir(cache)

            def finished(name, n, requests):
                os.makedirs(os.path.join(d, name + "_decompose"))
                with open(os.path.join(d, name + "_decompose", "result.json"), "w") as f:
                    json.dump({"n_questions": n, "tool_stats": {"search_requests": requests, "open_requests": n, "cache_hits": 9}}, f)
            for i in range(5):
                open(os.path.join(cache, "{}.json".format(i)), "w").close()
            open(os.path.join(cache, "a.page"), "w").close()                    # the text of a hit, no request of its own
            both = ("qwen3", "swarm")
            self.assertEqual(limit(d, cache, both), (100005, 5, None))
            finished("gaia_qwen3", 127, 127 * 9)
            finished("browsecomp_qwen3", 300, 300 * 19)
            self.assertEqual(limit(d, cache, both), (100005, 5, None))           # nothing is known about the other team
            finished("browsecomp_swarm", 300, 300 * 29)
            finished("gaia_swarm", 127, 127 * 4)
            need = 966 * 20 + 966 * 30
            self.assertEqual(limit(d, cache, both), (int(5 + 1.5 * need) + 1000, 5, need))
            need = 127 * 5 + (300 + 966) * 30                                   # our team is taken to be like the one it starts from
            self.assertEqual(limit(d, cache, ("ours",)), (int(5 + 1.5 * need) + 1000, 5, need))
            finished("browsecomp_rest_swarm", 966, 966 * 9)
            finished("browsecomp_ours", 300, 300 * 39)
            need = 127 * 40 + 966 * 40                                          # its own finished evaluations are better known
            self.assertEqual(limit(d, cache, ("ours",))[2], need)
            self.assertEqual(limit(d, cache, ("swarm",)), (1005, 5, 0))
            self.assertEqual(limit(d, os.path.join(d, "none"), ("swarm",)), (1000, 0, 0))


class TableTest(unittest.TestCase):
    def test_the_two_parts_of_browsecomp_are_put_together(self):
        import contextlib
        import io
        import sys
        from unittest.mock import patch

        collect = script("collect_results")
        with tempfile.TemporaryDirectory() as d:
            def result(name, n, accuracy, rounds):
                os.makedirs(os.path.join(d, name))
                with open(os.path.join(d, name, "result.json"), "w") as f:
                    json.dump({"n_questions": n, "greedy_accuracy": accuracy, "greedy_rounds": {"mean": rounds},
                               "greedy_accuracy_after_round": {"1": accuracy / 2, "20": accuracy}}, f)

            def table():
                out = io.StringIO()
                with contextlib.redirect_stdout(out), patch.object(sys, "argv", ["collect", d]):
                    collect.main()
                return out.getvalue().splitlines()
            result("browsecomp_qwen3_decompose", 300, 0.16, 5.0)
            lines = table()
            self.assertEqual(lines[1].split("|")[2].split(), ["--", "16.00", "--", "--"])
            self.assertIn("BrowseComp   8.00  16.00 (5.0, only the 300 questions)", lines[6])
            result("browsecomp_rest_qwen3_decompose", 966, 0.10, 7.0)
            lines = table()
            both = (300 * 16 + 966 * 10) / 1266
            self.assertEqual(lines[1].split("|")[2].split(), ["{:.2f}".format(both), "16.00", "--", "--"])
            self.assertIn("{:6.2f} {:6.2f} ({:.1f})".format(both / 2, both, (300 * 5 + 966 * 7) / 1266), lines[6])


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
        with open(os.path.join(ROOT, "configs", "default.json")) as f:
            values = json.load(f)
        values.pop("_comment", None)
        self.assertEqual(values, Config().to_dict())

    def test_overrides(self):
        cfg = load_config(None, ["rounds=1", "plans_per_question=12", "prune_threshold=0.02", "worker_credit=report"])
        self.assertEqual((cfg.rounds, cfg.plans_per_question, cfg.prune_threshold, cfg.worker_credit), (1, 12, 0.02, "report"))
        for bad in ("lerning_rate=1", "worker_credit=none", "split_prob=1.5", "round_discount=0", "max_seq_tokens=1000"):
            with self.assertRaises((KeyError, AssertionError)):
                load_config(None, [bad])

    def test_the_ablation_files(self):
        folder = os.path.join(ROOT, "configs", "ablations")
        self.assertGreater(len(os.listdir(folder)), 10)
        for name in os.listdir(folder):
            self.assertNotEqual(load_config(os.path.join(folder, name)).to_dict(), Config().to_dict(), name)


class WebServices:
    """What happens when a web service is asked, is busy or refuses (no request leaves the machine)."""

    def setUp(self):
        from unittest.mock import patch

        from rolemas import tools
        self.tools, self.tmp, self.sent, self.waited = tools, tempfile.TemporaryDirectory(), [], []
        self.addCleanup(self.tmp.cleanup)
        self.replies, self.empty = {}, False
        for target, name, new in ((tools, "_post", self.post), (tools.time, "sleep", self.waited.append)):
            p = patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)
        p = patch.dict(os.environ, {"TAVILY_API_KEY": "x", "DEEPSEEK_API_KEY": "x", "ROLEMAS_TEST_KEY": "x"})
        p.start()
        self.addCleanup(p.stop)

    def post(self, url, body, key, timeout):
        """Answers a search with one page about the query, unless self.replies holds error codes for it."""
        import urllib.error
        q = body.get("query") or body.get("url") or body["urls"][0]
        self.sent.append(q)
        if self.replies.get(q):
            code = self.replies[q].pop(0)
            raise urllib.error.HTTPError(url, code, "", {"Retry-After": "7"} if code == 429 else {}, None)
        return self.answer(q, search="query" in body)

    def web(self, **kw):
        return getattr(self.tools, self.service)(self.tmp.name, **kw)

    def test_every_request_is_sent_once(self):
        web = self.web()
        got = web.search(["a", "b", "a", " "], 3)
        self.assertEqual([hits[0]["title"] for hits in got[:3]] + got[3:], ["a", "b", "a", []])
        self.assertEqual(web.open(["http://z", "nonsense", "http://z"], 5), ["page http://z", None, "page http://z"])
        self.assertEqual(self.web().search(["b"], 3), got[1:2])
        self.assertEqual(sorted(self.sent), ["a", "b", "http://z"])

    def test_a_busy_service_is_asked_again(self):
        self.replies = {"a": [429, 500], "b": [400]}
        web = self.web()
        self.assertEqual([len(hits) for hits in web.search(["a", "b"], 3)], [1, 0])     # b is not accepted, and not asked again
        self.assertEqual((self.sent.count("a"), self.sent.count("b"), sorted(self.waited)), (3, 1, [2.0, 7.0]))
        self.assertEqual(web.stats["failures"], 1)

    def test_no_credits_stop_the_program(self):
        for code in self.no_credits:
            self.replies = {"a": [code]}
            with self.assertRaises(self.tools.ServiceError):
                self.web().search(["a"], 3)
        self.replies = {str(i): [500] * 6 for i in range(30)}
        with self.assertRaises(self.tools.ServiceError):
            self.web(workers=1).search([str(i) for i in range(30)], 3)
        self.assertEqual(len(set(self.sent) - {"a"}), 20)

    def test_a_service_that_never_finds_anything_stops_the_program(self):
        self.empty = True
        with self.assertRaises(self.tools.ServiceError):
            self.web(workers=1).search([str(i) for i in range(60)], 3)
        self.assertEqual(len(self.sent), 50)

    def test_the_limit_counts_all_programs_that_share_the_cache(self):
        self.web().search(["a", "b"], 3)
        web = self.web(max_requests=3, workers=1)
        web.search(["a", "b", "c"], 3)
        self.assertEqual(len(web.search(["c"], 3)[0]), 1)               # what is there can still be read
        with self.assertRaises(self.tools.ServiceError):
            web.search(["d"], 3)


class TavilyTest(WebServices, unittest.TestCase):
    service, no_credits = "TavilyTools", (401, 432, 433)

    def answer(self, q, search):
        page = {"url": "http://" + q, "title": q, "content": q, "raw_content": "page " + q}
        return {"results": [] if self.empty else [page]}


class DeepSeekTest(WebServices, unittest.TestCase):
    service, no_credits = "DeepSeekTools", (401, 402)
    content = ""

    def answer(self, q, search):
        if not search:
            return {"title": q, "content": "page " + q}
        hit = {"url": "http://" + q + "#2", "title": q, "snippet": "short", "summary": "[Sentences](http://z) about " + q, "content": self.content}
        return {"results": [] if self.empty else [hit]}

    def test_a_hit_shows_sentences_for_the_query_and_can_be_opened(self):
        self.content = "![logo](x.png) [Start](http://home) of a page"
        web = self.web()
        self.assertEqual(web.search(["nolan"], 3)[0], [{"docid": "http://nolan#2", "title": "nolan", "text": "Sentences about nolan"}])
        for url in ("http://nolan#2", "http://nolan"):
            self.assertEqual(web.open([url], 3), ["Start of a"])
        self.assertEqual(len(self.sent), 1)                             # the text of the page came with the hit

    def test_copies_of_a_page_and_texts_without_spaces_do_not_push_out_the_other_hits(self):
        texts = ["one", "one", "\u4e2d" * 5000, "two", "three"]
        self.answer = lambda q, search: {"results": [{"url": "http://{}".format(i), "content": t} for i, t in enumerate(texts)]}
        self.assertEqual([(h["docid"], len(h["text"])) for h in self.web().search(["q"], 3)[0]], [("http://0", 3), ("http://2", 200), ("http://3", 3)])
        words = "word " * 120
        self.assertEqual(self.tools.shorten(words), words)
        self.assertEqual(len(self.tools.shorten("1234567890 " * 120)), 214)

    def test_a_page_that_the_service_cannot_fetch_is_looked_up(self):
        nolan, other = "http://en.wikipedia.org/wiki/Christopher%20Nolan#1", "https://en.wikipedia.org/wiki/Nolan"
        self.answer = lambda q, search: {"results": [{"url": u, "content": "text of " + u} for u in (other, nolan)]}
        url = "https://en.m.wikipedia.org/wiki/Christopher_Nolan"
        self.replies = {url: [404], "http://x/y": [403]}
        for _ in range(2):
            self.assertEqual(self.web().open([url, "http://x/y"], 9), ["text of " + nolan, None])
        self.assertEqual(sorted(self.sent), sorted([url, "site:en.wikipedia.org Christopher Nolan", "http://x/y", "site:x y"]))
        self.assertEqual(self.waited, [])

    def test_answers_in_another_format_stop_the_program(self):
        self.answer = lambda q, search: {"data": []}
        with self.assertRaises(self.tools.ServiceError):
            self.web(workers=1).search([str(i) for i in range(30)], 3)


class JudgeServiceTest(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        from rolemas import tools
        self.tools = tools
        for p in (patch.object(tools.time, "sleep", lambda s: None), patch.dict(os.environ, {"ROLEMAS_TEST_KEY": "x"})):
            p.start()
            self.addCleanup(p.stop)

    def test_the_judge(self):
        import io
        import urllib.error
        from unittest.mock import patch

        asked = []

        def answer(*codes):
            codes = list(codes)

            def urlopen(req, timeout):
                asked.append(json.loads(req.data)["messages"][0]["content"])
                if codes:
                    raise urllib.error.HTTPError(req.full_url, codes.pop(0), "", {}, None)
                return contextlib.closing(io.BytesIO(json.dumps({"choices": [{"message": {"content": "correct: yes"}}]}).encode()))
            return patch.object(J.urllib.request, "urlopen", urlopen)
        import contextlib
        item = [{"question": "q", "response": "r", "answer": "a"}]
        for codes, want, n in (((), [True], 1), ((503, 429), [True], 3), ((400,) * 5, [None], 5)):
            asked.clear()
            with answer(*codes):
                self.assertEqual((J.LLMJudge(key_env="ROLEMAS_TEST_KEY", workers=1).grade(item), len(asked)), (want, n))
        for codes in ((402,), (500,) * 6):
            with answer(*codes), self.assertRaises(self.tools.ServiceError):
                J.LLMJudge(key_env="ROLEMAS_TEST_KEY").check()

    def test_a_reply_without_a_verdict_is_asked_for_again(self):
        from unittest.mock import patch

        items = [{"question": q, "response": q, "answer": q} for q in ("London", "Paris", "Rome")]
        replies = {"London": ["London", "correct: yes"], "Paris": ["correct: no"], "Rome": ["Rome"] * 5}
        judge = J.LLMJudge(key_env="ROLEMAS_TEST_KEY")
        with patch.object(J.LLMJudge, "_one", lambda j, prompt, again: replies[next(q for q in replies if q in prompt)].pop(0)):
            self.assertEqual(judge.grade(items), [True, False, None])
        self.assertEqual((judge.stats["unparsed"], sum(map(len, replies.values()))), (1, 0))
        self.assertEqual(judge.grade([]), [])


class JudgeUnderLimitsTest(unittest.TestCase):
    """A service that refuses requests, and gradings that are stopped. No request leaves the machine, and nobody waits: the clock is ours."""

    def setUp(self):
        import tempfile
        import threading
        from unittest.mock import patch

        from rolemas import tools
        self.ServiceError, self.now, self.lock = tools.ServiceError, 1000.0, threading.Lock()
        self.asked, self.open, self.most, self.real_sleep = [], 0, 0, J.time.sleep
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = os.path.join(tmp.name, "replies.jsonl")
        self.items = [{"question": "q{}?".format(i), "response": "r", "answer": "a"} for i in range(40)]
        for p in (patch.object(J.time, "sleep", self.sleep), patch.object(J.time, "time", lambda: self.now), patch.object(J.urllib.request, "urlopen", self.urlopen),
                  patch.dict(os.environ, {"ROLEMAS_TEST_KEY": "x"})):
            p.start()
            self.addCleanup(p.stop)
        self.refuse = lambda n: None                # the n-th request -> HTTP status, or (status, seconds to wait)
        self.reply = lambda prompt: "correct: yes"

    def sleep(self, seconds):
        with self.lock:
            self.now += seconds

    def urlopen(self, req, timeout):
        import contextlib
        import io
        import urllib.error

        with self.lock:
            prompt = json.loads(req.data)["messages"][0]["content"]
            self.asked.append(prompt)
            n, self.open = len(self.asked), self.open + 1
            self.most = max(self.most, self.open)
        self.real_sleep(0.001)
        with self.lock:
            self.open -= 1
        code = self.refuse(n)
        if code:
            code, after = code if isinstance(code, tuple) else (code, None)
            raise urllib.error.HTTPError(req.full_url, code, "", {"Retry-After": str(after)} if after else {}, None)
        return contextlib.closing(io.BytesIO(json.dumps({"choices": [{"message": {"content": self.reply(prompt)}}]}).encode()))

    def judge(self, **kw):
        return J.LLMJudge(key_env="ROLEMAS_TEST_KEY", saved=self.file, **kw)

    def test_too_many_requests_only_make_it_wait(self):
        self.refuse = lambda n: 429 if n <= 30 or n % 3 == 0 else None
        judge = self.judge()
        self.assertEqual(judge.grade(self.items), [True] * 40)
        self.assertLessEqual(self.most, 4)
        self.assertGreater(self.now, 1060)                                      # longer and longer, up to a minute
        self.assertEqual(judge.stats["requests"], len(self.asked))
        self.assertEqual(judge.stats["told_to_wait"], len(self.asked) - 40)

    def test_the_hours_before_the_grading_do_not_count(self):
        judge = self.judge()
        self.now += 50000
        self.refuse = lambda n: 429 if n == 1 else None
        self.assertEqual(judge.grade(self.items[:1]), [True])

    def test_it_waits_as_long_as_the_service_says(self):
        self.refuse = lambda n: (429, 17) if n == 1 else 503 if n == 2 else None
        self.judge(workers=1).grade(self.items[:1])
        self.assertEqual((len(self.asked), self.now), (3, 1000 + 17 + 34))

    def test_it_gives_up_when_no_reply_comes_for_an_hour(self):
        self.refuse = lambda n: 429
        with self.assertRaisesRegex(self.ServiceError, "told us to wait"):
            self.judge().grade(self.items)
        self.assertTrue(4600 < self.now < 5000, self.now)

    def test_a_grading_that_was_stopped_goes_on_and_pays_nothing_twice(self):
        self.reply = lambda prompt: "correct: " + ("yes" if "q7?" in prompt else "no")
        self.refuse = lambda n: 402 if n > 12 else None
        with self.assertRaisesRegex(self.ServiceError, "no balance left"):
            self.judge().grade(self.items)
        self.assertLessEqual(len(self.asked), 12 + 4)                           # the others were not even sent
        with open(self.file, "ab") as f:
            f.write('{"key": "x", "reply": "cut off in a \u5b57'.encode()[:-1])
        self.refuse, paid, self.asked = lambda n: None, self.asked[:12], []
        judge = self.judge()
        self.assertEqual((len(judge.replies), judge.grade(self.items)), (12, [i == 7 for i in range(40)]))
        self.assertEqual((len(self.asked), judge.stats["from_disk"], set(self.asked) & set(paid)), (28, 12, set()))
        self.asked, judge = [], self.judge()                                    # everything is there, also what came after the line that was cut off
        self.assertEqual((judge.grade(self.items), self.asked), ([i == 7 for i in range(40)], []))

    def test_a_reply_without_a_verdict_is_saved_as_what_it_is(self):
        replies = ["London", "still London", "correct: yes"]
        self.reply = lambda prompt: replies[len(self.asked) - 1]
        self.assertEqual(self.judge().grade(self.items[:1]), [True])
        self.assertEqual([J.REMINDER in p for p in self.asked], [False, True, True])
        self.assertEqual((self.judge().grade(self.items[:1]), len(self.asked)), ([True], 3))

    def test_the_first_request_is_never_answered_from_the_file(self):
        self.judge().check()
        self.judge().check()
        self.assertEqual((len(self.asked), os.path.exists(self.file)), (2, False))


class AccuracyByRoundTest(unittest.TestCase):
    def test_the_answer_the_team_had_after_each_round(self):
        from rolemas import evaluate
        from rolemas.team import Rollout

        def after(*answers):
            return Rollout("x", "born when?", "1970", answers=["<answer>{}</answer>".format(a) for a in answers])
        rollouts = [after("1967", "1970", "1970"), after("1970"), after("1970", "1970", "1967", "1967", "1967")]
        asked = []

        class Judge:
            def grade(self, items):
                asked.append([i["response"] for i in items])
                return [i["response"] == "1970" for i in items]
        for judge in (None, Judge()):
            _, llm, _ = evaluate.grade(rollouts, [r.answer_text for r in rollouts], J.rule_match, judge)
            final = llm or [1.0, 1.0, 0.0]
            got = evaluate.after_rounds(rollouts, final, J.rule_match, judge, 20)
            self.assertEqual(got, {1: [0.0, 1.0, 1.0], 2: [1.0, 1.0, 1.0], 4: [1.0, 1.0, 0.0], 8: final, 20: final})
        # the final answers, then only the answers that are new: the judge never sees the same one twice
        self.assertEqual([a for a in asked if a], [["1970", "1970", "1967"], ["1967", "1970"]])
        self.assertEqual(list(evaluate.after_rounds(rollouts, final, J.rule_match, None, 2)), [1, 2])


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
