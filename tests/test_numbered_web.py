"""The v2 protocol with the search of DeepSeek, without network, keys or weights, and what the Planner can write in it. How it is trained is
tested in test_team_credit.py (the credit) and in test_policy_torch.py (the probabilities).

    python -m unittest tests.test_numbered_web -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from rolemas import evaluate as EV
from rolemas import evidence as E
from rolemas import team as T
from rolemas import tools as TL
from rolemas.config import Config
from rolemas.plan_format import Form
from rolemas.runtime import build_tools

from .test_evidence_data_judge import script
from .test_team_credit import FakeAggregator, FakePlanner, FakeWorker

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
FILM, BORN, OTHER = "https://a.org/film#1", "https://a.org/born?x=1", "https://b.org/other"
TEXT = {FILM: "Inception won the Academy Award for Best Visual Effects in 2010.",
        BORN: "Christopher Nolan the director of Inception was born in London England.",
        OTHER: "Oscars are awarded every spring in Los Angeles California."}


def gates():
    """The checks of the run of 2026-12-25, which every trajectory of that run passed."""
    spec = importlib.util.spec_from_file_location("gates", ROOT / "bailian-v2" / "gates.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Service:
    """DeepSeek's Search and Fetch. hits: what a search finds; without: pages whose text does not come with the hit; refuse: url -> HTTP
    status of fetching it. Everything that was asked is in .asked."""

    def __init__(self, hits=(FILM, BORN, OTHER), without=(), refuse=None):
        self.hits, self.without, self.refuse, self.asked = hits, without, refuse or {}, []

    def __call__(self, url, body, key, timeout):
        kind, what = url.rsplit("/", 1)[1], body.get("query") or body["url"]
        self.asked.append((kind, what))
        if kind == "fetch":
            if what in self.refuse:
                raise urllib.error.HTTPError(url, self.refuse[what], "", {}, None)
            return {"content": TEXT[what] + " More of this page."}
        return {"results": [{"url": u, "title": "about " + u[8:], "summary": "what it is about: " + TEXT.get(u, u),
                             "content": "" if u in self.without and not what.startswith("site:") else TEXT.get(u, u) + " More of this page."}
                            for u in self.hits]}


@contextlib.contextmanager
def tools(service):
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, DEEPSEEK_API_KEY="x"), mock.patch.object(TL, "_post", service), \
            mock.patch.object(TL.time, "sleep"):
        yield build_tools("deepseek", cache=d, numbered=True)[0]


class Worker(FakeWorker):
    """It searches, then does what its subtask lists, like 'open 2, open 9', then it quotes what the last page said."""

    def answer(self, p):
        said = p.split("Your subtask:", 1)[1]
        todo = re.findall(r"(open|search) ([^\s,]+)", said.split("\n")[1])
        done = said.count("<open>") + said.count("<search>") - 1
        if done < 0:
            return "<search>the film</search>"
        if done < len(todo):
            return "<{0}>{1}</{0}>".format(*todo[done])
        quotes = re.findall(r"([A-Z][^.\n]{30,}?)\. More of this page", said)
        return '<report>\nFinding: {0}.\nEvidence: "{0}" [1]\n</report>'.format(quotes[-1]) if quotes else "<report>\nFinding: no\n</report>"


def work(subtask, service):
    """What one Worker does with this subtask."""
    block = T.Block(subtask)
    with tools(service) as web:
        T.run_workers([("the question", block)], T.Role(Worker()), web, Config(), "web", True)
    return block


class NumberedWebTest(unittest.TestCase):
    def test_a_worker_opens_hits_by_their_numbers(self):
        service = Service()
        b = work("open 2", service)
        self.assertIn("[1] about a.org/film", "".join(map(chr, b.chat.ids)))
        self.assertEqual(b.status, E.VERIFIED)
        self.assertIn("born in London", b.report)
        search, page = b.web_events
        self.assertEqual((search["kind"], search["ids"], search["clipped"]), ("search", [1, 2, 3], 0))
        self.assertEqual((page["kind"], page["id"], page["outcome"], page["numeric"]), ("open", 2, "search_page", True))
        self.assertEqual(page["doc"], search["docs"][1])
        self.assertEqual(service.asked, [("search", "the film")])       # the text of the page came with the hit

    def test_numbers_stay_and_belong_to_one_worker(self):
        with tools(Service()) as web:
            blocks = [T.Block("open 1, search again, open 3"), T.Block("search again, open 1")]
            first = web.search
            web.search = lambda queries, k: [hits[::-1] if q == "again" else hits[:2] for q, hits in zip(queries, first(queries, k))]
            T.run_workers([("q", b) for b in blocks], T.Role(Worker()), web, Config(), "web", True)
        self.assertEqual([e["ids"] for e in blocks[0].web_events if e["kind"] == "search"], [[1, 2], [3, 2, 1]])
        self.assertEqual([e["doc"] for e in blocks[0].web_events if e["kind"] == "open"][1], blocks[0].web_events[2]["docs"][0])

    def test_unknown_numbers_and_addresses(self):
        b = work("open 7, open https://a.org/unseen, open https://A.org/born?x=1#top", Service())
        opens = [e for e in b.web_events if e["kind"] == "open"]
        self.assertEqual([e["outcome"] for e in opens], ["unknown_id", "unknown_id", "search_page"])
        self.assertEqual(opens[2]["id"], 2)                     # the address of a hit works as its number does

    def test_a_page_that_did_not_come_with_the_hit(self):
        """It is fetched; what cannot be fetched is looked up with the Search service; then it is given up."""
        service = Service(without=(FILM, BORN, OTHER), refuse={BORN: 403, OTHER: 404})
        b = work("open 1, open 2, open 1", service)
        self.assertEqual([(e["outcome"], e["cache"], len(e["attempts"])) for e in b.web_events[1:]],
                         [("page", False, 1), ("page", False, 1), ("page", True, 0)])
        self.assertEqual(service.asked, [("search", "the film"), ("fetch", FILM), ("fetch", BORN), ("search", "site:a.org born")])
        service.hits = ()
        with tools(service) as web:
            self.assertEqual([(text, event["outcome"]) for text, event in web.open_logged([OTHER], 9)], [(None, "unavailable")])

    def test_the_record_passes_the_checks_of_the_first_run(self):
        b = work("open 1, open 9, open 3, open 3", Service(without=(OTHER,)))
        counts = gates().inspect_trace({
            "plan_events": [dict(done=False, tokens=9, stopped=True, tags=False, lines=1, reason="eos", review_action="",
                                 candidates=dict(inspected=9, overridden=0, top_tags=0, top_start="number"))],
            "rounds": [{"plan": [b.subtask], "meta": {}, "workers": [{"subtask": b.subtask, "pruned": False, "status": b.status, "web_events": b.web_events,
                                                                     "steps": [[s.kind, s.completion] for s in b.steps]}]}],
            "planner": ["1. " + b.subtask], "answers": ["x"], "ended": "rounds", "malformed": False})
        self.assertEqual([counts[k] for k in ("open", "resolved", "has_text", "open_unknown_id", "unique_reads")], [4, 3, 3, 1, 1])

    def test_addresses(self):
        tidy = TL.NumberedDeepSeekTools.canonical_url
        self.assertEqual(tidy("HTTP://En.Wikipedia.org/wiki/Christopher Nolan#2"), "http://en.wikipedia.org/wiki/Christopher%20Nolan#2")
        self.assertEqual(tidy("https://a.org#history"), "https://a.org/")
        for bad in ("ftp://a.org/x", "2", "https://user:pw@a.org/", "https:///x", "https://[a.org/"):
            self.assertRaises(ValueError, tidy, bad)
        service = Service(hits=("http://A.org/Two words#1", "http://A.org/Two words#2", "mailto:x"))
        with tools(service) as web:
            hits, = web.search(["q"], 3)
            self.assertEqual([h["docid"] for h in hits], ["http://a.org/Two%20words#1", "http://a.org/Two%20words#2"])
            read = web.open_logged([h["docid"] for h in hits] * 2, 50)
        self.assertEqual([text.split(" More")[0] for text, _ in read], ["http://A.org/Two words#1", "http://A.org/Two words#2"] * 2)
        self.assertEqual([event["merged"] for _, event in read], [False, False, True, True])
        self.assertEqual(len(service.asked), 1)

    def test_it_reads_the_cache_of_v1(self):
        service = Service(without=(OTHER,))
        with tools(service) as web:
            v1 = TL.DeepSeekTools(str(web.cache))
            hits, = v1.search(["q"], 3)
            pages = v1.open([h["docid"] for h in hits], 20)
            asked = list(service.asked)
            self.assertEqual([h["docid"] for h in web.search(["q"], 3)[0]], [h["docid"] for h in hits])
            self.assertEqual([text for text, _ in web.open_logged([h["docid"] for h in hits], 20)], pages)
        self.assertEqual(service.asked, asked)


class PlannerTest(unittest.TestCase):
    def play(self, *replies, rounds=6):
        """A team whose Workers find nothing; returns the trajectory and what the Planner saw before each reply."""
        planner = FakePlanner(*[[text] for text in replies])
        seen = []

        def answer(p):
            seen.append(p)
            return replies[len(seen) - 1]
        planner.answer = answer
        team = T.Team(T.Role(planner, structured=True), T.Role(Worker()), T.Role(FakeAggregator()))
        with tools(Service(hits=())) as web:
            (r,), = T.run_team([T.Rollout("q", "Where?", "London")], team, web, Config(rounds=rounds), "web", True)
        return r, seen

    def test_a_stalled_team_is_asked_whether_to_go_on(self):
        r, seen = self.play("1. Look at a", "1. Look at b", "MORE\n1. Look at c", "DONE")
        self.assertIn("Start the first plan with '1. '", seen[0])
        self.assertNotIn("No new verified finding", seen[0])
        self.assertIn("No new verified finding", seen[1])
        self.assertIn("reviewing stalled research", seen[2])            # after two rounds without a finding
        self.assertIn("- Look at a\n- Look at b", seen[2])
        self.assertEqual([p["review_action"] for p in r.plan_events], ["", "", "MORE", "DONE"])
        self.assertEqual([rd.lines for rd in r.rounds], [["Look at a"], ["Look at b"], ["Look at c"]])
        self.assertEqual((r.ended, r.malformed), ("done", False))

    def test_a_repeated_plan_is_reviewed_at_once(self):
        r, seen = self.play("1. Look at a", "1. Look at a", "DONE")
        self.assertIn("reviewing stalled research", seen[2])
        self.assertTrue(r.rounds[1].meta["repeated_tasks"])

    def test_a_planner_that_thinks_first_has_no_format(self):
        planner = FakePlanner()
        planner.enable_thinking = True
        team = T.Team(T.Role(planner, structured=True), T.Role(Worker()), T.Role(FakeAggregator()))
        with tools(Service()) as web, self.assertRaises(ValueError):
            T.run_team([T.Rollout("q", "Where?", "London")], team, web, Config(), "web", True)


class Tokenizer:
    """As many words as plan_format.py asks for, in the notation of the Qwen vocabulary: G with a dot for a space, C with a dot for a newline."""
    all_special_ids = [0]

    def __init__(self):
        words = ["<end>", "DONE", "MORE", ".", "1", "2", "3", "4", "Ċ", ".Ċ", "<think>", "</think>", "!!"]
        self.vocab = {w: i for i, w in enumerate(words + ["Ġw{}".format(i) for i in range(5100)])}
        self.text = {i: w.replace("Ġ", " ").replace("Ċ", "\n") for w, i in self.vocab.items()}

    def get_vocab(self):
        return self.vocab

    def encode(self, s, add_special_tokens=False):
        return [i for i, t in self.text.items() if t == s]

    def decode(self, ids):
        return "".join(self.text[i] for i in ids)


@unittest.skipUnless(torch, "needs torch")
class PlanFormatTest(unittest.TestCase):
    def setUp(self):
        from rolemas.plan_format import PlanFormat

        self.tok = Tokenizer()
        model = mock.Mock(tok=self.tok, eos_ids=[0], read_ids=[12], device="cpu")
        self.size = len(self.tok.vocab) + 7                     # the vocabulary of a model is a little larger
        self.fmt = PlanFormat(model, self.size)

    def write(self, wish, turn, lines=4, limit=60, review=False, seed=0):
        """Greedy, by a model that likes the tokens in `wish` most and is otherwise random."""
        ids, g = [], torch.Generator().manual_seed(seed)
        while len(ids) < limit and (not ids or ids[-1] != 0):
            logits = torch.rand(1, self.size, generator=g)
            logits[0, [self.tok.vocab[w] for w in wish]] += torch.arange(len(wish), 0, -1.0)
            ids.append(int(self.fmt.restrict(logits, [(ids, Form(turn > 0, lines, limit, review))]).argmax(-1)))
        return self.tok.decode([i for i in ids if i])

    def test_first_plan(self):
        text = self.write(["DONE", "<think>", "Ċ"], turn=0)     # it would rather stop, think, or write empty lines
        lines = text.split("\n")
        self.assertEqual([x[:2] for x in lines if x], ["{}.".format(i + 1) for i in range(len([x for x in lines if x]))])
        self.assertLessEqual(len([x for x in lines if x]), 4)
        self.assertNotIn("<think>", text)

    def test_done_or_a_plan_later(self):
        self.assertEqual(self.write(["DONE"], turn=1), "DONE")
        self.assertTrue(self.write(["1"], turn=1).startswith("1."))

    def test_review(self):
        self.assertEqual(self.write(["DONE", "MORE"], turn=2, review=True), "DONE")
        self.assertTrue(self.write(["MORE", "DONE"], turn=2, review=True).startswith("MORE\n1."))

    def allowed(self, text, later=True, lines=4, tokens=60, review=False):
        """The tokens that can follow after these, '|' between two tokens: all that are left, or how many if there are many."""
        ids = [self.tok.vocab[w] for w in text.split("|") if w]
        logits = self.fmt.restrict(torch.zeros(2, self.size), [None, (ids, Form(later, lines, tokens, review))])
        self.assertEqual(float(logits[0].abs().max()), 0.0)     # a row without a form stays as it is
        left = [i for i in range(self.size) if logits[1, i] == 0]
        return {self.tok.text[i] for i in left} if len(left) < 9 else len(left)

    def test_every_place_of_a_reply(self):
        line = "1|.|Ġw1|Ġw2|Ġw3"
        words = 5100 + 5                                        # the words and 1, 2, 3, 4 and MORE begin with a letter or a digit
        self.assertEqual(self.allowed("", later=False), {"1"})
        self.assertEqual(self.allowed(""), {"1", "DONE"})
        self.assertEqual(self.allowed("DONE"), {"<end>"})
        self.assertEqual(self.allowed("1"), {"."})
        self.assertEqual(self.allowed("1|."), words)            # the text of a line begins with a word ...
        for begun in ("1|.|Ġw1", "1|.|Ġw1|Ġw2"):                # ... and goes on for two more tokens, which can also be "."
            self.assertEqual(self.allowed(begun), words + 1)
        self.assertEqual(self.allowed(line), words + 1 + 3)     # then it can end: two kinds of newline, and the end of the reply
        self.assertEqual(self.allowed(line + "|Ċ"), {"2", "<end>"})
        self.assertEqual(self.allowed(line + "|.Ċ"), {"2", "<end>"})
        self.assertEqual(self.allowed(line + "|Ċ", lines=1), {"<end>"})
        self.assertEqual(self.allowed(line + "|Ċ", tokens=6 + 9), {"<end>"})            # no room for another line
        self.assertEqual(self.allowed(line + "|Ċ", tokens=6 + 10), {"2", "<end>"})
        self.assertEqual(self.allowed("", review=True), {"DONE", "MORE"})
        self.assertEqual(self.allowed("DONE", review=True), {"<end>"})
        self.assertEqual(self.allowed("MORE", review=True), {"\n"})
        self.assertEqual(self.allowed("MORE|Ċ", review=True), {"1"})
        self.assertEqual(self.allowed("MORE|Ċ|" + line + "|Ċ", review=True, tokens=8 + 9), {"<end>"})       # these two tokens count, too

    def test_no_phrase_twice_in_a_line(self):
        phrase = "Ġw1|Ġw2|Ġw3|Ġw4|Ġw5"
        free = self.allowed("1|.|" + phrase)
        again = self.allowed("1|.|" + phrase + "|" + phrase[:-4])
        self.assertEqual(again, free - 1)                       # everything but w5
        self.assertEqual(self.allowed("1|.|" + phrase + "|Ċ|2|.|" + phrase[:-4]), free)              # in another line it may come again


class ResultsTest(unittest.TestCase):
    def test_an_evaluation_that_began_before_the_option_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            old = {"config": {"rounds": 20}, "batch": 8}
            (Path(d) / "settings.json").write_text(json.dumps(old))
            EV.same_settings(Path(d), dict(old, numbered_web_v2=False))
            with self.assertRaises(SystemExit):
                EV.same_settings(Path(d), dict(old, numbered_web_v2=True))

    def test_results_of_different_protocols_or_searches_are_told_apart(self):
        table = script("collect_results")
        with tempfile.TemporaryDirectory() as d:
            for name, r in (("gaia_qwen3_decompose", {}), ("gaia_swarm_decompose", {"search": "deepseek"}),
                            ("browsecomp_qwen3_decompose", {"protocol": "numbered-web-v2"}),
                            ("browsecomp_rest_qwen3_decompose", {"protocol": "numbered-web-v2", "search": "deepseek", "leak_filter": "abc"})):
                (Path(d) / name).mkdir()
                (Path(d) / name / "result.json").write_text(json.dumps(dict(r, n_questions=1)))
            self.assertEqual(table.made_with(d), {("v1", "deepseek", "none"): ["gaia_qwen3_decompose", "gaia_swarm_decompose"],
                                                  ("v2", "bailian", "none"): ["browsecomp_qwen3_decompose"],
                                                  ("v2", "deepseek", "abc"): ["browsecomp_rest_qwen3_decompose"]})
            with mock.patch("sys.argv", ["x", d, "--check", "v2", "deepseek"]), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertRaises(SystemExit, table.main)
            self.assertIn("protocol v2, search bailian, leak filter none: browsecomp_qwen3_decompose", err.getvalue())


if __name__ == "__main__":
    unittest.main()
