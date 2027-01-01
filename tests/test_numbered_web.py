"""The v2 protocol of the evaluation (--numbered-web-v2) and the services behind it (bailian-v2/), without network, keys or weights:

    python -m unittest tests.test_numbered_web -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from rolemas import evaluate as EV
from rolemas import evidence as E
from rolemas import team as T
from rolemas.config import Config

from .test_team_credit import FakeAggregator, FakePlanner, FakeWorker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bailian-v2"))
import bridge  # noqa: E402
import broker  # noqa: E402
import enhanced_web  # noqa: E402
import gates  # noqa: E402
import gateway  # noqa: E402
import serve  # noqa: E402

try:
    import torch
except ImportError:
    torch = None

FILM, BORN, OTHER, GONE = ("https://a.org/film", "https://a.org/born?x=1", "https://b.org/other", "https://b.org/gone")
TEXT = {FILM: "Inception won the Academy Award for Best Visual Effects in 2010.",
        BORN: "Christopher Nolan the director of Inception was born in London England.",
        OTHER: "Oscars are awarded every spring in Los Angeles California."}


class Service:
    """What gateway.Gateway.invoke and .request return, from a few pages. Everything that was asked is in .asked."""
    host = "ws-test.cn-beijing.maas.aliyuncs.com"

    def __init__(self, hits=(FILM, BORN, OTHER), fetch=None, refuse=0):
        self.hits, self.fetch, self.refuse, self.asked = hits, fetch or {}, refuse, []

    def invoke(self, server, args):
        self.asked.append((server, *args.values()))
        if self.refuse:
            raise gateway.GatewayError(self.refuse, "Refused")
        if server == "EnhancedSearch":
            pages = [{"url": u, "title": "about " + u[-4:], "snippet": TEXT.get(u, "nothing more"), "content": ""} for u in self.hits]
            return {"content": [{"text": json.dumps({"pages": pages})}]}
        answers = self.fetch.get(args["url"], ["page"])
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if answer != "page":
            return {"_http": 200, "isError": True, "content": [{"text": answer}]}
        return {"_http": 200, "content": [{"text": json.dumps({"content": TEXT[args["url"]] + " More of this page."})}]}

    def request(self, path, body, timeout):
        self.asked.append(("judge", body["messages"][0]["content"]))
        return {"model": gateway.MODEL, "choices": [{"message": {"content": "correct: yes"}}], "usage": {"total_tokens": 5}}, None


@contextlib.contextmanager
def tools(service):
    """The web tools as in an evaluation: through the socket of a broker. It yields (tools, broker)."""
    with tempfile.TemporaryDirectory(dir="/tmp") as d, \
            mock.patch.dict(os.environ, RM_SOCKET=d + "/s", DEEPSEEK_API_KEY="local-broker"), mock.patch.object(time, "sleep"), \
            contextlib.redirect_stdout(io.StringIO()), broker.Broker(d + "/s", service, d + "/usage.json") as b:
        b.delay = dict.fromkeys(b.delay, 0.0)
        b.start()
        with mock.patch.object(enhanced_web.Enhanced, "request", staticmethod(bridge.request)):
            yield enhanced_web.Enhanced(d + "/cache"), b
        b.shutdown()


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
        return '<report>\nFinding: {}.\nEvidence: "{}" [1]\n</report>'.format(quotes[-1], quotes[-1]) if quotes else "<report>\nFinding: no\n</report>"


def work(subtask, service, **settings):
    """One Worker with this subtask; (its block, the service)."""
    block = T.Block(subtask)
    with tools(service) as (web, _):
        T.run_workers([("the question", block)], T.Role(Worker()), web, Config(**settings), "web", True)
    return block


class NumberedWebTest(unittest.TestCase):
    def test_a_worker_opens_hits_by_their_numbers(self):
        b = work("open 2", Service())
        self.assertIn("[1] about", "".join(map(chr, b.chat.ids)))
        self.assertEqual(b.status, E.VERIFIED)
        self.assertIn("born in London", b.report)
        search, page = b.web_events
        self.assertEqual((search["kind"], search["ids"], search["clipped"]), ("search", [1, 2, 3], 0))
        self.assertEqual((page["kind"], page["id"], page["outcome"], page["numeric"]), ("open", 2, "page", True))
        self.assertEqual(page["doc"], search["docs"][1])

    def test_numbers_stay_and_belong_to_one_worker(self):
        service = Service()
        with tools(service) as (web, _):
            blocks = [T.Block("open 1, search again, open 3"), T.Block("open 1")]
            first = web.search
            web.search = lambda queries, k: [hits[::-1] if q == "again" else hits for q, hits in zip(queries, first(queries, k))]
            T.run_workers([("q", b) for b in blocks], T.Role(Worker()), web, Config(), "web", True)
        self.assertEqual([e["ids"] for e in blocks[0].web_events if e["kind"] == "search"], [[1, 2, 3], [3, 2, 1]])
        self.assertEqual(blocks[1].web_events[1]["doc"], blocks[0].web_events[1]["doc"])

    def test_unknown_numbers_and_addresses(self):
        service = Service()
        b = work("open 7, open https://a.org/unseen, open https://A.org/film#part", service)
        opens = [e for e in b.web_events if e["kind"] == "open"]
        self.assertEqual([e["outcome"] for e in opens], ["unknown_id", "unknown_id", "page"])
        self.assertEqual(opens[2]["id"], 1)                     # the address of a hit works as its number does
        self.assertEqual([a[1] for a in service.asked if a[0] == "WebFetch"], [FILM])

    def test_pages_that_cannot_be_read(self):
        """Once more if it may help; then the longer text of the same hit, if there is one."""
        long = " ".join("word{}".format(i) for i in range(400))
        with mock.patch.dict(TEXT, {GONE: long}):
            service = Service(hits=(FILM, GONE, OTHER), fetch={FILM: ["Timeout", "page"], GONE: ["access denied"], OTHER: ["not found"]})
            b = work("open 1, open 2, open 3", service)
        opens = b.web_events[1:]
        self.assertEqual([e["outcome"] for e in opens], ["page", "excerpt", "excerpt"])
        self.assertEqual([len(e["attempts"]) for e in opens], [2, 1, 1])
        self.assertEqual([e["route"] for e in opens], ["web_fetch", "expanded_snippet", "same_url"])
        counts = gates.inspect_trace({
            "plan_events": [dict(done=False, tokens=9, stopped=True, tags=False, lines=1, reason="eos", review_action="",
                                 candidates=dict(inspected=9, overridden=0, top_tags=0, top_start="number"))],
            "rounds": [{"plan": [b.subtask], "meta": {}, "workers": [{"subtask": b.subtask, "pruned": False, "status": b.status,
                                                                     "steps": [[s.kind, s.completion] for s in b.steps], "web_events": b.web_events}]}],
            "planner": ["1. " + b.subtask], "answers": ["x"], "ended": "rounds", "malformed": False})
        self.assertEqual((counts["open"], counts["resolved"], counts["rescued"]), (3, 3, 1))

    def test_a_refused_key_stops_the_evaluation(self):
        with self.assertRaises(EV.ServiceError):
            work("open 1", Service(refuse=401))

    def test_one_answer_for_everybody(self):
        service = Service()
        with tools(service) as (web, b):
            web.search(["q", "q"], 3)
            web.search(["q"], 3)
            web.open([FILM, FILM, FILM + "#x"], 50)
            self.assertEqual(len(service.asked), 2)
            self.assertEqual(b.save()["search_ok"], 1)
            ids = [e for _, e in web.open_logged([FILM], 50)]
            self.assertTrue(ids[0]["cache"])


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
        with tools(Service(hits=())) as (web, _):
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

    def test_it_is_only_for_greedy_plans(self):
        team = T.Team(T.Role(FakePlanner(), structured=True), T.Role(Worker()), T.Role(FakeAggregator()))
        with tools(Service()) as (web, _), self.assertRaises(ValueError):
            T.run_team([T.Rollout("q", "Where?", "London")], team, web, Config(), "web", False)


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
            ids.append(int(self.fmt.select(logits, [ids], turn, lines, limit, [review])))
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


class ScriptsTest(unittest.TestCase):
    def test_serve_needs_both_files(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()) as err:
            key = Path(d) / "key"
            with mock.patch.dict(os.environ, BAILIAN_KEY_FILE=str(key)):
                self.assertRaises(SystemExit, serve.read, "BAILIAN_KEY_FILE", "bailian_key")
                key.write_text("sk-secret\n")
                self.assertEqual(serve.read("BAILIAN_KEY_FILE", "bailian_key"), "sk-secret")
            self.assertIn("cannot be read", err.getvalue())

    def test_serve_checks_the_account(self):
        client = mock.Mock()
        client.list_tools.side_effect = lambda server: [{"name": gateway.SERVERS[server]}]
        client.request.return_value = {"data": [{"id": gateway.MODEL}]}, None
        serve.check(client)
        client.request.return_value = {"data": []}, None
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stopped:
            serve.check(client)
        self.assertEqual(stopped.exception.code, serve.REFUSED)
        self.assertIn("no_model_deepseek-v4-pro", err.getvalue())

    def test_the_judge_is_the_only_other_request(self):
        """bridge.py lets the evaluation reach its judge and nothing else."""
        with tools(Service()) as (_, b):
            self.assertEqual(bridge.request("judge", {"model": gateway.MODEL, "messages": [{"content": "?"}]})["choices"][0]["message"]["content"],
                             "correct: yes")
            with self.assertRaises(urllib.error.HTTPError):
                bridge.request("judge", {"model": "another"})
            self.assertEqual(b.totals["total_tokens"], 5)

    def test_an_evaluation_that_began_before_the_option_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            old = {"config": {"rounds": 20}, "batch": 8}
            (Path(d) / "settings.json").write_text(json.dumps(old))
            EV.same_settings(Path(d), dict(old, numbered_web_v2=False))
            with self.assertRaises(SystemExit):
                EV.same_settings(Path(d), dict(old, numbered_web_v2=True))

    def test_no_table_from_two_protocols(self):
        from .test_evidence_data_judge import script

        with tempfile.TemporaryDirectory() as d:
            for name, protocol in (("gaia_qwen3_decompose", {}), ("gaia_swarm_decompose", {"protocol": "numbered-web-v2"})):
                (Path(d) / name).mkdir()
                (Path(d) / name / "result.json").write_text(json.dumps(protocol or {"n_questions": 1}))
            self.assertEqual(script("collect_results").protocols(d), {"v1": ["gaia_qwen3_decompose"], "numbered-web-v2": ["gaia_swarm_decompose"]})


if __name__ == "__main__":
    unittest.main()
