"""The team and the credit glue, end to end on CPU with stand-in models (no torch, no network):

    python -m unittest tests.test_team_credit -v

The stand-ins follow fixed rules, so every number below can be checked by hand. Question: in which city was the director of
the 2010 film with the Oscar for Best Visual Effects born? (London). Two first-round plans, two continuations each:

    plan A finds the film        A-a names the film and finds the city     A-b forgets the film's name and finds nothing
    plan B finds nothing         B-a finds nothing again                   B-b finds the film

The Aggregator's probability of "London": 0.01 without a report, 0.10 with the film, 0.75 with the city, 0.80 with both.

Most tests use the v1 protocol, in which a reply can be anything. ReviewTest is about what v2 adds for the credit.
"""
from __future__ import annotations

import math
import re
import unittest
from typing import NamedTuple, Tuple

from rolemas import credit as CR
from rolemas import evaluate as EV
from rolemas import evidence as E
from rolemas import planner_ca as PC
from rolemas import prompts as PR
from rolemas import team as T
from rolemas import train as TR
from rolemas.config import Config
from rolemas.plan_format import Form
from rolemas.sequences import Conversation, Reply, Sample, Template
from rolemas.tools import StaticTools

DOCS = {"film": "Inception won the Academy Award for Best Visual Effects in 2010.",
        "city": "Christopher Nolan the director of Inception was born in London England.",
        "none": "Oscars are awarded every spring in Los Angeles California."}
QUESTION = "In which city was the director of the 2010 film with the Oscar for Best Visual Effects born?"
FIRST = ["1. Which film won Best Visual Effects in 2010", "1. Search the question itself"]
SECOND = ["1. The film is Inception, find where its director was born (uses report 1.1)",
          "1. Find where the director of this film was born", "1. Search the question itself once more", "1. Find out which film it was"]
FINDS = {"Which film won Best Visual Effects in 2010": "film", "Find out which film it was": "film",
         "The film is Inception, find where its director was born": "city"}
END = 0


def toks(text, stop=True):
    """One token per character, then the end token."""
    return tuple(ord(ch) for ch in text) + ((END,) if stop else ())


def text_of(ids):
    return "".join(chr(t) for t in ids if t != END)


class Raw(str):
    """A reply with its own tokens, or one that was cut before its end."""
    tokens: Tuple[int, ...]

    def __new__(cls, text, tokens):
        self = super().__new__(cls, text)
        self.tokens = tokens
        return self


class Fake:
    """A model that can only do what its role needs."""
    tag = "?"

    def __init__(self):
        self.prompts = []           # what it had seen each time it wrote a reply
        self.template = Template(self.render, self.encode)

    def render(self, messages, add_generation_prompt=True):
        body = "".join("<|{}|>{}\n".format(m["role"], m["content"]) for m in messages)
        return self.tag + body + ("<|assistant|>" if add_generation_prompt else "")

    def chat(self, messages):
        return self.render(messages)

    def encode(self, text):
        return [ord(ch) for ch in text]

    def clip(self, text, n):
        return text[:n]

    def converse(self, chats, act, max_new, greedy=False):
        self.asked = (max_new, greedy)
        active = list(range(len(chats)))
        while active:
            for i in active:
                ids = chats[i].ids
                self.prompts.append(text_of(ids))
                text = self.answer(self.prompts[-1])
                tokens = text.tokens if isinstance(text, Raw) else toks(text)
                chats[i].replies.append(Reply(text, len(ids), len(ids) + len(tokens), tokens[-1] == END))
                ids += tokens
            messages = act([(i, chats[i]) for i in active])
            for i, m in zip(active, messages):
                if m is not None:
                    chats[i].ids += self.template.closing(chats[i].ids[-1]) + self.template.message(m)
            active = [i for i, m in zip(active, messages) if m is not None]


class FakePlanner(Fake):
    tag = "P:"

    def __init__(self, first=FIRST, second=SECOND, *later):
        super().__init__()
        self.replies = [list(texts) for texts in (first, second, *later)]        # per round, used in turn

    def answer(self, p):
        over = re.findall(r"Round (\d+) of (?:at most \d+ is over|\d+ added no new)", p)        # the second one is a review
        texts = self.replies[int(over[-1]) if over else 0]
        texts.append(texts.pop(0))
        return texts[-1]


class FakeWorker(Fake):
    tag = "W:"

    @staticmethod
    def subtask(p):
        return re.search(r"Your subtask:\n(.*)", p).group(1).strip()

    def answer(self, p):
        doc = FINDS.get(self.subtask(p))
        if "(guess)" in self.subtask(p):
            return '<report>\nFinding: made up.\nEvidence: "this sentence was never shown to me" [film]\n</report>'
        if "Search results:" not in p:
            return "<search>{}</search>".format(self.subtask(p))
        if doc is None:
            return "<report>\nFinding: nothing found\n</report>"
        if "Page [" not in p:
            return "<open>{}</open>".format(doc)
        return '<report>\nFinding: see the quote.\nEvidence: "{}" [{}]\n</report>'.format(DOCS[doc].rstrip("."), doc)

    def value(self, c):
        if PR.READ_ALONE in c:
            return 0.3 if self.subtask(c) in FINDS else 0.05
        return 0.5 if "Page [" in c or "Finding: see the quote." in c else 0.2

    def read(self, samples):
        seen = [[text_of(s.ids[:r.cut] + r.suffix) for r in s.reads] for s in samples]
        self.contexts = [c for row in seen for c in row]
        return [[self.value(c) for c in row] for row in seen]


class FakeAggregator(Fake):
    tag = "A:"

    def answer(self, p):
        return "<answer>{}</answer>".format("London" if "born in London" in p else "Paris")

    def logprob(self, prompts, completions, alike):
        assert len(prompts) == len(completions) == len(alike)
        self.alike = alike
        out = []
        for p, c in zip(prompts, completions):
            assert c == "<answer>London</answer>"           # it only scores the reference answer
            film, city = "won the Academy Award" in p, "born in London" in p
            out.append(math.log({(0, 0): 0.01, (1, 0): 0.10, (0, 1): 0.75, (1, 1): 0.80}[film, city]))
        return out


class Written(NamedTuple):
    """One reply with what the model had seen before it."""
    role: str
    prompt: str
    completion: str
    tokens: Tuple[int, ...]
    advantage: float


class Value(NamedTuple):
    """One reading: what the model sees, and what it is trained to say."""
    context: str
    target: float


def unpack(samples):
    """The replies and the readings of the samples, one by one."""
    written = [Written(s.role, text_of(s.ids[:a]), text_of(s.ids[a:e]), tuple(s.ids[a:e]), adv)
               for s in samples for a, e, adv in s.replies]
    return written, [Value(text_of(s.ids[:r.cut] + r.suffix), r.target) for s in samples for r in s.reads]


def make_cfg(**kw):
    cfg = Config()
    cfg.update(dict(dict(search_topk=1, worker_tool_calls=2, warmup_updates=0, beta_warmup=0, max_lines=2, rounds=2,
                         round_discount=1.0, plans_per_question=2, max_seq_tokens=100_000, max_shown_tokens=5000,
                         max_plan_tokens=100_000), **kw))                 # here a token is a letter
    return cfg


class Coins:
    """Stands in for random.Random: the coins of the splits, in the order in which they are thrown."""

    def __init__(self, *split):
        self.split = list(split)

    def random(self):
        return 0.0 if self.split.pop(0) else 1.0


class World:
    """One question played through, with everything the tests look at."""

    def __init__(self, planner=None, n=2, on_plan=None, greedy=False, coins=(True,) * 9, v2=False, **kw):
        self.cfg = make_cfg(**kw)
        self.planner, self.worker, self.aggregator = planner or FakePlanner(), FakeWorker(), FakeAggregator()
        self.team = T.Team(T.Role(self.planner, structured=v2), T.Role(self.worker), T.Role(self.aggregator))
        starts = [T.Rollout("q1", QUESTION, "London") for _ in range(n)]
        self.group = T.run_team(starts, self.team, StaticTools(DOCS, v2), self.cfg, "corpus", greedy,
                                None if greedy else Coins(*coins), on_plan)

    def credit(self, beta=0.0, update=5):
        state = CR.CreditState(self.cfg)
        state.beta.add([[0.0, 1.0]], [[0.0, beta]] if beta else [[0.0, -1.0]])          # history with this slope (0 or 1)
        self.samples, info = CR.assign_credit([self.group], self.worker, self.aggregator, self.cfg, state, update)
        return (*unpack(self.samples), info, state)


class TeamTest(unittest.TestCase):
    def test_a_split_trajectory_shares_its_past(self):
        w = World()
        (a, b), (c, d) = w.group
        self.assertIs(a.rounds[0], b.rounds[0])
        self.assertIsNot(a.rounds[0], c.rounds[0])
        self.assertEqual([r.split for r in (a, b, c, d)], [1] * 4)
        self.assertEqual(a.rounds[0].lines, ["Which film won Best Visual Effects in 2010"])
        self.assertEqual([[len(r.rounds[1].blocks) for r in f] for f in w.group], [[1, 1], [1, 1]])
        self.assertEqual([s.kind for s in a.rounds[1].blocks[0].steps], ["search", "open", "report"])
        self.assertEqual([[r.rounds[t].blocks[0].status for r in f] for f in w.group for t in (0, 1)],
                         [[E.VERIFIED] * 2, [E.VERIFIED, E.UNSUPPORTED], [E.UNSUPPORTED] * 2, [E.UNSUPPORTED, E.VERIFIED]])
        self.assertEqual([[T.extract_answer(x) for x in r.answers] for f in w.group for r in f],
                         [["Paris", "London"], ["Paris", "Paris"], ["Paris", "Paris"], ["Paris", "Paris"]])
        self.assertEqual({r.ended for f in w.group for r in f}, {"rounds"})
        # 2 first-round Workers (3 + 2 steps) and 4 second-round Workers (3 + 2 + 2 + 3): nothing is run twice
        self.assertEqual(len(w.worker.prompts), 15)
        # the Aggregator is asked again only when a round has brought a new verified report
        self.assertEqual((len(w.planner.prompts), len(w.aggregator.prompts)), (2 + 4, 2 + 2))
        self.assertEqual(w.aggregator.asked[1], True)                    # the Aggregator is greedy in training, too
        self.assertEqual(w.planner.asked, (w.cfg.max_new_plan, False))
        self.assertEqual(w.team.worker.tokens, sum(len(toks(s.completion)) for ln in CR.executed_lines([w.group]) for s in ln.block.steps))
        self.assertEqual(w.team.planner.tokens, sum(len(toks(x)) for x in FIRST + SECOND))

    def test_many_rounds(self):
        rounds = [["1. Search the question itself"], ["1. Which film won Best Visual Effects in 2010"],
                  ["1. The film is Inception, find where its director was born (uses report 2.1)", "DONE"], ["DONE"]]
        w = World(FakePlanner(*rounds), n=1, rounds=20, coins=(False, True))        # split before the third plan
        a, b = w.group[0]
        self.assertEqual([(len(r.rounds), r.decisions, r.ended, r.split) for r in (a, b)], [(3, 4, "done", 2), (2, 3, "done", 2)])
        self.assertTrue(a.rounds[0] is b.rounds[0] and a.rounds[1] is b.rounds[1])
        self.assertEqual([T.extract_answer(x) for x in a.answers], ["Paris", "Paris", "London"])
        self.assertEqual(a.rounds[2].uses, [((1, 0),)])
        # the Planner's whole work is one conversation: its own plans, and after each round what came of them
        seen = w.planner.prompts[-1]
        self.assertTrue(text_of(a.chat.ids).startswith(seen))
        self.assertEqual([str(x) for x in a.chat.replies], [rounds[0][0], rounds[1][0], "1. The film is Inception, find where its director "
                                                            "was born (uses report 2.1)", "DONE"])
        for text in ("Round 3 of at most 20 is over", "Report 3.1 (subtask: The film is Inception, find where its director was born):"):
            self.assertEqual(seen.count(text), 1)
        ps, _, info, _ = w.credit()
        self.assertEqual([round(x, 6) for x in a.scores], [0.01, 0.10, 0.80])
        self.assertEqual((info["rounds"]["max"], info["split"], info["ended"]), (3, 1, {"done": 2, "rounds": 0, "length": 0}))
        # one sequence per trajectory; what both halves share is trained once
        planner = [s for s in w.samples if s.role == "planner"]
        self.assertEqual([len(s.replies) for s in planner], [4, 1])
        self.assertEqual([s.completion for s in ps if s.role == "planner"], [str(x) for x in a.chat.replies] + ["DONE"])

    def test_the_last_decision_is_always_split(self):
        self.assertEqual([r.split for r in World(n=1, coins=()).group[0]], [1, 1])                  # no coin is thrown
        self.assertEqual(len(World(n=1, split_prob=0.0).group[0]), 1)
        w = World(FakePlanner(FIRST, SECOND, SECOND, SECOND), n=1, rounds=4, coins=(False, False))
        self.assertEqual([(r.split, len(r.rounds), r.ended) for r in w.group[0]], [(3, 4, "rounds")] * 2)

    def test_the_planners_conversation_stays_below_its_limit(self):
        w = World(FakePlanner(*[["1. Search the question itself"]] * 20), n=1, rounds=20, coins=(False,) * 18, max_plan_tokens=5000)
        r = w.group[0][0]
        self.assertEqual(r.ended, "length")
        self.assertTrue(1 < len(r.rounds) < 20)
        self.assertLessEqual(len(r.chat.ids), 5000)
        self.assertEqual(r.decisions, len(r.chat.replies))
        self.assertEqual(r.chat.replies[-1].end, len(r.chat.ids))        # what could not be told is not left behind
        ps, _, _, _ = w.credit()
        self.assertEqual(sum(s.role == "planner" for s in ps), len(r.rounds))

    def test_what_the_planner_sees_after_a_round(self):
        w = World()
        first, second = w.planner.prompts[0], w.planner.prompts[2]
        self.assertIn("in rounds, at most 2.", first)                    # it knows from the start that it may go on
        self.assertTrue(second.startswith(first))                        # the conversation goes on
        self.assertIn("<|assistant|>" + FIRST[0], second)
        self.assertIn("Report 1.1 (subtask: Which film won Best Visual Effects in 2010):\nFinding: see the quote.\n\n", second)
        self.assertIn("The team's current answer: Paris", second)
        self.assertNotIn("Evidence:", second.split("is over.")[1])       # the conclusion, not the quotes ...
        self.assertNotIn("Search results", second)                       # ... and not how the Workers searched
        other = w.planner.prompts[4]
        self.assertIn("Report 1.1 (subtask: Search the question itself): discarded, because it quotes no evidence", other)
        self.assertNotIn("nothing found", other)                         # the text of a discarded report is not shown

    def test_the_conclusion_of_a_report(self):
        report = 'Finding: Inception won\nin 2010.\nEvidence: "a b c" [d]\nEvidence: "e" [f]\n- Candidate answer: unknown'
        self.assertEqual(PR.conclusion(report), "Finding: Inception won in 2010.\nCandidate answer: unknown")
        self.assertEqual(PR.conclusion("Finding: a b c d", 2), "Finding: a b ...")
        self.assertEqual(PR.conclusion("It was London. Quote: ..."), "It was London. Quote: ...")

    def test_the_tag_is_seen_by_nobody_else(self):
        w = World()
        a = w.group[0][0]
        self.assertEqual((a.rounds[1].lines, a.rounds[1].uses), ([SECOND[0][3:-len(" (uses report 1.1)")]], [((0, 0),)]))
        w.credit()
        for text in w.worker.prompts + w.aggregator.prompts + w.worker.contexts:
            self.assertNotIn("uses report", text)
        self.assertIn("Report of round 2, line 1 (subtask: The film is Inception", w.aggregator.prompts[2])
        self.assertIn("Report of round 1, line 1 (subtask: Which film", w.aggregator.prompts[2])

    def test_a_worker_sees_its_own_line_only_and_the_reading_sees_the_plan(self):
        w = World(FakePlanner(first=[FIRST[0] + "\n2. Search the question itself"]), n=1)
        r = w.group[0][0]
        for b in r.blocks:
            self.assertEqual(sum(line in text_of(b.chat.ids) for line in r.rounds[0].lines + r.rounds[1].lines), 1)

        def contexts(sample):
            return [v.context for v in unpack([sample])[1]]
        b, question = r.rounds[0].blocks[1], T.plan_question(r, 0, 1, w.worker)
        ctx = contexts(Sample("worker", b.chat.ids, reads=T.step_reads(b, question, w.worker)))
        self.assertIn("1. Which film won Best Visual Effects in 2010\n2. Search the question itself\nYou are working on line 2.", ctx[0])
        self.assertEqual(contexts(Sample("worker", b.chat.ids, reads=[T.alone_read(b, w.worker)])),
                         contexts(T.start_sample(r, 0, 1, w.worker, w.cfg, "corpus")))              # the reading that prunes
        self.assertEqual((ctx[0].count("Search results:"), ctx[1].count("Search results:")), (0, 1))
        # what a reading sees is the conversation as the chat template would write it
        start = PR.worker_start_messages(QUESTION, b.subtask, 2, "corpus")
        ask = {"role": "user", "content": PR.read_message(0, r.rounds[0].lines, 1)}
        self.assertEqual(ctx[0], w.worker.chat(start + [ask]))
        b2 = r.rounds[1].blocks[0]
        second = contexts(Sample("worker", b2.chat.ids, reads=T.step_reads(b2, T.plan_question(r, 1, 0, w.worker), w.worker)))[0]
        self.assertIn("The team is in round 2. Its answer so far is: Paris\nThe plan for this round is:\n1. The film is Inception", second)
        self.assertNotIn("see the quote", second)                        # the reading sees the plan and the answer, not reports
        b = r.rounds[0].blocks[0]
        hand, = contexts(T.handoff_sample(b, T.plan_question(r, 0, 0, w.worker), w.worker))
        start = PR.worker_start_messages(QUESTION, b.subtask, 2, "corpus")
        ask = {"role": "user", "content": PR.read_message(0, r.rounds[0].lines, 0)}
        self.assertEqual(hand, w.worker.chat(start + [{"role": "assistant", "content": b.steps[-1].completion}, ask]))
        self.assertIn("Finding: see the quote.", hand)
        self.assertNotIn("Search results:", hand)
        # after the hand-off the reading also knows that a report was discarded
        b = r.rounds[0].blocks[1]
        gone, = contexts(T.handoff_sample(b, T.plan_question(r, 0, 1, w.worker, handed_in=True), w.worker))
        self.assertIn("without your report.\nThe team does not get to see your report: discarded, because it quotes no evidence.", gone)
        self.assertNotIn("does not get to see", "".join(ctx) + hand)

    def test_done_and_malformed_replies(self):
        w = World(FakePlanner(second=["DONE", "I think the answer is Paris.", "DONE", SECOND[3]]))
        (a, b), (c, d) = w.group
        self.assertEqual([r.ended for r in (a, b, c, d)], ["done", "done", "done", "rounds"])
        self.assertEqual([r.malformed for r in (a, b, c, d)], [False, True, False, False])
        self.assertEqual([r.decisions for r in (a, b, c, d)], [2] * 4)
        self.assertEqual(len(w.aggregator.prompts), 2 + 1)               # after DONE the answer stays
        _, _, info, _ = w.credit()
        self.assertEqual((len(a.scores), round(a.scores[-1], 6)), (1, 0.10))
        self.assertEqual((info["ended"], info["malformed"]), ({"done": 3, "rounds": 1, "length": 0}, 1))

    def test_uses_must_name_a_report_that_was_shown(self):
        self.assertEqual(T.split_uses("Find X (uses reports 1.1 and 2.3)", 3), ("Find X", [(0, 0), (1, 2)]))
        self.assertEqual(T.split_uses("Find X ( Uses report 2 )", 3), ("Find X", [(2, 1)]))         # no round: the round before
        self.assertEqual(T.split_uses("Find what report 2 uses", 1), ("Find what report 2 uses", []))
        w = World(FakePlanner(second=["1. Go on (uses report 1.1, 1.2)\n2. (uses report 1.1)", "1. Go on (uses report 1.1)"]), max_lines=3)
        (a, b), (c, d) = w.group
        self.assertEqual((a.rounds[1].lines, a.rounds[1].uses, a.rounds[1].meta["invalid_uses"]), (["Go on"], [((0, 0),)], 1))
        self.assertEqual((d.rounds[1].uses, d.rounds[1].meta["invalid_uses"]), ([()], 1))       # plan B's report was discarded

    def test_forced_report_and_malformed_first_plan(self):
        class Stubborn(FakeWorker):
            def answer(self, p):
                return "<search>Oscars</search>" if "Hand in your <report> now" not in p else "nothing found"
        w = World(FakePlanner(first=["DONE"], second=["DONE"]), n=1)
        self.assertEqual(w.group[0][0].rounds[0].lines, [PR.CONTROL_SUBTASK])        # DONE is not possible in the first round
        self.assertTrue(w.group[0][0].rounds[0].meta["fallback"])
        b = T.Block("Search")
        T.run_workers([(QUESTION, b)], T.Role(Stubborn()), StaticTools(DOCS), w.cfg, "corpus")
        self.assertEqual([s.kind for s in b.steps], ["search", "search", "report"])
        self.assertEqual((b.status, b.forced), (E.UNSUPPORTED, "calls"))

        # with many calls left, a Worker still hands in before its conversation gets too long to be trained on
        cfg = make_cfg(worker_tool_calls=50, max_new_report=40, max_shown_tokens=300, max_seq_tokens=5000)
        b = T.Block("Search")
        T.run_workers([(QUESTION, b)], T.Role(Stubborn()), StaticTools(DOCS), cfg, "corpus")
        self.assertEqual(b.forced, "length")
        self.assertGreater(b.tool_calls, 3)
        self.assertLessEqual(len(b.chat.ids), 5000)
        self.assertGreater(len(b.chat.ids), 5000 - 3 * (40 + 300 + 32))
        self.assertEqual(text_of(b.chat.ids).count("Hand in your <report> now"), 1)
        # text without spaces cannot flood the conversation
        long = StaticTools({"d": "Oscars " + "x" * 9000})
        b = T.Block("Search")
        T.run_workers([(QUESTION, b)], T.Role(Stubborn()), long, cfg, "corpus")
        self.assertNotIn("x" * 301, text_of(b.chat.ids))

    def test_parsers(self):
        self.assertEqual(T.parse_plan("<think>hm 1. no</think>\n1) A\n 2.  B  c\nnote\n3. C", 2), ["A", "B c"])
        self.assertEqual(T.extract_answer("<think>x</think><answer> 42 </answer>"), "42")
        self.assertIsNone(T.extract_answer("no tag"))
        self.assertEqual(PR.render_plan(["A", "B"]), "1. A\n2. B")
        self.assertEqual(PR.answer_completion(" 3 "), "<answer>3</answer>")

    def test_single_round(self):
        w = World(rounds=1)
        self.assertEqual([[len(r.rounds) for r in f] for f in w.group], [[1], [1]])
        self.assertNotIn("rounds", w.planner.prompts[0])
        ps, _, info, _ = w.credit()
        planner = [s for s in ps if s.role == "planner"]
        self.assertEqual([s.completion for s in planner], FIRST)
        self.assertAlmostEqual(planner[0].advantage * info["planner_scale"], 0.09)


class CreditTest(unittest.TestCase):
    def planner_credits(self, ps, info, halves=2):
        """What the Planner wrote -> its credit, with the scale and the sampling weights taken out again."""
        rows = [s for s in ps if s.role == "planner"]
        weights = [1.0 if s.completion in FIRST else 1.0 / halves for s in rows]
        norm = sum(weights) / len(weights)
        return {s.completion: s.advantage * info["planner_scale"] * norm / w for s, w in zip(rows, weights)}

    def close(self, got, want):
        self.assertEqual(sorted(got), sorted(want))
        for k in want:
            self.assertAlmostEqual(got[k], want[k], msg=k)

    def test_the_example(self):
        w = World()
        ps, _, info, _ = w.credit()
        self.assertEqual([[[round(x, 6) for x in r.scores] for r in f] for f in w.group], [[[0.10, 0.80], [0.10, 0.10]],
                                                                                          [[0.01, 0.01], [0.01, 0.10]]])
        self.close(self.planner_credits(ps, info), {FIRST[0]: 0.395, FIRST[1]: -0.395, SECOND[0]: 0.70, SECOND[1]: -0.70,
                                                    SECOND[2]: -0.09, SECOND[3]: 0.09})
        (a, b), (c, d) = w.group
        # the film is worth what the second round makes of it: ((0.80 - 0.01) + (0.10 - 0.01)) / 2
        self.assertAlmostEqual(a.rounds[0].blocks[0].contribution, 0.44)
        self.assertAlmostEqual(a.rounds[1].blocks[0].contribution, 0.70)
        self.assertAlmostEqual(b.rounds[1].blocks[0].contribution, 0.0)                    # nothing found, and nobody came after it
        # nothing found in the first round either, but it said so, and one of the second rounds then found the film
        self.assertAlmostEqual(c.rounds[0].blocks[0].contribution, ((0.01 - 0.01) + (0.10 - 0.01)) / 2)
        self.assertAlmostEqual(d.rounds[1].blocks[0].contribution, 0.09)
        self.assertEqual(info["uses"], 0.25)
        self.assertAlmostEqual(info["score_mean"], (0.80 + 0.10 + 0.01 + 0.10) / 4)
        self.assertEqual(w.aggregator.alike[:3], [0, 0, 0])              # the report sets of one trajectory are scored together

    def test_every_further_round_costs_its_share(self):
        ps, _, info, _ = World(round_discount=0.9).credit()
        self.close(self.planner_credits(ps, info), {FIRST[0]: 0.9 * 0.395, FIRST[1]: -0.9 * 0.395, SECOND[0]: 0.9 * 0.70, SECOND[1]: -0.9 * 0.70,
                                                    SECOND[2]: -0.9 * 0.09, SECOND[3]: 0.9 * 0.09})
        self.assertAlmostEqual(info["return_mean"], 0.9 * info["score_mean"])

    def test_what_the_workers_do_when_they_find_nothing_is_logged(self):
        _, _, info, _ = World().credit()
        self.assertEqual((info["nothing_found"], info["wrong_candidate"], info["rounds_with_wrong"]), (3 / 6, 0.0, 0))

        class Guesser(FakeWorker):
            def answer(self, p):
                reply = super().answer(p)
                return reply.replace("</report>", "Candidate answer: Paris\n</report>") if "see the quote" in reply else reply
        w = World(FakePlanner(first=FIRST[:1], second=["DONE", SECOND[0]]), n=1)
        w.worker = Guesser()
        w.team.worker.model = w.worker
        w.group = T.run_team([T.Rollout("q1", QUESTION, "London")], w.team, StaticTools(DOCS), w.cfg, "corpus", False, Coins(True))
        _, _, info, _ = w.credit()                                       # one half stops after the wrong answer, the other one goes on
        self.assertEqual((info["wrong_candidate"], info["stopped_on_wrong"], info["rounds_with_wrong"]), (1.0, 0.5, 2))

    def test_a_cap_on_the_trained_workers(self):
        full, w = World(), World(train_workers=2)
        a, (ps, vs, info, _) = full.credit(beta=1.0), w.credit(beta=1.0)
        self.assertEqual((info["workers_run"], info["workers_trained"]), (6, 2))
        self.assertEqual(sum(len(s.replies) > 0 for s in w.samples if s.role == "worker"), 2)
        self.assertEqual(sum(PR.READ_ALONE in v.context for v in vs), 6)                            # the luck of all of them is known ...
        self.close(self.planner_credits(ps, info), self.planner_credits(a[0], a[2]))                # ... so the Planner's credit is the same
        self.assertLessEqual(info["aggregator_passes"], a[2]["aggregator_passes"])

    def test_the_usual_leave_one_out_misses_what_a_report_leads_to(self):
        w = World(worker_baseline="final")
        w.credit()
        (a, _), (c, d) = w.group
        self.assertAlmostEqual(a.rounds[0].blocks[0].contribution, ((0.80 - 0.75) + (0.10 - 0.01)) / 2)      # the film, 0.44 above
        self.assertAlmostEqual(a.rounds[1].blocks[0].contribution, 0.70)
        self.assertEqual(c.rounds[0].blocks[0].contribution, 0.0)        # whoever says that nothing was found gets nothing
        self.assertEqual(c.rounds[0].blocks[0].readings[-1], 0.0)
        self.assertAlmostEqual(d.rounds[1].blocks[0].contribution, 0.09)

    def test_first_round_judged_by_its_own_score(self):
        ps, _, info, _ = World(first_round_score="stop").credit()
        got = self.planner_credits(ps, info)
        self.assertAlmostEqual(got[FIRST[0]], 0.09)
        self.assertAlmostEqual(got[SECOND[0]], 0.70)

    def test_without_splits(self):
        w = World(FakePlanner(second=SECOND[:1] + SECOND[2:3]), split_prob=0.0)
        ps, _, info, _ = w.credit()
        self.close(self.planner_credits(ps, info, halves=1), {FIRST[0]: 0.79, FIRST[1]: -0.79, SECOND[0]: 0.70, SECOND[2]: 0.0})

    def test_the_luck_of_the_workers_is_removed(self):
        w = World()
        ps, vs, info, state = w.credit(beta=1.0)
        self.assertEqual(info["beta"], 1.0)
        (a, b), (c, d) = w.group
        film, city, lost, none, again, late = [r.rounds[t].blocks[0] for r, t in ((a, 0), (a, 1), (b, 1), (c, 0), (c, 1), (d, 1))]
        # S_k: what the Aggregator makes of each report alone. The city alone is worth 0.75, whatever the first round found, and a
        # discarded report is worth what the Aggregator does without any report
        self.close({i: x.alone for i, x in enumerate((film, city, lost, none, again, late))},
                   {0: 0.10, 1: 0.75, 2: 0.01, 3: 0.01, 4: 0.01, 5: 0.10})
        self.assertEqual([x.expected for x in (film, city, lost, none, again, late)], [0.3, 0.3, 0.05, 0.05, 0.05, 0.3])
        self.assertEqual({x.readings[0] for x in (film, city, lost, none, again, late)}, {0.2})   # E_k is another reading than V[0]
        # luck D_k = S_k - E_k
        ya, yb = 0.45 - (-0.20 + (0.45 - 0.04) / 2), 0.055 - (-0.04 + (-0.04 - 0.20) / 2)
        self.close(self.planner_credits(ps, info), {
            FIRST[0]: ya - yb, FIRST[1]: yb - ya, SECOND[0]: (0.80 - 0.45) - (0.10 + 0.04), SECOND[1]: (0.10 + 0.04) - (0.80 - 0.45),
            SECOND[2]: (0.01 + 0.04) - (0.10 + 0.20), SECOND[3]: (0.10 + 0.20) - (0.01 + 0.04)})
        self.assertEqual(state.beta.seen, 2)                             # this batch is history for the next update
        sd, dd = state.beta.hist[-1]
        luck = [-0.20 + 0.205, -0.04 - 0.12]
        m = sum(luck) / 2
        self.assertAlmostEqual(dd, sum((x - m) ** 2 for x in luck))
        self.assertAlmostEqual(sd, (0.45 - 0.2525) * (luck[0] - m) + (0.055 - 0.2525) * (luck[1] - m))
        # one drift check for the first round and one for the later ones: 2 first-round subtasks, 4 second-round subtasks, each with (E_k, S_k)
        self.assertEqual([[(u, round(z, 6)) for u, z in c.hist[-1]] for c in state.calib],
                         [[(0.3, 0.10), (0.05, 0.01)], [(0.3, 0.75), (0.05, 0.01), (0.05, 0.01), (0.3, 0.10)]])
        other = CR.CreditState(w.cfg)
        other.load_state(state.state())
        self.assertEqual(other.state(), state.state())
        # the Workers' credit leaves out the luck of those who came after them: here of city and lost, and of again and late
        self.close({i: x.contribution for i, x in enumerate((film, city, lost, none, again, late))},
                   {0: (0.80 - 0.01 - 0.45 + 0.10 - 0.01 + 0.04) / 2, 1: 0.70, 2: 0.0,
                    3: (0.01 - 0.01 + 0.04 + 0.10 - 0.01 + 0.20) / 2, 4: 0.0, 5: 0.09})

    def test_the_expectations_of_the_first_and_of_later_rounds_are_corrected_separately(self):
        w = World()
        state = CR.CreditState(w.cfg)
        for check, shift in zip(state.calib, (0.0, 0.25)):
            check.start = lambda e, shift=shift: e + shift
        _, info = CR.assign_credit([w.group], w.worker, w.aggregator, w.cfg, state, 5)
        # S_k - E_k as in the test above, 0.25 less in the four Workers of the second round
        self.assertAlmostEqual(info["luck_abs"], (0.20 + 0.04 + abs(0.45 - 0.25) + (0.04 + 0.25) * 2 + (0.20 + 0.25)) / 6)

    def test_what_a_report_is_worth_alone_is_learned_from_the_question_and_the_subtask(self):
        w = World()
        _, vs, _, _ = w.credit()
        alone = [v for v in vs if PR.READ_ALONE in v.context]
        self.assertEqual([round(v.target, 6) for v in alone], [0.10, 0.75, 0.01, 0.01, 0.01, 0.10])
        for v, sub in zip(alone, ("Which film won Best Visual Effects in 2010", "The film is Inception, find where its director was born",
                                  "Find where the director of this film was born", "Search the question itself")):
            self.assertIn(QUESTION, v.context)
            self.assertIn("Your subtask:\n" + sub + "\n", v.context)
            self.assertNotIn("(uses report", v.context)
            self.assertNotIn("plan", v.context.split(PR.READ_ALONE)[1])
            self.assertNotIn("Search results:", v.context)               # read once, before the Worker starts
        # the report is shown to the Aggregator without its round, so nothing but the question, the subtask and the report counts
        prompts = [CR.alone_key(ln)[2] for ln in CR.executed_lines([w.group])]
        self.assertEqual([[(t, k) for t, k, _, _ in p] for p in prompts], [[(0, 0)], [(0, 0)], [], [], [], [(0, 0)]])

    def test_the_switch_only_turns_the_subtraction_off(self):
        on, off = World(), World(subtract_luck=False)
        a, b = on.credit(beta=1.0), off.credit(beta=1.0)
        self.assertEqual((a[2]["beta"], b[2]["beta"], b[2]["beta_fit"]), (1.0, 0.0, 1.0))
        self.assertAlmostEqual(self.planner_credits(b[0], b[2])[FIRST[0]], 0.395)                 # the plain final score
        alone = [[v for v in x[1] if PR.READ_ALONE in v.context] for x in (a, b)]
        self.assertEqual(*alone)                                         # E_k is trained on the same targets
        self.assertEqual(a[3].state(), b[3].state())                     # beta and the drift check keep their history
        self.assertEqual(a[2]["luck_abs"], b[2]["luck_abs"])
        worth = [[r.rounds[t].blocks[0].contribution for f in w.group for r in f for t in (0, 1)] for w in (on, off)]
        self.assertEqual([x == y for x, y in zip(*worth)], [False, True] * 4)                    # nobody comes after the second round

    def test_worker_step_credit_and_reading_targets(self):
        w = World()
        ps, vs, info, _ = w.credit()
        film = w.group[0][0].rounds[0].blocks[0]
        self.assertEqual(film.readings, [0.2, 0.2, 0.5, 0.5])
        last = 0.95 * 0.2 * (0.44 - 0.5)                                 # search 0, open +0.3, report 0, then the small tail
        self.assertAlmostEqual(film.advantages[2], last)
        self.assertAlmostEqual(film.advantages[1], 0.3 + 0.95 * last)
        self.assertAlmostEqual(film.advantages[0], 0.95 * film.advantages[1])
        workers = [s for s in ps if s.role == "worker"]
        # one advantage per step; one target per reading: V before each step and after each hand-off, E_k before each of the 6 Workers
        self.assertEqual((len(workers), len(vs)), (15, 6 + 15 + 6))
        self.assertAlmostEqual(vs[3 + 1].target, 0.44)                   # the hand-off reading is regressed on the contribution
        # a Worker is one sequence for the model, whatever the number of its steps, and one short one for its hand-off
        mine = [s for s in w.samples if s.role == "worker"]
        self.assertEqual([(len(s.replies), len(s.reads)) for s in mine[:4]], [(3, 4), (0, 1), (3, 4), (0, 1)])
        self.assertIs(mine[0].ids, film.chat.ids)
        self.assertEqual((info["steps"]["max"], info["steps"]["mean"], info["forced"]), (3, 15 / 6, {"calls": 3, "length": 0}))
        # a second-round step counts half as much as a first-round step (B = 2)
        city = w.group[0][0].rounds[1].blocks[0]
        ratio = lambda s, a: s.advantage / a  # noqa: E731
        i = next(i for i, s in enumerate(workers) if s.prompt == text_of(city.chat.ids[:city.steps[1].completion.start]))
        self.assertAlmostEqual(ratio(workers[i], city.advantages[1]) / ratio(workers[1], film.advantages[1]), 0.5)

    def test_a_fabricated_quote_gets_the_minimum_contribution(self):
        w = World(FakePlanner(first=["1. Which film (guess)", FIRST[1]], second=["DONE"]))
        ps, _, info, _ = w.credit()
        b = w.group[0][0].rounds[0].blocks[0]
        self.assertEqual((b.status, b.contribution, b.readings), (E.FABRICATED, 0.0, [0.2, 0.2]))
        self.assertAlmostEqual(b.advantages[0], (0.2 - 0.2) + 0.95 * (-1.0 - 0.2))
        self.assertEqual(info["status"][E.FABRICATED], 1)
        self.assertTrue(all(abs(a) < 1e-12 for a in self.planner_credits(ps, info).values()))     # nobody found anything

    def test_shared_reward_ablation(self):
        w = World(planner_credit="shared", worker_credit="shared")
        ps, vs, info, _ = w.credit(beta=1.0)
        self.assertEqual((vs, info["beta"]), ([], 0.0))                  # no reading is used, so none is trained
        team = PC.group_relative([0.80, 0.10, 0.01, 0.10])
        (a, b), (c, d) = w.group
        self.close(self.planner_credits(ps, info), {FIRST[0]: (team[0] + team[1]) / 2, FIRST[1]: (team[2] + team[3]) / 2,
                                                    **dict(zip(SECOND, team))})
        self.assertAlmostEqual(a.rounds[1].blocks[0].advantages[0], team[0])
        self.assertAlmostEqual(a.rounds[0].blocks[0].advantages[2], (team[0] + team[1]) / 2)
        w = World(worker_credit="report")
        _, vs, _, _ = w.credit()
        self.assertEqual(len(set(w.group[0][0].rounds[0].blocks[0].advantages)), 1)               # one number per report
        self.assertEqual(len(vs), 6)                                     # only the readings of the Planner credit are left
        self.assertTrue(all(PR.READ_ALONE in v.context for v in vs))
        _, vs, _, _ = World(planner_credit="shared").credit()
        self.assertEqual(len(vs), 21)                                    # and only those of the Worker credit
        self.assertFalse(any(PR.READ_ALONE in v.context for v in vs))

    def test_training_uses_the_sampled_tokens_of_the_right_model(self):
        cut = Raw("1. Search the question itself", toks("1. Search the question itself", stop=False))
        odd = Raw(FIRST[0], (7, 8, 9, END))                              # the same text, split differently
        w = World(FakePlanner(first=[odd, cut], second=["DONE"]))
        ps, vs, info, _ = w.credit()
        planner = [s for s in ps if s.role == "planner"]
        self.assertEqual([s.tokens for s in planner[:4]], [odd.tokens, toks("DONE"), toks("DONE"), cut.tokens])       # one after the other
        self.assertNotIn(END, planner[3].tokens)                         # no end token is invented for the plan that was cut
        self.assertEqual(info["plans_cut"], 1)
        self.assertEqual({(s.role, s.prompt[:2]) for s in ps}, {("planner", "P:"), ("worker", "W:")})
        self.assertEqual({v.context[:2] for v in vs}, {"W:"})

    def test_the_aggregator_reads_every_set_of_reports_once(self):
        w = World()
        _, _, info, _ = w.credit()
        # sets: {}, {film}, {film, city}, {film of round 2}; leaving film and city out gives {} again. Alone: city and the film of
        # round 2 (the film of round 1 alone is what the Aggregator read after the first round)
        self.assertEqual(info["aggregator_passes"], 4 + 2)
        _, _, info, _ = World(planner_credit="shared").credit()
        self.assertEqual(info["aggregator_passes"], 4)                   # nothing extra when the Planner credit does not need it


class ReviewTest(unittest.TestCase):
    """The v2 protocol: a team that finds nothing new is reviewed in a conversation of its own, and the reply there is the Planner's decision."""
    NOTHING, AGAIN = "1. Search the question itself", "1. Search the question itself once more"
    FILM, CITY = "1. Which film won Best Visual Effects in 2010", "1. The film is Inception, find where its director was born (uses report 3.1)"

    def trained(self, w):
        """The Planner's sequences: what it had seen, the replies that are trained in it with their credits, and their formats."""
        _, _, info, _ = w.credit()
        rows = [s for s in w.samples if s.role == "planner"]
        for s in rows:
            self.assertEqual(sorted(s.forms), [a for a, _, _ in s.replies])
        scale = info["planner_scale"]
        return [(text_of(s.ids[:s.replies[0][0]]), [(text_of(s.ids[a:e]), round(adv * scale, 6)) for a, e, adv in s.replies],
                 [s.forms[a] for a, _, _ in s.replies]) for s in rows], info

    def test_every_reply_is_trained_where_it_was_written(self):
        w = World(FakePlanner([self.NOTHING], [self.AGAIN, self.NOTHING], ["MORE\n" + self.FILM, "DONE"], [self.CITY], ["DONE"]),
                  v2=True, rounds=20, split_prob=0.0)
        (a,), (b,) = w.group
        self.assertEqual([len(r.rounds) for r in (a, b)], [4, 2])
        self.assertEqual([[c.review for c, _, _ in r.decided] for r in (a, b)], [[False, False, True, False, False], [False, False, True]])
        self.assertEqual([str(reply) for _, reply, _ in a.decided], [self.NOTHING, self.AGAIN, "MORE\n" + self.FILM, self.CITY, "DONE"])
        rows, info = self.trained(w)
        self.assertEqual([round(x, 6) for x in a.scores], [0.01, 0.01, 0.10, 0.80])
        first, later, review = Form(False, 2, 256), Form(True, 2, 256), Form(True, 2, 256, True)
        # the plan after MORE is worth what it and the next round add to stopping there; DONE is worth nothing, in a review, too
        self.assertEqual([(replies, forms) for _, replies, forms in rows], [
            ([(self.NOTHING, 0.79), (self.AGAIN, 0.79)], [first, later]), ([("MORE\n" + self.FILM, 0.79)], [review]), ([(self.CITY, 0.70), ("DONE", 0.0)], [later] * 2),
            ([(self.NOTHING, -0.79), (self.NOTHING, 0.0)], [first, later]), ([("DONE", 0.0)], [review])])
        seen = [prompt for prompt, _, _ in rows]
        self.assertTrue(all("You lead a research team" in p for p in (seen[0], seen[2], seen[3])))
        self.assertTrue(all("reviewing stalled research" in p and "You lead a research team" not in p for p in (seen[1], seen[4])))
        # the conversation that is opened again holds everything that was said, and the plan without the word MORE
        self.assertIn("<|assistant|>" + self.NOTHING, seen[2])
        self.assertIn("<|assistant|>" + self.FILM, seen[2])
        self.assertNotIn("MORE", seen[2])
        self.assertEqual(seen[2].count("is over"), 3)
        self.assertEqual(w.samples[-5].ids[-1], END)            # the message that was answered in the review is not left in the first one
        self.assertEqual(info["reviews"], {"asked": 2, "done": 1})
        self.assertEqual((info["planner_samples"], info["malformed"], info["plans_cut"]), (8, 0, 0))

    def test_a_review_can_be_decided_twice(self):
        w = World(FakePlanner([self.NOTHING], [self.AGAIN], ["MORE\n" + self.FILM, "DONE"], ["DONE"]), n=1, v2=True, rounds=20, coins=(False, True))
        (a, b), = w.group
        self.assertEqual([(r.split, r.ended, len(r.rounds)) for r in (a, b)], [(2, "done", 3), (2, "done", 2)])
        rows, info = self.trained(w)
        # MORE against DONE from the same state: 0.10 - 0.01, and each half counts half; what was decided before the split belongs to both
        # and is trained once
        norm = (1 + 1 + 0.5 * 3) / 5
        self.assertEqual([[(text, round(x * norm, 6)) for text, x in replies] for _, replies, _ in rows],
                         [[(self.NOTHING, 0.0), (self.AGAIN, round((0.10 + 0.01) / 2 - 0.01, 6))], [("MORE\n" + self.FILM, 0.045)], [("DONE", 0.0)], [("DONE", -0.045)]])
        self.assertEqual(rows[1][0], rows[3][0])                # the same question to both
        self.assertEqual(info["reviews"], {"asked": 2, "done": 1})

    def test_a_split_right_after_a_review(self):
        w = World(FakePlanner([self.NOTHING], [self.AGAIN], ["MORE\n" + self.FILM], [self.CITY, "DONE"], ["DONE"]), n=1, v2=True, rounds=20,
                  coins=(False, False, True))
        (a, b), = w.group
        self.assertEqual([(r.split, len(r.rounds)) for r in (a, b)], [(3, 4), (3, 3)])
        rows, _ = self.trained(w)
        self.assertEqual([[text for text, _ in replies] for _, replies, _ in rows],
                         [[self.NOTHING, self.AGAIN], ["MORE\n" + self.FILM], [self.CITY, "DONE"], ["DONE"]])
        self.assertEqual(rows[2][0], rows[3][0])                # both go on in the usual conversation, each in its own
        self.assertIn("You lead a research team", rows[3][0])
        self.assertIsNot(a.decided[3][0], b.decided[3][0])
        self.assertIs(a.decided[2][0], b.decided[2][0])

    def test_the_readings_see_the_start_of_the_worker(self):
        second = SECOND[:3] + SECOND[2:3]                       # the last one would open a page that its search does not find
        w = World(FakePlanner(second=second), v2=True)
        r = w.group[0][0]
        b = r.rounds[0].blocks[0]
        self.assertIn("To read [2], write <open>2</open>", text_of(b.chat.ids))
        self.assertIn("[1] film\n", text_of(b.chat.ids))
        self.assertIn("Page [1]:\nInception won", text_of(b.chat.ids))
        alone, = unpack([Sample("worker", b.chat.ids, reads=[T.alone_read(b, w.worker)])])[1]
        self.assertEqual([alone], unpack([T.start_sample(r, 0, 0, w.worker, w.cfg, "corpus", True)])[1])
        # nothing else is different: the example of the first tests has the same credits
        _, _, info, _ = w.credit()
        _, _, before, _ = World(FakePlanner(second=second)).credit()
        self.assertEqual([info[k] for k in ("planner_scale", "worker_scale", "score_mean", "contribution_mean", "status")],
                         [before[k] for k in ("planner_scale", "worker_scale", "score_mean", "contribution_mean", "status")])


class UpdateRoutingTest(unittest.TestCase):
    def test_each_model_is_updated_on_the_samples_of_its_own_role(self):
        class Model:
            def __init__(self, fails=False):
                self.fails = fails

            def update(self, samples, **kw):
                self.got = ([a for s in samples for _, _, a in s.replies], kw["epochs"])
                if self.fails:
                    raise FloatingPointError("non-finite loss")
                return {"policy_steps": len(samples)}
        samples = [Sample(role, [1, 2], [(1, 2, a)]) for a, role in ((1.0, "planner"), (2.0, "worker"), (3.0, "worker"))]
        planner, worker = Model(), Model(fails=True)
        out = TR.update_models({"planner": planner, "worker": worker}, samples, make_cfg())
        self.assertEqual((planner.got, worker.got), (([1.0], 2), ([2.0, 3.0], 2)))
        self.assertEqual(out["planner"], {"policy_steps": 1})          # the other model keeps its update
        self.assertIn("non-finite", out["worker"]["failed"])


class InferenceTest(unittest.TestCase):
    def test_prune_in_both_rounds(self):
        class Reader(FakeWorker):
            def value(self, c):
                return 0.05 if "question itself" in self.subtask(c) else 0.3
        planner = FakePlanner(first=[FIRST[0] + "\n2. Search the question itself"], second=["1. Search the question itself\n2. Go on"])
        reader = Reader()
        w = World(planner, n=1, greedy=True, on_plan=lambda rs, t: EV.prune(rs, t, reader, make_cfg(), "corpus", 0.1))
        r = w.group[0][0]
        self.assertEqual([[b.pruned for b in rd.blocks] for rd in r.rounds], [[False, True], [True, False]])
        self.assertEqual(r.rounds[0].blocks[1].steps, [])                # the pruned Worker never ran
        self.assertIn("Report 1.2 (subtask: Search the question itself): not carried out", planner.prompts[1])

    def test_control(self):
        w = World(FakePlanner(first=["1. A\n2. B"], second=["1. C (uses report 1.1)"]), n=1, greedy=True,
                  on_plan=lambda rs, t: [T.control_round(r.rounds[t]) for r in rs])
        r = w.group[0][0]                                                # as many Workers as planned, each on the whole question
        self.assertEqual([rd.lines for rd in r.rounds], [[PR.CONTROL_SUBTASK] * 2, [PR.CONTROL_SUBTASK]])
        self.assertTrue(all(rd.meta["control"] for rd in r.rounds))


if __name__ == "__main__":
    unittest.main()
