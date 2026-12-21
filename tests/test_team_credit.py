"""The team and the credit glue, end to end on CPU with stand-in models (no torch, no network):

    python -m unittest tests.test_team_credit -v

The stand-ins follow fixed rules, so every number below can be checked by hand. Question: in which city was the director of
the 2010 film with the Oscar for Best Visual Effects born? (London). Two first-round plans, two continuations each:

    plan A finds the film        A-a names the film and finds the city     A-b forgets the film's name and finds nothing
    plan B finds nothing         B-a finds nothing again                   B-b finds the film

The Aggregator's probability of "London": 0.01 without a report, 0.10 with the film, 0.75 with the city, 0.80 with both.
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
from rolemas.sequences import Conversation, Reply, Sample, Template
from rolemas.tools import StaticTools

DOCS = {"film": "Inception won the Academy Award for Best Visual Effects in 2010.",
        "city": "Christopher Nolan the director of Inception was born in London England.",
        "none": "Oscars are awarded every spring in Los Angeles California."}
QUESTION = "In which city was the director of the 2010 film with the Oscar for Best Visual Effects born?"
FIRST = ["1. Which film won Best Visual Effects in 2010", "1. Search the question itself"]
SECOND = ["1. The film is Inception, find where its director was born (uses report 1)",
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

    def converse(self, prompts, act, max_new, greedy=False):
        self.asked = (max_new, greedy)
        chats = [Conversation(self.encode(p)) for p in prompts]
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
        return chats


class FakePlanner(Fake):
    tag = "P:"

    def __init__(self, first=FIRST, second=SECOND):
        super().__init__()
        self.replies = {False: list(first), True: list(second)}

    def answer(self, p):
        kind = self.replies["The first round is over." in p]
        kind.append(kind.pop(0))
        return kind[-1]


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

    def logprob(self, prompts, completions):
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
    cfg.update(dict(dict(search_topk=1, worker_tool_calls=2, warmup_updates=0, beta_warmup=0, max_lines=2,
                         plans_per_question=2, max_seq_tokens=100_000, max_shown_tokens=5000), **kw))      # here a token is a letter
    return cfg


class World:
    """One question played through, with everything the tests look at."""

    def __init__(self, planner=None, n=2, on_plan=None, greedy=False, **kw):
        self.cfg = make_cfg(**kw)
        self.planner, self.worker, self.aggregator = planner or FakePlanner(), FakeWorker(), FakeAggregator()
        self.team = T.Team(T.Role(self.planner), T.Role(self.worker), T.Role(self.aggregator))
        starts = [T.Rollout("q1", QUESTION, "London") for _ in range(n)]
        self.group = T.run_team(starts, self.team, StaticTools(DOCS), self.cfg, "corpus", greedy, self.cfg.branches, on_plan)

    def credit(self, beta=0.0, update=5):
        state = CR.CreditState(self.cfg)
        state.beta.add([[0.0, 1.0]], [[0.0, beta]] if beta else [[0.0, -1.0]])          # history with this slope (0 or 1)
        self.samples, info = CR.assign_credit([self.group], self.worker, self.aggregator, self.cfg, state, update)
        return (*unpack(self.samples), info, state)


class TeamTest(unittest.TestCase):
    def test_two_rounds_share_the_first_one(self):
        w = World()
        (a, b), (c, d) = w.group
        self.assertIs(a.rounds[0], b.rounds[0])
        self.assertIsNot(a.rounds[0], c.rounds[0])
        self.assertEqual(a.rounds[0].lines, ["Which film won Best Visual Effects in 2010"])
        self.assertEqual([[len(r.rounds[1].blocks) for r in f] for f in w.group], [[1, 1], [1, 1]])
        self.assertEqual([s.kind for s in a.rounds[1].blocks[0].steps], ["search", "open", "report"])
        self.assertEqual([[r.rounds[t].blocks[0].status for r in f] for f in w.group for t in (0, 1)],
                         [[E.VERIFIED] * 2, [E.VERIFIED, E.UNSUPPORTED], [E.UNSUPPORTED] * 2, [E.UNSUPPORTED, E.VERIFIED]])
        self.assertEqual([[T.extract_answer(x) for x in (r.first_answer, r.answer_text)] for f in w.group for r in f],
                         [["Paris", "London"], ["Paris", "Paris"], ["Paris", "Paris"], ["Paris", "Paris"]])
        # 2 first-round Workers (3 + 2 steps) and 4 second-round Workers (3 + 2 + 2 + 3): nothing is run twice
        self.assertEqual(len(w.worker.prompts), 15)
        self.assertEqual((len(w.planner.prompts), len(w.aggregator.prompts)), (2 + 4, 2 + 4))
        self.assertEqual(w.aggregator.asked[1], True)                    # the Aggregator is greedy in training, too
        self.assertEqual(w.planner.asked, (w.cfg.max_new_second_plan, False))
        self.assertEqual(w.team.worker.tokens, sum(len(toks(s.completion)) for ln in CR.executed_lines([w.group]) for s in ln.block.steps))

    def test_what_the_planner_sees_in_the_second_round(self):
        w = World()
        first, second = w.planner.prompts[0], w.planner.prompts[2]
        self.assertIn("at most two rounds", first)                       # it knows from the start that it may go on
        self.assertTrue(second.startswith(first[:-len("<|assistant|>")]))         # the conversation goes on
        self.assertIn("<|assistant|>" + FIRST[0], second)
        self.assertIn("Report 1 (subtask: Which film won Best Visual Effects in 2010):\nFinding: see the quote.", second)
        self.assertIn("The team's current answer: Paris", second)
        self.assertNotIn("Search results", second)                       # not how the Workers searched
        other = w.planner.prompts[4]
        self.assertIn("Report 1 (subtask: Search the question itself): discarded, because it quotes no evidence", other)
        self.assertNotIn("nothing found", other)                         # the text of a discarded report is not shown

    def test_the_tag_is_seen_by_nobody_else(self):
        w = World()
        a = w.group[0][0]
        self.assertEqual((a.rounds[1].lines, a.rounds[1].uses), ([SECOND[0][3:-len(" (uses report 1)")]], [(0,)]))
        w.credit()
        for text in w.worker.prompts + w.aggregator.prompts + w.worker.contexts:
            self.assertNotIn("uses report", text)
        self.assertIn("Report of round 2, line 1 (subtask: The film is Inception", w.aggregator.prompts[2])
        self.assertIn("Report of round 1, line 1 (subtask: Which film", w.aggregator.prompts[2])

    def test_a_worker_sees_its_own_line_only_and_the_reading_sees_the_plans(self):
        w = World(FakePlanner(first=[FIRST[0] + "\n2. Search the question itself"]), n=1)
        r = w.group[0][0]
        for b in r.blocks:
            self.assertEqual(sum(line in text_of(b.chat.ids) for line in r.rounds[0].lines + r.rounds[1].lines), 1)
        plans = [rd.lines for rd in r.rounds]

        def contexts(sample):
            return [v.context for v in unpack([sample])[1]]
        b = r.rounds[0].blocks[1]
        ctx = contexts(Sample("worker", b.chat.ids, reads=T.step_reads(b, plans[:1], 1, w.worker)))
        self.assertIn("1. Which film won Best Visual Effects in 2010\n2. Search the question itself\nYou are working on line 2.", ctx[0])
        self.assertEqual(ctx[:1], contexts(T.start_sample(QUESTION, plans[:1], 1, w.worker, w.cfg, "corpus")))
        self.assertEqual((ctx[0].count("Search results:"), ctx[1].count("Search results:")), (0, 1))
        # what a reading sees is the conversation as the chat template would write it
        start = PR.worker_start_messages(QUESTION, b.subtask, 2, "corpus")
        self.assertEqual(ctx[0], w.worker.chat(start + [PR.read_message(plans[:1], 1)]))
        second, = contexts(T.start_sample(QUESTION, plans, 0, w.worker, w.cfg, "corpus"))
        self.assertIn("first plan for this question was:\n1. Which film", second)
        self.assertIn("second plan:\n1. The film is Inception", second)
        self.assertIn("line 1 of the second plan", second)
        self.assertNotIn("see the quote", second)                        # the reading sees plans, not reports
        b = r.rounds[0].blocks[0]
        hand, = contexts(T.handoff_sample(b, plans[:1], 0, w.worker))
        start = PR.worker_start_messages(QUESTION, b.subtask, 2, "corpus")
        self.assertEqual(hand, w.worker.chat(start + [{"role": "assistant", "content": b.steps[-1].completion},
                                                      PR.read_message(plans[:1], 0)]))
        self.assertIn("Finding: see the quote.", hand)
        self.assertNotIn("Search results:", hand)

    def test_done_and_malformed_replies(self):
        w = World(FakePlanner(second=["DONE", "I think the answer is Paris.", "DONE", SECOND[3]]))
        (a, b), (c, d) = w.group
        self.assertEqual([r.rounds[1].done for r in (a, b, c, d)], [True, True, True, False])
        self.assertEqual([r.rounds[1].meta["malformed"] for r in (a, b, c, d)], [False, True, False, False])
        self.assertEqual(len(w.aggregator.prompts), 2 + 1)               # DONE keeps the answer of the first round
        _, _, info, _ = w.credit()
        self.assertAlmostEqual(a.score, 0.10)
        self.assertEqual(a.score, a.first_score)
        self.assertEqual((info["second_round"]["done"], info["second_round"]["malformed"]), (0.75, 0.25))

    def test_uses_must_name_a_report_that_was_shown(self):
        self.assertEqual(T.split_uses("Find X (uses reports 1 and 3)"), ("Find X", [0, 2]))
        self.assertEqual(T.split_uses("Find X ( Uses report 2 )"), ("Find X", [1]))
        self.assertEqual(T.split_uses("Find what report 2 uses"), ("Find what report 2 uses", []))
        w = World(FakePlanner(second=["1. Go on (uses report 1, 2)\n2. (uses report 1)", "1. Go on (uses report 1)"]), n=2, max_lines=3)
        (a, b), (c, d) = w.group
        self.assertEqual((a.rounds[1].lines, a.rounds[1].uses, a.rounds[1].meta["invalid_uses"]), (["Go on"], [(0,)], 1))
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
        w = World(rounds=1, branches=1)
        self.assertEqual([[len(r.rounds) for r in f] for f in w.group], [[1], [1]])
        self.assertNotIn("two rounds", w.planner.prompts[0])
        self.assertEqual(w.group[0][0].answer_text, w.group[0][0].first_answer)
        ps, _, info, _ = w.credit()
        planner = [s for s in ps if s.role == "planner"]
        self.assertEqual([s.completion for s in planner], FIRST)
        self.assertAlmostEqual(planner[0].advantage * info["planner_scale"], 0.09)
        self.assertNotIn("second_round", info)


class CreditTest(unittest.TestCase):
    def planner_credits(self, ps, info, branches=2):
        """What the Planner wrote -> its credit, with the scale and the sampling weights taken out again."""
        rows = [s for s in ps if s.role == "planner"]
        weights = [1.0 if s.completion in FIRST else 1.0 / branches for s in rows]
        norm = sum(weights) / len(weights)
        return {s.completion: s.advantage * info["planner_scale"] * norm / w for s, w in zip(rows, weights)}

    def close(self, got, want):
        self.assertEqual(sorted(got), sorted(want))
        for k in want:
            self.assertAlmostEqual(got[k], want[k], msg=k)

    def test_the_example(self):
        w = World()
        ps, _, info, _ = w.credit()
        self.assertEqual([[round(r.score, 6) for r in f] for f in w.group], [[0.80, 0.10], [0.01, 0.10]])
        self.assertEqual([round(f[0].first_score, 6) for f in w.group], [0.10, 0.01])
        self.close(self.planner_credits(ps, info), {FIRST[0]: 0.395, FIRST[1]: -0.395, SECOND[0]: 0.70, SECOND[1]: -0.70,
                                                    SECOND[2]: -0.09, SECOND[3]: 0.09})
        (a, b), (c, d) = w.group
        # the film is worth what the second round makes of it: ((0.80 - 0.01) + (0.10 - 0.01)) / 2
        self.assertAlmostEqual(a.rounds[0].blocks[0].contribution, 0.44)
        self.assertAlmostEqual(a.rounds[1].blocks[0].contribution, 0.70)
        self.assertEqual((b.rounds[1].blocks[0].contribution, c.rounds[0].blocks[0].contribution), (0.0, 0.0))    # discarded
        self.assertAlmostEqual(d.rounds[1].blocks[0].contribution, 0.09)
        self.assertEqual((info["second_round"]["uses"], info["second_round"]["same_outcome"]), (0.25, 0.0))
        self.assertAlmostEqual(info["score_mean"], (0.80 + 0.10 + 0.01 + 0.10) / 4)

    def test_removing_the_report_alone_underrates_groundwork(self):
        w = World(remove_dependents=False)
        w.credit()
        self.assertAlmostEqual(w.group[0][0].rounds[0].blocks[0].contribution, ((0.80 - 0.75) + (0.10 - 0.01)) / 2)
        self.assertAlmostEqual(w.group[0][0].rounds[1].blocks[0].contribution, 0.70)

    def test_first_round_judged_by_its_own_score(self):
        ps, _, info, _ = World(first_round_score="stop").credit()
        got = self.planner_credits(ps, info)
        self.assertAlmostEqual(got[FIRST[0]], 0.09)
        self.assertAlmostEqual(got[SECOND[0]], 0.70)

    def test_without_branching(self):
        w = World(FakePlanner(second=SECOND[:1] + SECOND[2:3]), branches=1)
        ps, _, info, _ = w.credit()
        self.close(self.planner_credits(ps, info, branches=1), {FIRST[0]: 0.79, FIRST[1]: -0.79, SECOND[0]: 0.70, SECOND[2]: 0.0})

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
        # one drift check per round: 2 first-round subtasks, 4 second-round subtasks, each with (E_k, S_k)
        self.assertEqual([[(u, round(z, 6)) for u, z in c.hist[-1]] for c in state.calib],
                         [[(0.3, 0.10), (0.05, 0.01)], [(0.3, 0.75), (0.05, 0.01), (0.05, 0.01), (0.3, 0.10)]])
        other = CR.CreditState(w.cfg)
        other.load_state(state.state())
        self.assertEqual(other.state(), state.state())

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
        self.assertEqual(a[1], b[1])                                     # the readings are trained on the same targets
        self.assertEqual(a[3].state(), b[3].state())                     # beta and the drift check keep their history
        self.assertEqual(a[2]["luck_abs"], b[2]["luck_abs"])
        self.assertEqual([s.advantage for s in a[0] if s.role == "worker"], [s.advantage for s in b[0] if s.role == "worker"])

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
        self.assertEqual((b.status, b.contribution, b.readings), (E.FABRICATED, 0.0, [0.2, 0.0]))
        self.assertAlmostEqual(b.advantages[0], (0.0 - 0.2) + 0.95 * (-1.0 - 0.0))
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
        self.assertEqual([s.tokens for s in planner[:4]], [odd.tokens, toks("DONE"), toks("DONE"), cut.tokens])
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
        w = World(planner, n=1, branches=1, greedy=True, on_plan=lambda rs, t: EV.prune(rs, t, reader, make_cfg(), "corpus", 0.1))
        r = w.group[0][0]
        self.assertEqual([[b.pruned for b in rd.blocks] for rd in r.rounds], [[False, True], [True, False]])
        self.assertEqual(r.rounds[0].blocks[1].steps, [])                # the pruned Worker never ran
        self.assertIn("Report 2 (subtask: Search the question itself): not carried out", planner.prompts[1])
        r.rounds.append(T.Round(done=True))
        EV.prune([r], 2, reader, make_cfg(), "corpus", 0.1)              # nothing to prune after DONE

    def test_control(self):
        w = World(FakePlanner(first=["1. A\n2. B"], second=["1. C (uses report 1)"]), n=1, branches=1,
                  on_plan=lambda rs, t: [T.control_round(r.rounds[t]) for r in rs])
        r = w.group[0][0]                                                # as many Workers as planned, each on the whole question
        self.assertEqual([rd.lines for rd in r.rounds], [[PR.CONTROL_SUBTASK] * 2, [PR.CONTROL_SUBTASK]])
        self.assertTrue(all(rd.meta["control"] for rd in r.rounds))


if __name__ == "__main__":
    unittest.main()
