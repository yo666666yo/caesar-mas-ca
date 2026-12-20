"""The team and the credit glue, end to end on CPU with a stand-in model (no torch, no network):

    python -m unittest tests.test_team_credit -v

The stand-in follows fixed rules, so every number below can be checked by hand. Question: how many years apart
were Nolan and Villeneuve born (reference answer "3"). The Aggregator's probability of "3" is 0.1, plus 0.4 when a
report shown to it quotes Nolan's year and 0.4 when one quotes Villeneuve's year.
"""
from __future__ import annotations

import math
import re
import unittest

from caesar import credit as CR
from caesar import evaluate as EV
from caesar import evidence as E
from caesar import planner_ca as PC
from caesar import prompts as PR
from caesar import team as T
from caesar import train as TR
from caesar.config import Config
from caesar.generation import Generated, cut_at_stop, sampled_tokens
from caesar.tools import StaticTools

DOCS = {"d1": "Christopher Nolan was born on 30 July 1970 in London England.",
        "d2": "Denis Villeneuve was born on 3 October 1967 in Quebec Canada.",
        "d3": "Oscars are awarded every spring in Los Angeles California."}
QUESTION = "How many years apart were Nolan and Villeneuve born?"
PLANS = ["1. Nolan born\n2. Villeneuve born",          # both lines useful
         "1. Nolan born\n2. Oscars awarded",           # second line useless
         "1. Nolan born (guess)\n2. Villeneuve born"]  # first Worker invents its quote


END = 0


def toks(text, stop=True):
    """One token per character, then the end token."""
    return tuple(ord(ch) for ch in text) + ((END,) if stop else ())


def reply(text, stopped=True):
    return Generated(text, toks(text, stopped), stopped)


class FakeModel:
    """Chat formatting, scripted generation and rule-based forward passes."""

    def __init__(self, plans=PLANS):
        self.plans, self.n_plans = list(plans), 0
        self.read_calls, self.logprob_calls = 0, 0

    def chat(self, messages):
        return "".join("<|{}|>{}\n".format(m["role"], m["content"]) for m in messages) + "<|assistant|>"

    @staticmethod
    def subtask(prompt):
        return re.search(r"Your subtask:\n(.*)", prompt).group(1).strip()

    def generate(self, prompts, max_new, greedy=False):
        out = []
        for p in prompts:
            if "You lead a research team" in p:
                out.append(self.plans[self.n_plans % len(self.plans)])
                self.n_plans += 1
            elif "You write the team's final answer" in p:
                out.append("<answer>3</answer>")
            elif "Search results:" not in p:
                out.append("<search>{}</search>".format(self.subtask(p)))
            else:
                docid, passage = re.search(r"Search results:\n\[(\w+)\] \w+\n(.*)", p).groups()
                quote = " ".join(passage.split()[:8])
                if "(guess)" in self.subtask(p):
                    quote = quote.replace("1970", "1971")
                out.append('<report>\nFinding: see the quote.\nEvidence: "{}" [{}]\nCandidate answer: unknown\n'
                           '</report>'.format(quote, docid))
        return [t if isinstance(t, Generated) else reply(t) for t in out]

    completion_ids = staticmethod(toks)

    def sample_logprob(self, prompts, token_ids):
        self.scored = getattr(self, "scored", []) + [tuple(t) for t in token_ids]
        return [-0.01 * len(t) for t in token_ids]      # every recombination is about as likely

    def logprob(self, prompts, completions):
        self.logprob_calls += len(prompts)
        out = []
        for p, c in zip(prompts, completions):
            assert c.startswith("<answer>")         # the plain model only scores the reference answer
            out.append(math.log(0.1 + 0.4 * ("1970" in p) + 0.4 * ("1967" in p)))
        return out

    def read(self, contexts):
        self.read_calls += len(contexts)
        out = []
        for c in contexts:
            if "Oscars" in self.subtask(c):
                out.append(0.0)                     # a line that cannot help: reading 0 from the start
            else:
                out.append(0.35 if ("Search results:" in c or "Finding: see the quote." in c) else 0.2)
        return out


def make_cfg(**kw):
    cfg = Config()
    cfg.update(dict(dict(search_topk=1, worker_tool_calls=2, warmup_updates=0, beta_warmup=0, n_swaps=0,
                         max_lines=2, plans_per_question=3), **kw))
    return cfg


def rollout_group(model, cfg, n=3):
    group = [T.Rollout("q1", QUESTION, "3") for _ in range(n)]
    T.run_team(group, model.generate, model.chat, StaticTools(DOCS), cfg, source="corpus")
    return group


class TeamTest(unittest.TestCase):
    def setUp(self):
        self.model, self.cfg = FakeModel(), make_cfg()
        self.group = rollout_group(self.model, self.cfg)

    def test_plan_steps_and_reports(self):
        a, b, c = self.group
        self.assertEqual(a.lines, ["Nolan born", "Villeneuve born"])
        self.assertEqual([s.kind for s in a.blocks[0].steps], ["search", "report"])
        self.assertEqual([blk.status for blk in a.blocks], [E.VERIFIED, E.VERIFIED])
        self.assertEqual([blk.status for blk in c.blocks], [E.FABRICATED, E.VERIFIED])
        self.assertEqual(a.blocks[0].tool_calls, 1)
        self.assertEqual(T.extract_answer(a.answer_text), "3")
        # a fabricated report never reaches the Aggregator
        self.assertEqual([k for k, _, _ in c.reports()], [1])
        self.assertNotIn("1971", T.aggregator_prompt(c, self.model.chat))
        # removing one report leaves the text of the other unchanged (reports keep their line number)
        self.assertIn("Report for line 2", T.aggregator_prompt(a, self.model.chat, without=0))

    def test_worker_never_sees_the_other_lines_but_the_reading_does(self):
        a = self.group[0]
        for step in a.blocks[0].steps:
            self.assertNotIn("2. Villeneuve born", step.prompt)     # the plan is not in the Worker's context
        ctx = T.step_read_contexts(a.lines, 0, a.blocks[0], self.model.chat)
        self.assertEqual(len(ctx), 2)
        for c in ctx:
            self.assertIn("2. Villeneuve born", c)
            self.assertIn("You are working on line 1", c)
        self.assertEqual(ctx[0], T.start_read_context(QUESTION, a.lines, 0, "Nolan born", self.model.chat,
                                                      self.cfg, "corpus"))
        self.assertTrue(ctx[1].startswith(a.blocks[0].steps[1].prompt[:-len("<|assistant|>")]))
        hand = T.handoff_read_context(QUESTION, a.lines, 0, a.blocks[0], self.model.chat, self.cfg, "corpus")
        self.assertIn("Finding: see the quote.", hand)
        self.assertNotIn("Search results:", hand)       # short on purpose: question, subtask, report, plan

    def test_forced_report_and_malformed_plan(self):
        class Stubborn(FakeModel):
            def generate(self, prompts, max_new, greedy=False):
                if "You lead" in prompts[0]:
                    return [reply("I think we should just search.")] * len(prompts)
                return [reply("<search>Nolan born</search>" if "Hand in your <report> now" not in p
                              else "nothing found") for p in prompts]
        cfg = make_cfg()
        r = T.Rollout("q", QUESTION, "3")
        model = Stubborn()
        T.run_team([r], model.generate, model.chat, StaticTools(DOCS), cfg, source="corpus")
        self.assertEqual(r.lines, [PR.CONTROL_SUBTASK])              # no numbered line: one Worker on the question
        self.assertTrue(r.meta["plan_fallback"])
        self.assertEqual([s.kind for s in r.blocks[0].steps], ["search", "search", "report"])
        self.assertEqual(r.blocks[0].status, E.UNSUPPORTED)

    def test_parsers(self):
        self.assertEqual(T.parse_plan("<think>hm 1. no</think>\n1) A\n 2.  B  c\nnote\n3. C", 2), ["A", "B c"])
        self.assertEqual(T.extract_answer("<think>x</think><answer> 42 </answer>"), "42")
        self.assertIsNone(T.extract_answer("no tag"))
        self.assertEqual(PR.render_plan(["A", "B"]), "1. A\n2. B")
        self.assertEqual(PR.answer_completion(" 3 "), "<answer>3</answer>")


class CreditTest(unittest.TestCase):
    def run_credit(self, **kw):
        model, cfg = FakeModel(), make_cfg(**kw)
        group = rollout_group(model, cfg)
        state = CR.CreditState(cfg)
        state.beta.add([[0.0, 1.0]], [[0.0, 1.0]])          # history that gives beta = 1
        ps, vs, info = CR.assign_credit([group], model, cfg, state, update=5, source="corpus")
        return model, cfg, group, state, ps, vs, info

    def test_scores_and_contributions(self):
        _, _, (a, b, c), _, _, _, info = self.run_credit()
        self.assertAlmostEqual(a.score, 0.9)
        self.assertAlmostEqual(b.score, 0.5)
        self.assertAlmostEqual(c.score, 0.5)                 # the fabricated report is not shown
        self.assertAlmostEqual(a.blocks[0].contribution, 0.4)
        self.assertAlmostEqual(a.blocks[1].contribution, 0.4)
        self.assertAlmostEqual(b.blocks[1].contribution, 0.0)   # verified but useless
        self.assertAlmostEqual(c.blocks[0].contribution, 0.0)   # discarded
        self.assertEqual(info["status"][E.FABRICATED], 1)

    def test_worker_step_credit(self):
        _, cfg, (a, b, c), _, ps, vs, info = self.run_credit()
        nolan = a.blocks[0]
        self.assertEqual(nolan.readings, [0.2, 0.35, 0.35])
        last = 0.0 + 0.95 * 0.2 * (0.4 - 0.35)
        self.assertAlmostEqual(nolan.advantages[1], last)
        self.assertAlmostEqual(nolan.advantages[0], 0.15 + 0.95 * last)   # the search that found the page
        # a Worker on a useless line is not blamed: its reading was 0 from the start
        self.assertTrue(all(abs(x) < 1e-12 for x in b.blocks[1].advantages))
        # the Worker that invented a quote: its report is discarded (hand-off value 0) and it is credited with
        # the minimum contribution at full weight
        fake = c.blocks[0]
        self.assertEqual(fake.readings, [0.2, 0.35, 0.0])
        self.assertAlmostEqual(fake.advantages[1], (0.0 - 0.35) + 0.95 * (-1.0 - 0.0))
        self.assertAlmostEqual(fake.advantages[0], 0.15 + 0.95 * fake.advantages[1])
        self.assertLess(max(fake.advantages), -1.0)
        # one policy sample per Worker step, one reading target per reading
        workers = [s for s in ps if s.role == "worker"]
        self.assertEqual(len(workers), 12)                   # 6 Workers x 2 steps
        self.assertEqual(len(vs), 6 * 3)                     # 6 Workers x 3 readings
        scale = info["worker_scale"]
        self.assertAlmostEqual(workers[0].advantage * scale, nolan.advantages[0])
        # reading targets: the hand-off reading is regressed on the actual contribution
        self.assertAlmostEqual(vs[2].target, 0.4)

    def test_planner_credit_removes_worker_luck(self):
        _, cfg, (a, b, c), state, ps, vs, info = self.run_credit()
        self.assertEqual(info["beta"], 1.0)
        # corrected scores: a: 0.9 - (0.15 + 0.15) = 0.60;  b: 0.5 - (0.15 + 0) = 0.35;
        # c: 0.5 - ((0 - 0.2) + 0.15) = 0.55: the Worker's failure is charged to the Worker, not to the plan
        y = [0.60, 0.35, 0.55]
        credit = PC.group_relative(y)
        scale = info["planner_scale"]
        planners = {s.completion: s.advantage for s in ps if s.role == "planner"}
        self.assertEqual(set(planners), set(PLANS))
        for text, cr in zip(PLANS, credit):
            self.assertAlmostEqual(planners[text] * scale, cr)
        # raw scores would rank c with b; after the correction c is close to a (same plan, unlucky execution)
        self.assertGreater(planners[PLANS[2]], planners[PLANS[1]])
        # the history for the next update now holds this batch
        self.assertEqual(state.beta.seen, 2)

    def test_beta_is_zero_during_warmup(self):
        model, cfg = FakeModel(), make_cfg(beta_warmup=8)
        group = rollout_group(model, cfg)
        ps, vs, info = CR.assign_credit([group], model, cfg, CR.CreditState(cfg), update=0, source="corpus")
        self.assertEqual(info["beta"], 0.0)
        planners = {s.completion: s.advantage for s in ps if s.role == "planner"}
        credit = PC.group_relative([0.9, 0.5, 0.5])
        for text, cr in zip(PLANS, credit):
            self.assertAlmostEqual(planners[text] * info["planner_scale"], cr)

    def test_sibling_swaps(self):
        model, cfg, group, state, ps, vs, info = self.run_credit(n_swaps=200)
        self.assertGreater(info["swap"]["accept_rate"], 0.5)
        self.assertGreater(info["swap"]["distinct_states"], 3)
        planners = {s.completion: s.advantage for s in ps if s.role == "planner"}
        # credit now also lands on recombined plans that were never executed as such
        self.assertIn("1. Nolan born (guess)\n2. Oscars awarded", planners)
        self.assertGreater(info["pairing_rereads"], 0)       # readings re-read under recombined plans
        # no search was re-run and nothing was generated for the swaps
        self.assertEqual(model.n_plans, 3)
        # plans with both useful lines end above plans with the useless line
        self.assertGreater(planners["1. Nolan born\n2. Villeneuve born"], planners["1. Nolan born\n2. Oscars awarded"])
        # credits over all recombined plans still sum to zero (group-relative in every state)
        self.assertAlmostEqual(sum(planners.values()), 0.0, places=6)

    def test_training_uses_the_sampled_tokens(self):
        extra = reply("Plan:\n1. Nolan born\n2. Oscars awarded")                    # text around the lines
        cut = reply("1. Nolan born (guess)\n2. Villeneuve born", stopped=False)      # length limit: no end token
        other = Generated(PLANS[0], (7, 8, 9, END), True)                           # same text, split differently
        plans = [PLANS[0], PLANS[1], extra, cut, other]
        model, cfg = FakeModel(plans), make_cfg(n_swaps=300, plans_per_question=5)
        group = rollout_group(model, cfg, 5)
        long_step = group[0].blocks[0].steps[1]
        long_step.completion = reply(str(long_step.completion), stopped=False)
        ps, _, info = CR.assign_credit([group], model, cfg, CR.CreditState(cfg), update=5, source="corpus")
        self.assertEqual([r.canonical for r in group], [True, True, False, False, False])
        self.assertEqual((info["swap"]["frozen"], info["plans_cut"], info["worker_steps_cut"]), (3, 1, 1))
        planner = [s for s in ps if s.role == "planner"]
        tokens = [s.tokens for s in planner]
        self.assertEqual(len(tokens), len(set(tokens)))
        for raw in (extra, cut, other):                      # trained exactly as sampled
            self.assertIn(raw.token_ids, tokens)
            self.assertNotIn(raw.token_ids, model.scored)    # and never part of a swap
        self.assertNotIn(toks(str(cut)), tokens)             # no end token is invented for the plan that was cut
        self.assertEqual({t for t in tokens} - {extra.token_ids, cut.token_ids, other.token_ids}, set(model.scored))
        workers = [s for s in ps if s.role == "worker"]
        self.assertEqual(workers[1].tokens, toks(str(long_step.completion), stop=False))
        self.assertTrue(all(s.tokens[-1] == END for s in workers[2:]))

    def test_separate_planner_model(self):
        class Planner(FakeModel):                # another tokenizer, and it must never be asked for a reading or a team score
            @staticmethod
            def completion_ids(text):
                return tuple(1000 + ord(ch) for ch in text) + (END,)

            def generate(self, prompts, max_new, greedy=False):
                return [Generated(str(g), self.completion_ids(str(g)), True) for g in super().generate(prompts, max_new, greedy)]

            def logprob(self, prompts, completions):
                raise AssertionError("the team score belongs to the aggregator's model")

            def read(self, contexts):
                raise AssertionError("the readings belong to the workers' model")

            def chat(self, messages):
                return "P:" + super().chat(messages)

        class Worker(FakeModel):
            def sample_logprob(self, prompts, token_ids):
                raise AssertionError("plans are scored by the planner's model")

        planner, worker, cfg = Planner(), Worker(), make_cfg(n_swaps=200)
        group = [T.Rollout("q1", QUESTION, "3") for _ in range(3)]
        T.run_team(group, planner.generate, planner.chat, StaticTools(DOCS), cfg, source="corpus",
                   worker_generate=worker.generate, worker_chat=worker.chat)
        ps, vs, info = CR.assign_credit([group], worker, cfg, CR.CreditState(cfg), update=5, source="corpus", planner=planner)
        self.assertEqual(info["plan_canonical"], 1.0)
        self.assertGreater(info["swap"]["accept_rate"], 0.5)
        for s in ps:
            self.assertEqual(s.prompt.startswith("P:"), s.role == "planner")
            self.assertEqual(s.tokens[0] >= 1000, s.role == "planner")        # tokens of the model that is trained on them
        self.assertTrue(vs and not any(v.context.startswith("P:") for v in vs))

    def test_a_plan_longer_than_the_limit_is_never_entered(self):
        model, cfg = FakeModel(["1. Nolan born in which year\n2. Oscars", "1. Nolan\n2. Villeneuve born when"]), None
        cfg = make_cfg(n_swaps=200, plans_per_question=2, max_new_planner=39)
        group = rollout_group(model, cfg, 2)
        ps, _, info = CR.assign_credit([group], model, cfg, CR.CreditState(cfg), update=5, source="corpus")
        self.assertTrue(all(r.canonical for r in group))
        self.assertGreater(max(len(t) for t in model.scored), 39)
        self.assertLessEqual(max(len(s.tokens) for s in ps if s.role == "planner"), 39)

    def test_generation_records(self):
        self.assertEqual(cut_at_stop([5, 6, 2, 9, 9], [2, 9]), ((5, 6, 2), True))
        self.assertEqual(cut_at_stop([5, 6, 7], [2, 9]), ((5, 6, 7), False))
        with self.assertRaises(TypeError):
            sampled_tokens("plain text has no sampled tokens")

    def test_ablation_modes(self):
        _, _, (a, b, c), _, ps, vs, info = self.run_credit(planner_credit="shared", worker_credit="shared")
        self.assertEqual(vs, [])                             # no reading is used, so none is trained
        team = PC.group_relative([0.9, 0.5, 0.5])
        self.assertAlmostEqual(a.blocks[0].advantages[0], team[0])     # every step gets the team number
        self.assertAlmostEqual(c.blocks[0].advantages[1], team[2])
        planners = {s.completion: s.advantage for s in ps if s.role == "planner"}
        self.assertAlmostEqual(planners[PLANS[1]], planners[PLANS[2]])   # b and c cannot be told apart
        _, _, (a, b, c), _, ps, vs, info = self.run_credit(worker_credit="report")
        self.assertEqual(len(set(a.blocks[0].advantages)), 1)          # one number per report
        self.assertEqual(len(vs), 18)                                   # readings still feed the Planner credit


class UpdateRoutingTest(unittest.TestCase):
    def test_each_model_is_updated_on_the_samples_of_its_own_roles(self):
        class Model:
            def __init__(self, fails=False):
                self.fails = fails

            def update(self, samples, values, **kw):
                self.got = ([s[2] for s in samples], [v[1] for v in values], kw["epochs"])
                if self.fails:
                    raise FloatingPointError("non-finite loss")
                return {"policy_steps": len(samples)}
        ps = [CR.PolicySample("p", "t", (1,), a, role) for a, role in ((1.0, "planner"), (2.0, "worker"), (3.0, "worker"))]
        vs, cfg = [CR.ValueSample("c", 0.5)], make_cfg()
        planner, worker, shared = Model(), Model(fails=True), Model()
        out = TR.update_models({"planner": planner, "worker": worker}, ps, vs, cfg)
        self.assertEqual((planner.got, worker.got), (([1.0], [], 2), ([2.0, 3.0], [0.5], 2)))
        self.assertEqual(out["planner"], {"policy_steps": 1})          # the other model keeps its update
        self.assertIn("non-finite", out["worker"]["failed"])
        TR.update_models({"shared": shared}, ps, vs, cfg)
        self.assertEqual(shared.got, ([1.0, 2.0, 3.0], [0.5], 2))


class InferenceTest(unittest.TestCase):
    def test_prune_and_control(self):
        model, cfg = FakeModel(), make_cfg()
        rs = [T.Rollout("q1", QUESTION, "3") for _ in range(3)]
        T.run_planner(rs, model.generate, model.chat, cfg, "corpus")
        EV.prune(rs, model, cfg, "corpus", threshold=0.1)
        self.assertEqual([[b.pruned for b in r.blocks] for r in rs], [[False, False], [False, True], [False, False]])
        T.run_workers([(r, k) for r in rs for k in range(2)], model.generate, model.chat, StaticTools(DOCS), cfg, "corpus")
        self.assertEqual(rs[1].blocks[1].steps, [])          # the pruned Worker never ran
        self.assertEqual(len(rs[1].reports()), 1)
        r = T.Rollout("q1", QUESTION, "3")
        T.control_plan(r, 3)                                  # same number of Workers, each on the whole question
        self.assertEqual(r.lines, [PR.CONTROL_SUBTASK] * 3)
        self.assertTrue(r.meta["control"])


if __name__ == "__main__":
    unittest.main()
