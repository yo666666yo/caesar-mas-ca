"""Planner credit (plain Python, no model): python -m unittest tests.test_planner_ca -v"""
from __future__ import annotations

import math
import random
import unittest

from caesar import planner_ca as PC


class ScoreTest(unittest.TestCase):
    def test_worked_example(self):
        # plan A, B, C of the worked example; both Workers found their fact: score 0.80, reading differences
        # +0.165 (A), +0.09 (B), 0 (C); beta = 1 -> plan level 0.545 (true mean 0.515)
        y = PC.corrected_score(0.80, [0.340 - 0.175, 0.45 - 0.36, 0.0], 1.0)
        self.assertAlmostEqual(y, 0.545)
        # same plan, B found nothing: score 0.20, B's reading falls from 0.36 to 0
        y2 = PC.corrected_score(0.20, [0.165, PC.planner_diff(0.36, 0.0), 0.0], 1.0)
        self.assertAlmostEqual(y2, 0.395)
        # the raw scores differ by 0.60, the corrected ones by 0.15
        self.assertAlmostEqual(y - y2, 0.15)

    def test_group_relative(self):
        a = PC.group_relative([1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(a[0], 1.0)
        self.assertAlmostEqual(a[1], -1.0 / 3)
        self.assertAlmostEqual(sum(a), 0.0)
        self.assertEqual(PC.group_relative([0.3]), [0.0])
        # a constant added to every plan of the group (e.g. a no-decomposition reference) cancels
        b = PC.group_relative([1.5, 0.5, 0.5, 0.5])
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y)


class BetaTest(unittest.TestCase):
    def test_zero_during_warmup_then_least_squares(self):
        rng = random.Random(0)
        est = PC.BetaEstimator(window=16, warmup=3, beta_max=1.0)
        for u in range(5):
            self.assertEqual(est.beta(), 0.0) if u < 3 else self.assertAlmostEqual(est.beta(), 0.6, delta=0.05)
            scores, diffs = [], []
            for _ in range(8):
                level = rng.random()                     # question difficulty: removed by the centring
                d = [rng.gauss(0, 0.2) for _ in range(8)]
                scores.append([level + 0.6 * x + rng.gauss(0, 0.01) for x in d])
                diffs.append(d)
            est.add(scores, diffs)

    def test_clipped_and_safe(self):
        est = PC.BetaEstimator(window=4, warmup=1)
        est.add([[0.0, 1.0]], [[0.0, 0.1]])              # slope 10 -> clipped to 1
        self.assertEqual(est.beta(), 1.0)
        est2 = PC.BetaEstimator(window=4, warmup=1)
        est2.add([[0.0, 1.0]], [[0.1, 0.0]])             # negative slope -> 0: an uninformative reading does no harm
        self.assertEqual(est2.beta(), 0.0)
        est3 = PC.BetaEstimator(window=4, warmup=1)
        est3.add([[0.2, 0.7]], [[0.0, 0.0]])             # readings never move -> 0
        self.assertEqual(est3.beta(), 0.0)

    def test_window_and_state(self):
        est = PC.BetaEstimator(window=2, warmup=1)
        est.add([[0.0, 1.0]], [[0.0, 2.0]])              # slope 0.5
        est.add([[0.0, 1.0]], [[0.0, 2.0]])
        est.add([[0.0, 1.0]], [[0.0, 4.0]])              # slope 0.25, the first update has left the window
        expect = (2.0 / 2 + 4.0 / 2) / (4.0 / 2 + 16.0 / 2)
        self.assertAlmostEqual(est.beta(), expect)
        other = PC.BetaEstimator(window=2, warmup=1)
        other.load_state(est.state())
        self.assertAlmostEqual(other.beta(), expect)


class CalibratorTest(unittest.TestCase):
    def pairs(self, rng, n, bias_high):
        out = []
        for _ in range(n):
            start = rng.random()
            mean_end = start - (bias_high if start > 0.75 else 0.0)   # high start readings are too optimistic
            out.append((start, mean_end + rng.gauss(0, 0.05)))
        return out

    def test_unbiased_readings_are_left_alone(self):
        rng = random.Random(1)
        cal = PC.BucketCalibrator(n_buckets=4, window=8, z=3.0, min_count=20)
        for _ in range(8):
            info = cal.add(self.pairs(rng, 200, 0.0))
        self.assertEqual(info["flagged"], [])
        self.assertEqual(cal.beta_scale, 1.0)
        self.assertTrue(all(abs(o) < 0.03 for o in cal.offsets))

    def test_one_drifting_type_is_recentred_and_beta_shrinks(self):
        rng = random.Random(2)
        cal = PC.BucketCalibrator(n_buckets=4, window=8, z=3.0, min_count=20, shrink=0.5)
        info = cal.add(self.pairs(rng, 400, 0.2))
        self.assertEqual(info["flagged"], [3])                       # only the top bin has drifted
        self.assertAlmostEqual(cal.offsets[3], -0.2, delta=0.03)
        self.assertEqual(cal.beta_scale, 0.5)
        self.assertAlmostEqual(cal.start(0.9), 0.9 - 0.2, delta=0.03)   # its start readings are pulled down
        self.assertAlmostEqual(cal.start(0.1), 0.1, delta=0.03)         # the other types are untouched
        info = cal.add(self.pairs(rng, 400, 0.2))                    # after the re-centring the bin passes
        self.assertEqual(info["flagged"], [])
        self.assertEqual(cal.beta_scale, 1.0)

    def test_opposite_drifts_do_not_hide_each_other(self):
        # the batch mean is ~0, yet two types are off in opposite directions
        rng = random.Random(3)
        pairs = []
        for _ in range(600):
            start = rng.random()
            shift = 0.15 if start < 0.25 else (-0.15 if start > 0.75 else 0.0)
            pairs.append((start, start + shift + rng.gauss(0, 0.05)))
        self.assertLess(abs(sum(b - a for a, b in pairs) / len(pairs)), 0.02)
        cal = PC.BucketCalibrator(n_buckets=4, window=8, z=3.0, min_count=20)
        self.assertEqual(sorted(cal.add(pairs)["flagged"]), [0, 3])

    def test_state_roundtrip(self):
        rng = random.Random(4)
        cal = PC.BucketCalibrator(n_buckets=4, window=8, min_count=20)
        cal.add(self.pairs(rng, 300, 0.2))
        other = PC.BucketCalibrator(n_buckets=4, window=8, min_count=20)
        other.load_state(cal.state())
        self.assertEqual(other.offsets, cal.offsets)
        self.assertEqual(other.start(0.9), cal.start(0.9))


class SlotTest(unittest.TestCase):
    def test_slots(self):
        self.assertEqual(PC.slot_kinds(2, 4), ["R", "R", "S", "N"])
        self.assertEqual(PC.slot_kinds(4, 4), ["R", "R", "R", "R"])
        self.assertTrue(PC.well_formed(["R", "S", "N", "N"]))
        self.assertTrue(PC.well_formed(["R", "R", "R", "R"]))
        self.assertFalse(PC.well_formed(["R", "N", "S", "N"]))      # nothing may come before the stop
        self.assertFalse(PC.well_formed(["R", "S", "R", "N"]))      # no line after the stop
        self.assertFalse(PC.well_formed(["R", "S", "S", "N"]))

    def test_plans_of_different_length_do_not_mix_illegally(self):
        chain = PC.SwapChain([1, 3, 3], 3, seed=0)
        for _ in range(500):
            p = chain.propose()
            if p is None:
                continue
            k, g, h, new_g, new_h = p
            chain.apply(k, g, h)
            for g2 in range(3):
                self.assertTrue(PC.well_formed(chain.kinds_of(chain.key(g2))))
        # every executed block is still used exactly once
        used = sorted(b for ct in chain.contents() for b in ct)
        self.assertEqual(used, sorted([(0, 0)] + [(g, k) for g in (1, 2) for k in range(3)]))


class ChainTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.n_lines, self.K = [2, 2, 2], 2
        self.blocks = [(g, k) for g in range(3) for k in range(2)]
        # a planner whose second line depends on its first (coupled), and a score with a pairing effect
        self.a = {b: rng.gauss(0, 1) for b in self.blocks}
        self.pair = {(b0, b1): rng.gauss(0, 1) for b0 in self.blocks for b1 in self.blocks}
        self.val = {b: rng.random() for b in self.blocks}

    def logp(self, content):
        return sum(self.a[b] for b in content) + 0.7 * self.pair[(content[0], content[1])]

    def y(self, content):
        return self.val[content[0]] * self.val[content[1]]      # both lines are needed: a pure pairing effect

    def fns(self, calls):
        def logp_fn(items):
            calls["logp"] += len(items)
            return [self.logp(ct) for _, ct in items]

        def y_fn(items):
            calls["y"] += len(items)
            return [self.y(ct) for _, ct in items]
        return logp_fn, y_fn

    def test_no_swaps_is_plain_group_relative_credit(self):
        calls = {"logp": 0, "y": 0}
        logp_fn, y_fn = self.fns(calls)
        chain = PC.SwapChain(self.n_lines, self.K, seed=1)
        own = chain.contents()
        coefs, stats = PC.run_chains([chain], 0, logp_fn, y_fn)
        credit = PC.group_relative([self.y(ct) for ct in own])
        for ct, a in zip(own, credit):
            self.assertAlmostEqual(coefs[0][ct], a / 3)
        self.assertEqual(calls["logp"], 0)                       # no probability is needed without swaps

    def test_chain_matches_exact_joint_probability_weighting(self):
        states = PC.enumerate_states(self.n_lines, self.K)
        self.assertEqual(len(states), 36)                        # 3! reassignments per slot
        exact = PC.exact_coefs(states, self.logp, self.y)
        calls = {"logp": 0, "y": 0}
        logp_fn, y_fn = self.fns(calls)
        total = {}
        runs, steps = 40, 3000
        for seed in range(runs):
            coefs, stats = PC.run_chains([PC.SwapChain(self.n_lines, self.K, seed=seed)], steps, logp_fn, y_fn)
            for ct, v in coefs[0].items():
                total[ct] = total.get(ct, 0.0) + v / runs
        for ct in set(exact) | set(total):
            self.assertAlmostEqual(total.get(ct, 0.0), exact.get(ct, 0.0), delta=0.01)
        # caching: only the 9 possible plans are ever scored per chain, however long it runs
        self.assertLessEqual(calls["y"], runs * 9)
        self.assertLessEqual(calls["logp"], runs * 9)

    def test_uniform_ablation_differs_and_matches_its_own_reference(self):
        states = PC.enumerate_states(self.n_lines, self.K)
        weighted = PC.exact_coefs(states, self.logp, self.y)
        uniform = PC.exact_coefs(states, self.logp, self.y, use_weights=False)
        self.assertGreater(max(abs(weighted[ct] - uniform[ct]) for ct in weighted), 0.01)
        calls = {"logp": 0, "y": 0}
        logp_fn, y_fn = self.fns(calls)
        total = {}
        for seed in range(20):
            coefs, _ = PC.run_chains([PC.SwapChain(self.n_lines, self.K, seed=seed)], 3000, logp_fn, y_fn,
                                     use_weights=False)
            for ct, v in coefs[0].items():
                total[ct] = total.get(ct, 0.0) + v / 20
        for ct in uniform:
            self.assertAlmostEqual(total.get(ct, 0.0), uniform[ct], delta=0.01)
        self.assertEqual(calls["logp"], 0)

    def test_swapping_averages_out_pairing_luck(self):
        # two sibling plans of the same value; this time plan 0 drew (found, missed) and plan 1 (missed, found).
        # a product planner (every combination equally likely): after swapping, both plans get the same level
        found = {(0, 0): 1.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 1.0}

        def y_fn(items):
            return [found[ct[0]] * found[ct[1]] for _, ct in items]

        def logp_fn(items):
            return [0.0 for _ in items]
        coefs, stats = PC.run_chains([PC.SwapChain([2, 2], 2, seed=3)], 4000, logp_fn, y_fn)
        self.assertEqual(stats["accept_rate"], 1.0)
        self.assertEqual(stats["distinct_states"], 2.0)
        lucky = ((0, 0), (1, 1))                                 # the recombined plan that has both facts
        self.assertAlmostEqual(coefs[0][lucky], 0.25, delta=0.02)     # credit +1 in half of the states, G = 2
        self.assertAlmostEqual(coefs[0][((0, 0), (0, 1))], 0.0, delta=1e-9)

    def test_impossible_plans_are_never_entered(self):
        # the Planner cannot write the recombined plans (probability zero under its truncated sampling)
        def logp_fn(items):
            return [0.0 if ct[0][0] == ct[1][0] else float("-inf") for _, ct in items]

        def y_fn(items):
            return [1.0 for _ in items]
        chain = PC.SwapChain([2, 2, 2], 2, seed=5)
        own = chain.contents()
        coefs, stats = PC.run_chains([chain], 300, logp_fn, y_fn)
        self.assertEqual(chain.contents(), own)
        self.assertEqual(stats["accept_rate"], 0.0)
        self.assertEqual(stats["distinct_states"], 1.0)

    def test_no_swaps_when_the_observed_plan_has_probability_zero(self):
        # bf16 rounding can push a sampled token just outside the top-k set: fall back to plain group-relative credit
        chain = PC.SwapChain([2, 2, 2], 2, seed=5)
        own = chain.contents()
        _, stats = PC.run_chains([chain], 200, lambda items: [float("-inf")] * len(items),
                                 lambda items: [1.0] * len(items))
        self.assertEqual(chain.contents(), own)
        self.assertEqual(stats["accept_rate"], 0.0)
        self.assertEqual(stats["observed_zero_prob"], 3)

    def test_frozen_plans_match_the_exact_weighting_over_the_others(self):
        # plan 1 was not sampled in canonical form: it stays as it is and the other plans are still weighted exactly
        logp = {ct: -0.3 * i for i, ct in enumerate(sorted(
            {ct for st in PC.enumerate_states([2, 2, 2], 2) for ct in st}))}
        y = {ct: math.sin(3.0 * i) for i, ct in enumerate(logp)}
        chain = PC.SwapChain([2, 2, 2], 2, seed=11, frozen=[1])
        own = chain.contents()[1]
        states = [st for st in PC.enumerate_states([2, 2, 2], 2) if st[1] == own]
        exact = PC.exact_coefs(states, logp.get, y.get)

        def logp_fn(items):
            self.assertNotIn(own, [ct for _, ct in items])          # a frozen plan is never scored
            return [logp[ct] for _, ct in items]
        coefs, stats = PC.run_chains([chain], 40000, logp_fn, lambda items: [y[ct] for _, ct in items])
        self.assertEqual(stats["frozen"], 1)
        for ct, v in exact.items():
            self.assertAlmostEqual(coefs[0].get(ct, 0.0), v, delta=0.02)

    def test_several_questions_are_batched_and_seeded(self):
        calls = {"logp": 0, "y": 0}
        logp_fn, y_fn = self.fns(calls)
        a, _ = PC.run_chains([PC.SwapChain(self.n_lines, self.K, seed=s) for s in (1, 2)], 50, logp_fn, y_fn)
        b, _ = PC.run_chains([PC.SwapChain(self.n_lines, self.K, seed=s) for s in (1, 2)], 50, logp_fn, y_fn)
        self.assertEqual(a, b)                                   # same seeds, same walk
        self.assertNotEqual(a[0], a[1])


if __name__ == "__main__":
    unittest.main()
