"""Planner credit (plain Python, no model): python -m unittest tests.test_planner_ca -v"""
from __future__ import annotations

import math
import random
import unittest

from rolemas import planner_ca as PC


class ScoreTest(unittest.TestCase):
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


class RoundCreditTest(unittest.TestCase):
    """Question: the 2010 film with the Oscar for Best Visual Effects; where was its director born? (London)
    Plan A finds the film (score after the first round 0.10); one continuation then finds the city (0.80), the other one
    forgets to name the film and finds nothing (0.10). Plan B finds nothing (0.01); one continuation still finds nothing
    (0.01), the other one finds the film (0.10)."""
    final, stop = [[0.80, 0.10], [0.01, 0.10]], [0.10, 0.01]
    none = [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]

    def close(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y)

    def test_each_round_is_compared_within_its_own_state(self):
        first, second = PC.plan_credits(self.final, self.stop, *self.none, beta=0.0)
        self.close(first, [0.395, -0.395])                  # what comes of finding the film is part of the plan's score
        self.close(second[0], [0.70, -0.70])                # same first round: only the second plan makes the difference
        self.close(second[1], [-0.09, 0.09])                # a good continuation of a bad first round is still credited

    def test_the_myopic_ablation_hardly_pays_for_groundwork(self):
        first, second = PC.plan_credits(self.final, self.stop, *self.none, beta=0.0, target="stop")
        self.close(first, [0.09, -0.09])
        self.close(second[0], [0.70, -0.70])

    def test_without_branching_a_continuation_is_compared_with_stopping(self):
        first, second = PC.plan_credits([[0.80], [0.01]], self.stop, [0.0, 0.0], [[0.0], [0.0]], beta=0.0)
        self.close(first, [0.79, -0.79])
        self.close([a for row in second for a in row], [0.70, 0.0])

    def test_the_luck_of_both_rounds_is_removed(self):
        d1, d2 = [0.3, -0.2], [[0.3, -0.2], [-0.2, 0.3]]
        first, second = PC.plan_credits(self.final, self.stop, d1, d2, beta=0.5)
        ya = 0.45 - 0.5 * (0.3 + 0.05)                      # the second round enters by its mean over the continuations
        yb = 0.055 - 0.5 * (-0.2 + 0.05)
        self.close(first, [ya - yb, yb - ya])
        gap = (0.80 - 0.5 * 0.3) - (0.10 + 0.5 * 0.2)       # the first round's luck is the same on both sides: not needed
        self.close(second[0], [gap, -gap])
        self.assertEqual(PC.first_round_parts(self.final, self.stop, d1, d2)[0], [0.45, 0.055])
        self.assertEqual(PC.first_round_parts(self.final, self.stop, d1, d2, "stop"), (self.stop, d1))

    def test_the_two_credits_give_an_unbiased_gradient_of_the_final_score(self):
        # Every outcome of a small problem is enumerated. First round: plan a in {0, 1}, the Workers succeed (o = 1) or not.
        # Second round: DONE (c = 0) or plan c in {1, 2}, whose Workers succeed (e = 1) or not. G = 2 plans, B = 2
        # continuations, and reading differences whose mean is 0 for every plan in every state.
        G, B, beta = 2, 2, 0.6
        rng = random.Random(5)
        phi1 = [0.3, -0.4]
        phi2 = {(a, o): [rng.gauss(0, 1) for _ in range(3)] for a in (0, 1) for o in (0, 1)}
        p1 = [0.3, 0.8]                                                                     # success of plan a
        p2 = {(a, o, c): rng.uniform(0.1, 0.9) for a, o in phi2 for c in (1, 2)}
        stop = {(a, o): rng.uniform(0.0, 0.3) for a, o in phi2}
        final = {(a, o, c, e): rng.uniform(0.0, 1.0) for a, o, c in p2 for e in (0, 1)}
        final.update({(a, o, 0, 0): stop[a, o] for a, o in phi2})
        d1 = {(a, o): (0.4 + a) * (o - p1[a]) for a, o in phi2}
        d2 = {(a, o, c, e): 0.5 * c * (e - p2[a, o, c]) for a, o, c in p2 for e in (0, 1)}
        d2.update({(a, o, 0, 0): 0.0 for a, o in phi2})

        def softmax(v):
            z = [math.exp(x) for x in v]
            return [x / sum(z) for x in z]

        def second_round(p2nd, a, o):
            for c in range(3):
                for e, pe in ([(0, 1.0)] if c == 0 else [(0, 1 - p2[a, o, c]), (1, p2[a, o, c])]):
                    yield c, e, p2nd[c] * pe

        def objective(first, second):
            pi1 = softmax(first)
            return sum(pi1[a] * (p1[a] if o else 1 - p1[a]) * p * final[a, o, c, e]
                       for a, o in second for c, e, p in second_round(softmax(second[a, o]), a, o))

        keys = [("first", i) for i in range(2)] + [(state, i) for state in phi2 for i in range(3)]
        exact = {}
        for key in keys:                                    # the true gradient, by central differences
            value = []
            for step in (1e-5, -1e-5):
                first, second = list(phi1), {k: list(v) for k, v in phi2.items()}
                (first if key[0] == "first" else second[key[0]])[key[1]] += step
                value.append(objective(first, second))
            exact[key] = (value[0] - value[1]) / 2e-5

        pi1, pi2 = softmax(phi1), {k: softmax(v) for k, v in phi2.items()}
        starts = [(a, o, pi1[a] * (p1[a] if o else 1 - p1[a])) for a in (0, 1) for o in (0, 1)]
        families = []                                       # one first-round plan with its two continuations
        for a, o, p in starts:
            for x in second_round(pi2[a, o], a, o):
                for y in second_round(pi2[a, o], a, o):
                    families.append((a, o, (x[:2], y[:2]), p * x[2] * y[2]))
        self.assertAlmostEqual(sum(f[-1] for f in families), 1.0)
        mean = {key: 0.0 for key in keys}
        for f in families:
            for g in families:
                group, prob = (f, g), f[-1] * g[-1]
                first, second = PC.plan_credits([[final[(a, o) + x] for x in xs] for a, o, xs, _ in group],
                                                [stop[a, o] for a, o, _, _ in group], [d1[a, o] for a, o, _, _ in group],
                                                [[d2[(a, o) + x] for x in xs] for a, o, xs, _ in group], beta)
                for (a, o, xs, _), a1, a2 in zip(group, first, second):
                    for i in range(2):                      # d log softmax / d logit = indicator - probability
                        mean["first", i] += prob * a1 * ((i == a) - pi1[i]) / G
                    for (c, _), credit in zip(xs, a2):
                        for i in range(3):
                            mean[(a, o), i] += prob * credit * ((i == c) - pi2[a, o][i]) / (G * B)
        for key in keys:
            self.assertAlmostEqual(mean[key], exact[key], places=7)


if __name__ == "__main__":
    unittest.main()
