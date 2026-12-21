"""Planner credit (plain Python, no model): python -m unittest tests.test_planner_ca -v"""
from __future__ import annotations

import itertools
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

    @staticmethod
    def example(luck=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), split=1):
        """luck: per plan, of round 1 and of round 2 in both halves"""
        return [PC.Root([PC.Path([stop, end], [d[0], d[1 + b]], 2) for b, end in enumerate(ends)], split)
                for stop, ends, d in ((0.10, (0.80, 0.10), luck[0]), (0.01, (0.01, 0.10), luck[1]))]

    def credits(self, roots, beta=0.0, gamma=1.0, target="final"):
        """root -> {(path, decision): (credit, weight)}"""
        return [{(c.path, c.decision): (c.value, c.weight) for c in found} for found in PC.plan_credits(roots, beta, gamma, target)]

    def close(self, got, want):
        self.assertEqual(sorted(got), sorted(want))
        for key in want:
            for x, y in zip(got[key], want[key]):
                self.assertAlmostEqual(x, y, msg=key)

    def test_each_round_is_compared_within_its_own_state(self):
        a, b = self.credits(self.example())
        # what comes of finding the film is part of the first plan's return; the second plans differ from each other only
        self.close(a, {(0, 0): (0.395, 1.0), (0, 1): (0.70, 0.5), (1, 1): (-0.70, 0.5)})
        self.close(b, {(0, 0): (-0.395, 1.0), (0, 1): (-0.09, 0.5), (1, 1): (0.09, 0.5)})       # a good answer to a bad start still counts

    def test_the_myopic_ablation_hardly_pays_for_groundwork(self):
        a, _ = self.credits(self.example(), target="stop")
        self.close(a, {(0, 0): (0.09, 1.0), (0, 1): (0.70, 0.5), (1, 1): (-0.70, 0.5)})

    def test_without_a_split_a_round_is_compared_with_stopping_before_it(self):
        roots = [PC.Root([PC.Path([0.10, 0.80], [0.0, 0.0], 3)]), PC.Root([PC.Path([0.01], [0.0], 2)])]
        a, b = self.credits(roots)
        self.close(a, {(0, 0): (0.79, 1.0), (0, 1): (0.70, 1.0), (0, 2): (0.0, 1.0)})           # the last decision was DONE
        self.close(b, {(0, 0): (-0.79, 1.0), (0, 1): (0.0, 1.0)})

    def test_a_long_trajectory(self):
        # rounds 1 and 2 are shared, the third decision is taken twice: one half stops, the other one goes on for two rounds
        root = PC.Root([PC.Path([0.1, 0.2], [0.0, 0.0], 3), PC.Path([0.1, 0.2, 0.2, 0.6], [0.0] * 4, 5)], split=2)
        other = PC.Root([PC.Path([0.3], [0.0], 2)])
        g = 0.9
        stop, on = g * 0.2, g ** 3 * 0.6
        a, _ = self.credits([root, other], gamma=g)
        self.close(a, {(0, 0): ((stop + on) / 2 - 0.3, 1.0),    # against the other root
                       (0, 1): ((stop + on) / 2 - 0.1, 1.0),    # before the split: both halves, against stopping after round 1
                       (0, 2): (stop - on, 0.5), (1, 2): (on - stop, 0.5),                      # DONE against going on
                       (1, 3): (on - g ** 2 * 0.2, 0.5),        # round 3 had found nothing: stopping there is worth 0.81 * 0.2
                       (1, 4): (0.0, 0.5)})                     # DONE

    def test_a_further_round_has_to_raise_the_score_by_its_share(self):
        for before, after, worth in ((0.40, 0.41, False), (0.40, 0.45, True), (0.02, 0.03, True)):
            a, _ = self.credits([PC.Root([PC.Path([before, after], [0.0, 0.0], 3)]), PC.Root([PC.Path([0.0], [0.0], 2)])], gamma=0.97)
            self.assertEqual(a[0, 1][0] > 0, worth)

    def test_the_luck_of_every_round_is_removed(self):
        luck = ((0.3, 0.3, -0.2), (-0.2, -0.2, 0.3))
        roots, g, beta = self.example(luck), 0.9, 0.5
        a, _ = self.credits(roots, beta=beta, gamma=g)
        ya = g * 0.45 - beta * (0.3 + g * 0.05)             # the second round enters by the mean over both halves
        yb = g * 0.055 - beta * (-0.2 + g * 0.05)
        gap = g * ((0.80 - beta * 0.3) - (0.10 + beta * 0.2))       # the first round's luck is the same on both sides
        self.close(a, {(0, 0): (ya - yb, 1.0), (0, 1): (gap, 0.5), (1, 1): (-gap, 0.5)})
        score, d = PC.first_round_parts(roots[0], g)
        self.assertAlmostEqual(score, g * 0.45)
        self.assertAlmostEqual(d, 0.3 + g * 0.05)
        self.assertEqual(PC.first_round_parts(roots[0], g, "stop"), (0.10, 0.3))

    def test_the_credits_give_an_unbiased_gradient_of_the_expected_return(self):
        # Every outcome of a small problem is enumerated: at most three rounds; in each one the Planner picks plan 1 or 2, or DONE
        # from the second round on; the Workers of the round then succeed or not. Scores are arbitrary numbers per history,
        # luck has mean 0 for every plan in every state, and the Planner's choices depend on everything that has happened.
        T, gamma, beta = 3, 0.8, 0.6
        rng, table = random.Random(3), {}

        def pick(key, lo, hi):
            return table.setdefault(key, rng.uniform(lo, hi))

        def options(h):
            return (1, 2) if not h else (0, 1, 2)

        def policy(h, bump=None):
            z = {a: math.exp(pick(("logit", h, a), -1, 1) + (bump[1] if bump and bump[0] == (h, a) else 0.0)) for a in options(h)}
            return {a: x / sum(z.values()) for a, x in z.items()}

        def success(h, a):
            return pick(("success", h, a), 0.2, 0.8)

        def outcomes(h, a):
            return [(h + ((a, 0),), 1 - success(h, a)), (h + ((a, 1),), success(h, a))]

        def path(end):
            h, done = end
            scores = [pick(("score", h[:t + 1]), 0, 1) for t in range(len(h))]
            luck = [(1 + a) * (o - success(h[:t], a)) for t, (a, o) in enumerate(h)]
            return PC.Path(scores, luck, len(h) + done)

        def go_on(h, bump=None):                            # every end that can be reached from history h
            if len(h) == T:
                yield (h, False), 1.0
                return
            for a, p in policy(h, bump).items():
                if a == 0:
                    yield (h, True), p
                else:
                    for nxt, q in outcomes(h, a):
                        for end, r in go_on(nxt, bump):
                            yield end, p * q * r

        def roots(h, p, coin):                              # every way a root can go: its ends, where it was split, probability
            if len(h) == T:
                yield [(h, False)], None, p
                return
            split = 0.0 if not h or coin == 0 else 1.0 if len(h) == T - 1 else coin
            for a, q in policy(h).items() if split < 1 else ():
                if a == 0:
                    yield [(h, True)], None, p * (1 - split) * q
                else:
                    for nxt, r in outcomes(h, a):
                        yield from roots(nxt, p * (1 - split) * q * r, coin)
            if split:
                ends = list(go_on(h))
                for x, q in ends:
                    for y, r in ends:
                        yield [x, y], len(h), p * split * q * r

        def objective(bump=None):
            return sum(p * path(end).discounted(gamma)[0] for end, p in go_on((), bump))
        states = [h for n in range(T) for h in itertools.product(itertools.product((1, 2), (0, 1)), repeat=n)]
        exact = {(h, a): (objective(((h, a), 1e-5)) - objective(((h, a), -1e-5))) / 2e-5 for h in states for a in options(h)}
        self.assertGreater(max(map(abs, exact.values())), 0.01)
        for coin in (0.0, 0.5, 1.0):
            mean, total = dict.fromkeys(exact, 0.0), 0.0
            for ends, split, p in roots((), 1.0, coin):
                total += p
                # the other roots of the question do not depend on this one: any constant can stand for them
                root, other = PC.Root([path(e) for e in ends], split), PC.Root([PC.Path([0.4], [0.0], 2)])
                for c in PC.plan_credits([root, other], beta, gamma)[0]:
                    h, done = ends[c.path]
                    before, chosen = h[:c.decision], h[c.decision][0] if c.decision < len(h) else 0
                    pi = policy(before)
                    for a in pi:                            # d log softmax / d logit = indicator - probability
                        mean[before, a] += p * c.weight * c.value * ((a == chosen) - pi[a])
            self.assertAlmostEqual(total, 1.0)
            for key in exact:
                self.assertAlmostEqual(mean[key], exact[key], places=8, msg=(coin, key))


if __name__ == "__main__":
    unittest.main()
