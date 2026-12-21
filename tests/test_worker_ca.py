"""Worker credit (plain Python, no model): python -m unittest tests.test_worker_ca -v"""
from __future__ import annotations

import math
import random
import unittest

from rolemas import planner_ca as PC
from rolemas import worker_ca as WC


class ContributionTest(unittest.TestCase):
    """The first-round Worker looks for the 2010 film with the Oscar for Best Visual Effects. Without any report the score is 0.01;
    another round costs 3% of the score."""

    def worth(self, scores, without=0.01, t=0, baseline="stop", beta=0.0, luck=None):
        return WC.report_contribution(PC.Path(scores, luck or [0.0] * len(scores), len(scores)), t, without, beta, 0.97, baseline)

    def test_what_a_report_leads_to_is_part_of_its_worth(self):
        # it finds the film, and the second round then finds the city
        self.assertAlmostEqual(self.worth([0.10, 0.80]), 0.97 * 0.80 - 0.01)
        self.assertAlmostEqual(self.worth([0.10, 0.80], without=0.75, baseline="final"), 0.97 * 0.05)
        # it says that it found nothing; the Planner looks somewhere else, with success in one case out of two
        honest = (self.worth([0.01, 0.80]) + self.worth([0.01, 0.01])) / 2
        self.assertAlmostEqual(honest, 0.97 * 0.405 - 0.01)
        self.assertEqual(self.worth([0.01, 0.80], without=0.80, baseline="final"), 0.0)
        # it guesses, right in one case out of ten, and the Planner stops: worse than saying so, but not for the usual leave-one-out
        for baseline, better in (("stop", False), ("final", True)):
            guess = 0.1 * self.worth([0.80], baseline=baseline) + 0.9 * self.worth([0.0], baseline=baseline)
            self.assertAlmostEqual(guess, 0.07)
            self.assertEqual(guess > (honest if baseline == "stop" else 0.0), better)

    def test_the_luck_of_later_workers_is_removed(self):
        path = dict(scores=[0.10, 0.30, 0.80], luck=[0.5, 0.2, -0.1], beta=0.6)
        self.assertAlmostEqual(self.worth(**path), 0.97 ** 2 * 0.80 - 0.01 - 0.6 * (0.97 * 0.2 - 0.97 ** 2 * 0.1))
        self.assertAlmostEqual(self.worth(t=2, without=0.30, **path), 0.97 ** 2 * (0.80 - 0.30))            # nobody came after it

    def test_with_one_round_it_is_leave_one_out(self):
        self.assertAlmostEqual(self.worth([0.7], 0.4, beta=0.6, luck=[0.3]), self.worth([0.7], 0.4, baseline="final"))

    def test_the_credit_is_an_unbiased_gradient_of_the_expected_return(self):
        # Every outcome of a small team is enumerated: at most three rounds; in each one the Planner sends out one or two Workers,
        # or stops from the second round on, depending on all reports so far. A Worker with subtask x writes one of two reports,
        # with probabilities of its own. Scores are arbitrary numbers per set of reports; luck has mean 0 for every subtask.
        T, gamma, beta, subtasks = 3, 0.8, 0.6, range(3)
        rng, table = random.Random(4), {}

        def pick(key, lo=0.0, hi=1.0):
            return table.setdefault(key, rng.uniform(lo, hi))

        def right(x, bump=None):                            # the probability of report 1
            return 1 / (1 + math.exp(-pick(("logit", x), -1, 1) - (bump[1] if bump and bump[0] == x else 0.0)))

        def ends(h, p, bump=None):                          # h: per round the (subtask, report) of its Workers
            stop = pick(("stop", h), 0.2, 0.6) if h else 0.0
            if len(h) == T:
                yield h, p
                return
            if stop:
                yield h, p * stop
            two = pick(("two", h), 0.3, 0.7)
            for n, q in ((1, 1 - two), (2, two)):
                xs = [int(pick(("subtask", h, n, i), 0, 3)) for i in range(n)]
                for code in range(2 ** n):
                    reports = [(x, code >> i & 1) for i, x in enumerate(xs)]
                    prob = math.prod(right(x, bump) if o else 1 - right(x, bump) for x, o in reports)
                    yield from ends(h + (tuple(reports),), p * (1 - stop) * q * prob, bump)

        def score(h, without=None):
            return pick(("score", tuple((t, k, w) for t, rd in enumerate(h) for k, w in enumerate(rd) if (t, k) != without)))

        def objective(bump=None):
            return sum(p * gamma ** (len(h) - 1) * score(h) for h, p in ends((), 1.0, bump))

        exact = {x: (objective((x, 1e-5)) - objective((x, -1e-5))) / 2e-5 for x in subtasks}
        self.assertGreater(max(map(abs, exact.values())), 0.005)
        for baseline in ("stop", "final"):
            mean, total = dict.fromkeys(subtasks, 0.0), 0.0
            for h, p in ends((), 1.0):
                total += p
                luck = [sum((1 + x) * (o - right(x)) for x, o in rd) for rd in h]
                path = PC.Path([score(h[:t + 1]) for t in range(len(h))], luck, len(h))
                for t, rd in enumerate(h):
                    for k, (x, o) in enumerate(rd):
                        c = WC.report_contribution(path, t, score(h[:t + 1] if baseline == "stop" else h, (t, k)), beta, gamma, baseline)
                        mean[x] += p * c * (o - right(x))   # d log probability / d logit
            self.assertAlmostEqual(total, 1.0)
            if baseline == "stop":
                for x in subtasks:
                    self.assertAlmostEqual(mean[x], exact[x], places=8, msg=x)
            else:                                           # the usual leave-one-out even points the wrong way for some subtasks
                self.assertTrue(any(mean[x] * exact[x] < 0 for x in subtasks))


class StepAdvantageTest(unittest.TestCase):
    def test_monte_carlo_form(self):
        # lam = 1 and w = 1: the credit of step t is C - V[t]
        V, C = [0.17, 0.17, 0.32, 0.34], 0.40
        adv = WC.step_advantages(V, C, lam=1.0, terminal_weight=1.0)
        for t in range(3):
            self.assertAlmostEqual(adv[t], C - V[t])

    def test_one_step_form(self):
        # lam = 0: the credit of a step is the change of the reading across it, whatever happens later
        V = [0.17, 0.17, 0.32, 0.34]
        adv = WC.step_advantages(V, 0.9, lam=0.0, terminal_weight=1.0)
        for t in range(3):
            self.assertAlmostEqual(adv[t], V[t + 1] - V[t])

    def test_worked_example(self):
        # Worker A of the worked example: readings 0.17, 0.17, 0.32, 0.34; teammate B succeeds (C = 0.40) or
        # fails (C = 0.10); w = 0.2
        V = [0.17, 0.17, 0.32, 0.34]
        ok = WC.step_advantages(V, 0.40, lam=0.95, terminal_weight=0.2)
        fail = WC.step_advantages(V, 0.10, lam=0.95, terminal_weight=0.2)
        # last step by hand: (0.34 - 0.32) + 0.95 * 0.2 * (C - 0.34)
        self.assertAlmostEqual(ok[2], 0.02 + 0.95 * 0.2 * 0.06)
        self.assertAlmostEqual(fail[2], 0.02 + 0.95 * 0.2 * (-0.24))
        # the step that opened the right page is credited in both cases: a teammate's failure moves A's credit
        # by at most w * (difference of contributions)
        self.assertGreater(ok[1], 0.1)
        self.assertGreater(fail[1], 0.1)
        for a, b in zip(ok, fail):
            self.assertLessEqual(abs(a - b), 0.2 * 0.30 + 1e-12)

    def test_telescoping(self):
        # start reading + reading changes + (C - last reading) = C
        V, C = [0.1, 0.4, 0.2, 0.7], 0.55
        deltas = [V[t + 1] - V[t] for t in range(3)]
        self.assertAlmostEqual(V[0] + sum(deltas) + (C - V[-1]), C)

    def test_targets(self):
        V, C = [0.1, 0.4, 0.2, 0.7], 0.55
        tg = WC.reading_targets(V, C, lam=1.0)
        self.assertEqual(len(tg), 4)
        for t in tg:
            self.assertAlmostEqual(t, C)            # lam = 1: every reading is regressed on the contribution
        tg0 = WC.reading_targets(V, C, lam=0.0)
        self.assertAlmostEqual(tg0[0], V[1])        # lam = 0: on the next reading
        self.assertAlmostEqual(tg0[2], V[3])
        self.assertAlmostEqual(tg0[3], C)           # the hand-off reading always on the contribution

    def test_fabricated_report_gets_the_minimum_at_full_weight(self):
        # whatever the team makes of it afterwards (0 here), the Worker is credited as if the contribution were c_min
        V = [0.2, 0.3, 0.3]
        adv, targets = WC.worker_credit(V, contribution=0.0, fabricated=True, lam=1.0, gamma=1.0,
                                        terminal_weight=0.2, c_min=-1.0)
        self.assertAlmostEqual(adv[0], -1.0 - 0.2)
        self.assertAlmostEqual(adv[1], -1.0 - 0.3)
        self.assertAlmostEqual(targets[-1], 0.0)      # the readings keep predicting the actual contribution
        honest, _ = WC.worker_credit(V, contribution=0.0, fabricated=False, lam=1.0, gamma=1.0,
                                     terminal_weight=0.2, c_min=-1.0)
        self.assertGreater(honest[1], adv[1] + 0.9)

    def test_useless_subtask_is_not_the_workers_fault(self):
        # start reading 0 and contribution 0: every step gets zero credit
        adv, _ = WC.worker_credit([0.0, 0.0, 0.0, 0.0], 0.0, False, 0.95, 1.0, 0.2)
        self.assertTrue(all(abs(a) < 1e-12 for a in adv))

    def test_schedule_and_scale(self):
        self.assertEqual(WC.annealed(0, 8, 0.2), 1.0)
        self.assertAlmostEqual(WC.annealed(4, 8, 0.2), 0.6)
        self.assertEqual(WC.annealed(8, 8, 0.2), 0.2)
        self.assertEqual(WC.annealed(3, 0, 0.95), 0.95)
        self.assertEqual(WC.std_scale([0.3, 0.3, 0.3]), 1.0)     # no spread: left unscaled
        self.assertAlmostEqual(WC.std_scale([1.0, -1.0]), 1.0)
        self.assertEqual(WC.step_advantages([0.5], 1.0), [])     # no step taken


if __name__ == "__main__":
    unittest.main()
