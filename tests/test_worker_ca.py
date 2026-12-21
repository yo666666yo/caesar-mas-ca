"""Worker credit (plain Python, no model): python -m unittest tests.test_worker_ca -v"""
from __future__ import annotations

import unittest

from rolemas import worker_ca as WC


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
        # the report is discarded, so its actual contribution is 0; the Worker is credited as if it were c_min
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
