"""Many processes, as on many GPUs, on CPU with tiny models (about a minute):

    python -m unittest tests.test_crew_torch -v

What a crew computes must be what one process computes with all the work: the update of all parameters, the scores, the readings and
greedy replies. Then the whole training, killed and resumed.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import torch
    import transformers  # noqa: F401

    from tests import test_train_torch as TT
    HAVE = TT.HAVE
except Exception:  # noqa: BLE001
    HAVE = False


def crew(n: int, *args) -> str:
    """Run this file in n processes that know each other; -> what they printed."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(n), OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    logs = [tempfile.TemporaryFile("w+") for _ in range(n)]
    running = [subprocess.Popen([sys.executable, __file__, *map(str, args)], cwd=str(ROOT), env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
                                stdout=log, stderr=subprocess.STDOUT) for r, log in enumerate(logs)]
    end = time.time() + 100
    while any(p.poll() is None for p in running) and not any(p.poll() for p in running) and time.time() < end:
        time.sleep(0.1)
    failed = [r for r, p in enumerate(running) if p.poll() != 0]
    for p in running:                       # the others would wait for the one that failed
        p.kill()
        p.wait()
    out = []
    for log in logs:
        log.seek(0)
        out.append(log.read())
        log.close()
    if failed:
        raise RuntimeError("\n".join("process {}: {}".format(r, out[r][-3000:]) for r in failed))
    return "".join(out)


def samples(role, seed=0):
    from rolemas.plan_format import Form
    from rolemas.sequences import Read, Sample

    g = torch.Generator().manual_seed(seed)
    draw = lambda n: torch.randint(5, 30, (n,), generator=g).tolist()  # noqa: E731
    out = []
    for i in range(7):
        ids = draw(12 + 3 * i)
        reads = [] if role == "planner" else [Read(5, draw(3), 0.3), Read(9, draw(2), -0.5)]
        out.append(Sample(role, ids, [(3, 6, 1.0 - 0.4 * i), (8, 11, -0.7)], reads))
    if role == "planner":                                       # plans, with the format they were written in
        tok = TT.tokenizer()
        for i, text in enumerate(("1. find birth year of nolan\n2. search films by varda", "MORE\n1. search films by nolan", "DONE")):
            ids, plan = draw(9), tok.encode(text) + [tok.eos_token_id]
            out.append(Sample(role, ids + plan, [(9, 9 + len(plan), 0.5 - i)], forms={9: Form(i > 0, 4, 99, i > 0)}))
    return out


ARGS = dict(lr=1e-2, top_k=0, train_tokens=60, seed=0)
HOW = dict(epochs=2, value_coef=0.5, max_grad_norm=0.2)


def job(d, what):
    """One process of a crew."""
    from rolemas.crew import Crew, Member
    from rolemas.plan_format import Form
    from rolemas.policy import Policy
    from rolemas.sequences import Conversation

    d, c = Path(d), Crew("cpu")
    for role, name in (("planner", "swarm"), ("worker", "base")):
        p = Member(Policy(str(d / name), device="cpu", crew=c, holder=c.rank in c.holds[role], **ARGS), c, role)
        if what == "continue":
            p.load(str(d / "state" / role))
            p.update(samples(role, 1), **HOW)
            p.save(str(d / "crew2" / role))
            continue
        before = p.logprob(["nolan was born", "films by varda", "in 1970"], ["1970", "in 1928", "films"], [0, 1, 0])
        stats = p.update(samples(role), **HOW)
        (d / "state" / role).mkdir(parents=True, exist_ok=True)
        p.save(str(d / "state" / role), with_master=True)
        p.save(str(d / "crew1" / role))
        chats = [Conversation(p.encode(t)) for t in ("nolan was born", "films by varda", "in 1970 and", "search 1.", "find birth")]
        turns = lambda done: ["films"if len(x.replies) < 2 else None for _, x in done]  # noqa: E731
        p.converse(chats, turns, 5, True)
        after = p.logprob(["nolan was born", "films by varda", "in 1970"], ["1970", "in 1928", "films"], [0, 1, 0])
        found = [before, after, p.read(samples("worker")), [x.ids for x in chats], [list(x.replies) for x in chats], stats]
        c.check_same(found)
        forms = [Form(False, 4, 20), Form(True, 2, 20), Form(True, 4, 20, True)] * 2           # plans that are drawn: every process knows all
        plans = [Conversation(p.encode("find birth"), form=form) for form in forms]
        p.converse(plans, lambda done: [None] * len(done), 20)
        c.check_same([[x.ids, x.replies, [r.end for r in x.replies]] for x in plans])
        assert all(re.match("1\\.|DONE$|MORE\n1\\.", x.replies[0]) for x in plans), [x.replies for x in plans]
        if c.first:
            (d / (role + ".json")).write_text(json.dumps(found))
    c.dist.destroy_process_group()


def train(d, out, dies):
    from unittest.mock import patch

    from rolemas import credit

    real, calls = credit.assign_credit, []

    def assign(*a, **k):
        calls.append(1)
        if len(calls) == int(dies):
            print("killed", flush=True, file=sys.__stdout__)
            os._exit(0)
        return real(*a, **k)
    if os.environ.get("STACKS"):
        import faulthandler

        faulthandler.dump_traceback_later(int(os.environ["STACKS"]), exit=True)
    test = TT.TrainTest()
    TT.TrainTest.d = Path(d)
    with patch.object(credit, "assign_credit", assign):
        print(test.train(out, "--planner-model", str(Path(d) / "swarm")), flush=True)


@unittest.skipUnless(HAVE, "torch / transformers / pyarrow not installed")
class CrewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TT.TrainTest.setUpClass()
        cls.d = TT.TrainTest.d

    @classmethod
    def tearDownClass(cls):
        TT.TrainTest.tearDownClass()

    def weights(self, path):
        from rolemas.shards import Checkpoint

        c = Checkpoint(str(path))
        return {k: c[k].float() for k in c.where}

    def close(self, a, b, tol=2e-5):
        self.assertEqual(a.keys(), b.keys())
        for k in a:
            self.assertLess(float((a[k] - b[k]).abs().max()), tol, k)

    def test_a_crew_computes_what_one_process_computes(self):
        from rolemas.policy import Policy
        from rolemas.sequences import Conversation

        crew(3, "job", self.d, "start")
        crew(2, "job", self.d, "continue")                      # goes on with another number of processes
        for role, name in (("planner", "swarm"), ("worker", "base")):
            before, after, readings, ids, replies, stats = json.loads((self.d / (role + ".json")).read_text())
            p = Policy(str(self.d / name), device="cpu", **ARGS)
            ask = (["nolan was born", "films by varda", "in 1970"], ["1970", "in 1928", "films"], [0, 1, 0])
            for x, y in zip(before, p.logprob(*ask)):
                self.assertAlmostEqual(x, y, places=4)
            mine = p.update(samples(role), **HOW)
            for k in ("loss_pi", "loss_v", "grad_norm", "clip_frac", "approx_kl"):
                self.assertAlmostEqual(stats[k], mine[k], places=4, msg=k)
            self.assertEqual([stats[k] for k in ("policy_steps", "value_rows", "sequences", "forward_tokens")],
                             [mine[k] for k in ("policy_steps", "value_rows", "sequences", "forward_tokens")])
            self.assertGreater(mine["grad_norm"], HOW["max_grad_norm"])         # so the clipping is tested, too
            p.save(str(self.d / "one1" / role))
            one, start = self.weights(self.d / "one1" / role), self.weights(self.d / name)
            self.close(one, self.weights(self.d / "crew1" / role))
            self.assertTrue(all(float((one[k] - start[k]).abs().max()) > 1e-3 for k in one))
            for x, y in zip(after, p.logprob(*ask)):
                self.assertAlmostEqual(x, y, places=3)
            for x, y in zip(readings, p.read(samples("worker"))):
                self.assertTrue(all(abs(a - b) < 1e-3 for a, b in zip(x, y)) and len(x) == len(y) == 2)
            chats = [Conversation(p.encode(t)) for t in ("nolan was born", "films by varda", "in 1970 and", "search 1.", "find birth")]
            p.converse(chats, lambda done: ["films" if len(x.replies) < 2 else None for _, x in done], 5, True)
            self.assertEqual((ids, replies), ([x.ids for x in chats], [list(x.replies) for x in chats]))
            p.update(samples(role, 1), **HOW)
            p.save(str(self.d / "one2" / role))
            self.close(self.weights(self.d / "one2" / role), self.weights(self.d / "crew2" / role), 1e-4)

    def test_training_and_resume(self):
        from rolemas import evaluate

        crew(3, "train", self.d, "many", 0)
        rows = TT.TrainTest.log(self, "many")
        self.assertEqual([r["update"] for r in rows], [0, 1, 2])
        for r in rows:
            self.assertFalse(any("failed" in u for u in r["update_info"].values()), r["update_info"])
            self.assertGreater(r["update_info"]["planner"]["grad_norm"], 0)
            self.assertEqual(r["credit"]["malformed"], 0)
            self.assertEqual(r["update_info"]["worker"]["sequences"], 2 * r["workers_run"])
        self.assertEqual(sorted(p.name for p in (self.d / "many").iterdir()),
                         ["config.json", "credit_state.json", "dev.jsonl", "done.json", "final_model", "log.jsonl", "samples.jsonl"])
        self.assertIn("killed", crew(3, "train", self.d, "many_cut", 3))
        self.assertFalse((self.d / "many_cut" / "done.json").exists())
        self.assertIn("resumed at update 2", crew(3, "train", self.d, "many_cut", 0))
        for role in ("planner", "worker"):
            self.close(self.weights(self.d / "many" / "final_model" / role), self.weights(self.d / "many_cut" / "final_model" / role), 1e-7)
        self.assertEqual([r["credit"]["score_mean"] for r in rows], [r["credit"]["score_mean"] for r in TT.TrainTest.log(self, "many_cut")])

        # the trained team, evaluated by one program, and by programs that divide the batches and one that collects them
        results = []
        for out, runs in (("alone", [[]]), ("shared", [["--share"], ["--share"], ["--collect"]])):
            for more in runs:
                TT.TrainTest.run_main(self, evaluate, "--bench", "jsonl", "--data", str(self.d / "train.jsonl"), "--search", "corpus",
                                      "--index", TT.TrainTest.address, "--judge", "none", "--device", "cpu", "--batch", "1", "--numbered-web-v2",
                                      "--out", str(self.d / out), "--planner-model", str(self.d / "many" / "final_model" / "planner"),
                                      "--worker-model", str(self.d / "many" / "final_model" / "worker"),
                                      "--aggregator-model", str(self.d / "base"), *more)
                self.assertEqual((self.d / out / "result.json").exists(), more != ["--share"])
            r = json.loads((self.d / out / "result.json").read_text())
            r["greedy_cost"].pop("seconds")
            results.append(r)
        self.assertEqual(*results)


if __name__ == "__main__":
    if sys.argv[1:2] == ["job"]:
        job(*sys.argv[2:])
    elif sys.argv[1:2] == ["train"]:
        train(*sys.argv[2:])
    else:
        unittest.main()
