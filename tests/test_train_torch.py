"""Training and evaluation end to end on CPU with tiny randomly initialised Qwen3 models (about 20 seconds, no download): the
Planner and the Workers start from different models and the Aggregator is a frozen copy of the second one, as in the real run.

    python -m unittest tests.test_train_torch -v

The models are far too small to write plans, so generate() returns scripted replies with the tokens these replies have.
Everything else is real: BM25 search, two rounds, team score, readings, both updates, saving, resuming and evaluation.
Skipped when torch, transformers, bm25s or pyarrow is not installed.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import bm25s  # noqa: F401
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tokenizers  # noqa: F401
    import torch
    import transformers  # noqa: F401
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

PEOPLE = {"nolan": "1970", "villeneuve": "1967", "gerwig": "1983", "kurosawa": "1910", "varda": "1928", "leone": "1929"}
DOCS = [("d{}".format(i), "{0} was born in {1} and {0} directed many films".format(n, y))
        for i, (n, y) in enumerate(PEOPLE.items())]
SPECIALS = ["<pad>", "<|im_end|>", "<unk>", "<|box_start|>", "<|box_end|>", "<|system|>", "<|user|>", "<|assistant|>"]


def tiny_qwen(directory: str, seed: int) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    words = sorted({w for _, t in DOCS for w in t.split()} | set("1. 2. 3. 4. find birth year of search films by DONE (uses report 1)".split())
                   | {"<answer>{}</answer>".format(y) for y in PEOPLE.values()} | {"<report>", "</report>", "Evidence:"})
    tk = Tokenizer(WordLevel({w: i for i, w in enumerate(SPECIALS + words)}, unk_token="<unk>"))
    tk.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<|im_end|>", unk_token="<unk>",
                                  additional_special_tokens=SPECIALS[3:])
    tok.chat_template = ("{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} {% endfor %}"
                         "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    tok.save_pretrained(directory)
    torch.manual_seed(seed)
    Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, head_dim=8, eos_token_id=1, pad_token_id=0,
                                 tie_word_embeddings=True)).save_pretrained(directory)


def scripted(policy, prompts, max_new, greedy=False):
    """Replies in the format the prompts ask for; what a plan says depends only on torch's seed."""
    from rolepo.generation import Generated

    out = []
    for p in prompts:
        if "You lead a research team" in p:
            names = [n for n in PEOPLE if n in re.search(r"Question:\s*([^<]*)", p).group(1)]
            pool = ["find birth year of {}".format(n) for n in names] + ["search films by {}".format(names[0])]
            order = [0, 1, 2] if greedy else torch.randperm(3).tolist()
            if "The first round is over." in p:             # DONE, or one more look that continues report 1
                text = "1. {} (uses report 1)".format(pool[order[0]]) if greedy or torch.rand(1) < 0.7 else "DONE"
            else:
                lines = [pool[i] for i in order][:2 if greedy else int(torch.randint(1, 4, (1,)))]
                text = "\n".join("{}. {}".format(i + 1, s) for i, s in enumerate(lines))
        elif "You write the team's final answer" in p:
            text = "<answer>1970</answer>"
        elif "Search results:" not in p:
            text = "<search>{}</search>".format(re.search(r"Your subtask:\n(.*)", p).group(1).split("<|")[0].strip())
        else:
            docid, passage = re.search(r"Search results:\n\[(\w+)\][^\n]*\n([^\n]+)", p).groups()
            text = '<report>\nFinding: see the quote.\nEvidence: "{}" [{}]\n</report>'.format(
                " ".join(passage.split()[:5]), docid)
        out.append(Generated(text, policy.completion_ids(text), True))
    return out


@unittest.skipUnless(HAVE, "torch / transformers / bm25s / pyarrow not installed")
class TrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rolepo.tools import build_bm25

        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.d = Path(cls.tmp.name)
        tiny_qwen(str(d / "wideseek"), seed=1)
        tiny_qwen(str(d / "base"), seed=2)
        (d / "corpus").mkdir()
        pq.write_table(pa.table({"docid": [i for i, _ in DOCS], "text": [t for _, t in DOCS]}), d / "corpus" / "0.parquet")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_bm25(str(d / "corpus"), str(d / "index"))
        names = list(PEOPLE)
        for split, pairs in (("train", [(0, 1), (2, 3), (4, 5), (1, 2)]), ("dev", [(3, 4)])):
            with open(d / (split + ".jsonl"), "w") as f:
                for i, (a, b) in enumerate(pairs):
                    f.write(json.dumps({"qid": "{}{}".format(split, i), "answer": PEOPLE[names[a]], "question":
                                        "when were {} and {} born".format(names[a], names[b])}) + "\n")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_main(self, module, *args):
        from rolepo.policy import Policy

        out = io.StringIO()
        with patch.object(Policy, "generate", scripted), patch.object(sys, "argv", [module.__name__, *args]), \
                contextlib.redirect_stdout(out):
            module.main()
        return out.getvalue()

    def train(self, out, *more, updates=3):
        from rolepo import train

        args = ["--worker-model", str(self.d / "base"), "--out", str(self.d / out), "--seed", "1", "--device", "cpu",
                "--train-kind", "jsonl", "--train-data", str(self.d / "train.jsonl"), "--dev-data", str(self.d / "dev.jsonl"),
                "--search", "bm25", "--index", str(self.d / "index")]
        settings = dict(updates=updates, questions_per_update=2, plans_per_question=3, branches=2, top_k=0, warmup_updates=0,
                        beta_warmup=1, drift_min_count=4, save_every=1, gen_tokens=20000, lr=1e-3)
        for k, v in settings.items():
            args += ["--set", "{}={}".format(k, v)]
        return self.run_main(train, *args, *more)

    def weights(self, *parts):
        from safetensors.torch import load_file

        return load_file(str(self.d.joinpath(*parts) / "model.safetensors"))

    def same(self, a, b):
        return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

    def log(self, out):
        return [json.loads(l) for l in (self.d / out / "log.jsonl").read_text().splitlines()]

    def test_two_rounds_resume_and_evaluation(self):
        from rolepo import credit, evaluate

        two = ["--planner-model", str(self.d / "wideseek")]
        self.train("full", *two)
        rows = self.log("full")
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertEqual(sorted(r["update_info"]), ["planner", "worker"])
            for u in r["update_info"].values():
                self.assertNotIn("failed", u)
                self.assertGreater(u["grad_norm"], 0)
            self.assertEqual(r["update_info"]["planner"]["policy_steps"] > 0, True)
            self.assertEqual(r["update_info"]["planner"]["value_rows"], 0)        # the readings belong to the Workers
            self.assertGreater(r["update_info"]["worker"]["value_rows"], 0)
            self.assertEqual((r["credit"]["planner_samples"], r["credit"]["second_round"]["malformed"]), (2 * (3 + 3 * 2), 0.0))
            self.assertTrue(all(r["gen_tokens"][role] > 0 for role in ("planner", "worker", "aggregator")))
        self.assertGreater(max(r["credit"]["second_round"]["uses"] for r in rows), 0)
        self.assertEqual(sorted(p.name for p in (self.d / "full" / "final_model").iterdir()), ["planner", "worker"])
        samples = [json.loads(l) for l in (self.d / "full" / "samples.jsonl").read_text().splitlines()]
        self.assertEqual([(s["update"], s["branch"], len(s["rounds"])) for s in samples], [(0, 0, 2), (0, 1, 2)])
        self.assertEqual(samples[0]["rounds"][0], samples[1]["rounds"][0])          # the continuations share the first round
        # each role continues from its own model
        planner, worker = self.weights("full", "final_model", "planner"), self.weights("full", "final_model", "worker")
        self.assertFalse(self.same(planner, self.weights("wideseek")))
        self.assertFalse(self.same(worker, self.weights("base")))
        gap = lambda a, b: sum(float((a[k] - b[k]).norm()) for k in a)  # noqa: E731
        self.assertLess(gap(planner, self.weights("wideseek")), gap(planner, self.weights("base")))
        self.assertLess(gap(worker, self.weights("base")), gap(worker, self.weights("wideseek")))

        # a run that is killed during the third update and restarted ends with exactly the same models
        real, calls = credit.assign_credit, []

        def dies(*a, **k):
            calls.append(1)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return real(*a, **k)
        with patch.object(credit, "assign_credit", dies), self.assertRaises(KeyboardInterrupt):
            self.train("cut", *two)
        self.assertFalse((self.d / "cut" / "done.json").exists())
        self.assertIn("resumed at update 2", self.train("cut", *two))
        self.assertTrue(self.same(planner, self.weights("cut", "final_model", "planner")))
        self.assertTrue(self.same(worker, self.weights("cut", "final_model", "worker")))
        self.assertEqual([r["credit"]["score_mean"] for r in rows], [r["credit"]["score_mean"] for r in self.log("cut")])

        # the trained team, and the team with only the Planner replaced
        for name, worker_dir in (("ours", self.d / "full" / "final_model" / "worker"), ("planner_only", self.d / "base")):
            self.run_main(evaluate, "--bench", "jsonl", "--data", str(self.d / "dev.jsonl"), "--search", "bm25", "--index",
                          str(self.d / "index"), "--judge", "none", "--device", "cpu", "--out", str(self.d / name),
                          "--planner-model", str(self.d / "full" / "final_model" / "planner"), "--worker-model", str(worker_dir),
                          "--aggregator-model", str(self.d / "base"))
            r = json.loads((self.d / name / "result.json").read_text())
            self.assertEqual((r["n_questions"], r["greedy_cost"]["reports"]["verified"]), (1, 3))      # 2 Workers, then 1
            self.assertEqual(r["greedy_second_round"], {"sent_out": 1.0, "malformed": 0.0, "wrong_to_right": 0, "right_to_wrong": 0})
            self.assertEqual(r["greedy_first_round_accuracy"], r["greedy_accuracy"])

    def test_the_score_comes_from_the_frozen_aggregator(self):
        from rolepo.policy import Policy

        with patch.object(Policy, "update", autospec=True, side_effect=Policy.update) as update:
            self.train("same", "--planner-model", str(self.d / "wideseek"), updates=2)
        self.assertEqual(len({id(c.args[0]) for c in update.call_args_list}), 2)          # Planner and Workers, nothing else
        self.train("other", "--planner-model", str(self.d / "wideseek"), "--aggregator-model", str(self.d / "wideseek"), updates=1)
        same, other = self.log("same")[0]["credit"], self.log("other")[0]["credit"]
        self.assertEqual(same["lines_mean"], other["lines_mean"])                      # the same rollouts ...
        self.assertNotAlmostEqual(same["score_mean"], other["score_mean"], places=6)   # ... scored by another Aggregator

    def test_single_round(self):
        self.train("one", "--planner-model", str(self.d / "wideseek"), "--set", "rounds=1", "--set", "branches=1", updates=1)
        row = self.log("one")[0]["credit"]
        self.assertEqual((row["planner_samples"], len(row["lines_mean"])), (2 * 3, 1))
        self.assertNotIn("second_round", row)

    def test_the_planner_model_must_be_named(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.train("none")


if __name__ == "__main__":
    unittest.main()
