"""Training and evaluation end to end on CPU with tiny randomly initialised Qwen3 models (about 20 seconds, no download): the
Planner and the Workers start from different models and the Aggregator is a frozen copy of the second one, as in the real run.

    python -m unittest tests.test_train_torch -v

The models are far too small to write plans, so converse() returns scripted replies with the tokens these replies have (the real
one is tested in test_policy_torch.py), and the search engine compares words instead of vectors (that is tested in test_corpus.py).
Everything else is real: the service of the search engine, several rounds, splits, team score, readings, both updates, saving,
resuming and evaluation. Skipped when torch, transformers or pyarrow is not installed.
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
    import pyarrow  # noqa: F401
    import tokenizers  # noqa: F401
    import torch
    import transformers  # noqa: F401
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

PEOPLE = {"nolan": "1970", "villeneuve": "1967", "gerwig": "1983", "kurosawa": "1910", "varda": "1928", "leone": "1929"}
DOCS = [("d{}".format(i), "{0} was born in {1} and {0} directed many films".format(n, y))
        for i, (n, y) in enumerate(PEOPLE.items())]
TAGS = ["<search>nolan</search>", "<search>gerwig</search>", "<open>d0</open>"]
SPECIALS = ["<pad>", "<|im_end|>", "<unk>", "<|box_start|>", "<|box_end|>", "<|system|>", "<|user|>", "<|assistant|>"]


def tiny_qwen(directory: str, seed: int, experts: bool = False) -> None:
    """experts: a mixture-of-experts model like SearchSwarm-30B-A3B."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    words = sorted({w for _, t in DOCS for w in t.split()} | set("1. 2. 3. 4. find birth year of search films by DONE (uses report 1.1)".split())
                   | {"<answer>{}</answer>".format(y) for y in PEOPLE.values()} | {"<report>", "</report>", "Evidence:", *TAGS})
    tk = Tokenizer(WordLevel({w: i for i, w in enumerate(SPECIALS + words)}, unk_token="<unk>"))
    tk.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<|im_end|>", unk_token="<unk>",
                                  additional_special_tokens=SPECIALS[3:])
    tok.chat_template = ("{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} <|im_end|> {% endfor %}"
                         "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    tok.save_pretrained(directory)
    torch.manual_seed(seed)
    shape = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, head_dim=8, eos_token_id=1, pad_token_id=0)
    if experts:
        model = Qwen3MoeForCausalLM(Qwen3MoeConfig(num_experts=4, num_experts_per_tok=2, norm_topk_prob=True, moe_intermediate_size=32,
                                                   tie_word_embeddings=False, **shape))
    else:
        model = Qwen3ForCausalLM(Qwen3Config(tie_word_embeddings=True, **shape))
    model.save_pretrained(directory)


def reply(p, greedy):
    """A reply in the format the conversation p asks for; what a plan says depends only on torch's seed."""
    if "You lead a research team" in p:
        names = [n for n in PEOPLE if n in re.search(r"Question:\s*([^<]*)", p).group(1)]
        pool = ["find birth year of {}".format(n) for n in names] + ["search films by {}".format(names[0])]
        order = [0, 1, 2] if greedy else torch.randperm(3).tolist()
        rounds = len(re.findall(r"Round \d+ of at most", p))
        if rounds:                                      # DONE, or one more look that continues report 1.1
            go_on = rounds < 2 if greedy else torch.rand(1) < 0.7
            return "1. {} (uses report 1.1)".format(pool[order[0]]) if go_on else "DONE"
        lines = [pool[i] for i in order][:2 if greedy else int(torch.randint(1, 4, (1,)))]
        return "\n".join("{}. {}".format(i + 1, s) for i, s in enumerate(lines))
    if "You write the team's final answer" in p:
        return "<answer>1970</answer>"
    calls = p.count("Search results:")
    if calls == 0 or not greedy and calls < 4 and torch.rand(1) < 0.5:          # one search or several
        return "<search>{}</search>".format(re.search(r"Your subtask:\n(.*)", p).group(1).split("<|")[0].strip())
    docid, passage = re.search(r"Search results:\n\[([^\]]+)\][^\n]*\n([^\n]+)", p).groups()
    return '<report>\nFinding: see the quote.\nEvidence: "{}" [{}]\n</report>'.format(" ".join(passage.split()[:5]), docid)


def scripted(policy, chats, act, max_new, greedy=False):
    from rolemas.sequences import Reply

    active = list(range(len(chats)))
    while active:
        for i in active:
            text, ids = reply(chats[i].text, greedy), chats[i].ids
            tokens = policy.completion_ids(text)
            chats[i].replies.append(Reply(text, len(ids), len(ids) + len(tokens), True))
            ids += tokens
        messages = act([(i, chats[i]) for i in active])
        for i, m in zip(active, messages):
            if m is not None:
                chats[i].ids += policy.template.closing(chats[i].ids[-1]) + policy.template.message(m)
                chats[i].text += m
        active = [i for i, m in zip(active, messages) if m is not None]


@contextlib.contextmanager
def script():
    """Replace generation by scripted replies. They are chosen by the text of a conversation, which is kept next to its tokens: the
    tiny vocabulary does not know most words."""
    from rolemas.policy import Policy
    from rolemas.sequences import Conversation
    from rolemas.team import Role

    start, tell, fork = Role.open, Role.tell, Conversation.fork

    def start_(role, messages):
        chat = start(role, messages)
        chat.text = role.model.chat(messages)
        return chat

    def tell_(role, chat, message):
        tell(role, chat, message)
        chat.text += message

    def fork_(chat):
        other = fork(chat)
        other.text = chat.text
        return other
    with patch.object(Policy, "converse", scripted), patch.object(Role, "open", start_), patch.object(Role, "tell", tell_), \
            patch.object(Conversation, "fork", fork_):
        yield


@unittest.skipUnless(HAVE, "torch / transformers / pyarrow not installed")
class TrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rolemas.corpus import Documents
        from tests.test_corpus import Words, make_index, serve

        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.d = Path(cls.tmp.name)
        tiny_qwen(str(d / "swarm"), seed=1, experts=True)
        tiny_qwen(str(d / "base"), seed=2)
        with contextlib.redirect_stdout(io.StringIO()):
            make_index(d / "search", DOCS)
        documents = Documents(d / "search" / "index")
        cls.address, cls.engine = serve(documents, Words(documents))
        (d / "address").write_text(cls.address)                 # for other processes (test_crew_torch.py)
        names = list(PEOPLE)
        for split, pairs in (("train", [(0, 1), (2, 3), (4, 5), (1, 2)]), ("dev", [(3, 4)])):
            with open(d / (split + ".jsonl"), "w") as f:
                for i, (a, b) in enumerate(pairs):
                    f.write(json.dumps({"qid": "{}{}".format(split, i), "answer": PEOPLE[names[a]], "question":
                                        "when were {} and {} born".format(names[a], names[b])}) + "\n")

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()
        cls.engine.server_close()
        cls.tmp.cleanup()

    def run_main(self, module, *args, real=False):
        out = io.StringIO()
        with contextlib.nullcontext() if real else script(), patch.object(sys, "argv", [module.__name__, *args]), \
                contextlib.redirect_stdout(out):
            module.main()
        return out.getvalue()

    def train(self, out, *more, updates=3, real=False):
        from rolemas import train

        args = ["--worker-model", str(self.d / "base"), "--out", str(self.d / out), "--seed", "1", "--device", "cpu",
                "--train-data", str(self.d / "train.jsonl"), "--dev-data", str(self.d / "dev.jsonl"),
                "--search", "corpus", "--index", (self.d / "address").read_text()]
        settings = dict(updates=updates, questions_per_update=2, plans_per_question=3, rounds=4, top_k=0, warmup_updates=0,
                        beta_warmup=1, drift_min_count=4, save_every=1, gen_tokens=20000, lr=1e-3)
        for k, v in settings.items():
            args += ["--set", "{}={}".format(k, v)]
        return self.run_main(train, *args, *more, real=real)

    def weights(self, *parts):
        from safetensors.torch import load_file

        name = "lora.safetensors" if parts[-1] == "planner" else "model.safetensors"
        return load_file(str(self.d.joinpath(*parts) / name))

    def same(self, a, b):
        return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

    def log(self, out):
        return [json.loads(l) for l in (self.d / out / "log.jsonl").read_text().splitlines()]

    def test_several_rounds_resume_and_evaluation(self):
        from rolemas import credit, evaluate

        two = ["--planner-model", str(self.d / "swarm")]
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
            # a Worker is one sequence plus a short one for its hand-off, however many steps it took
            self.assertEqual(r["update_info"]["worker"]["sequences"], 2 * r["workers_run"])
            self.assertEqual(r["update_info"]["worker"]["skipped"], 0)
            self.assertGreater(r["credit"]["steps"]["max"], 2)
            c = r["credit"]
            self.assertEqual((c["malformed"], sum(c["ended"].values())), (0, 6 + c["split"]))           # 2 questions x 3 roots, and the splits
            self.assertGreaterEqual(c["planner_samples"], 2 * 6)                                        # every root is decided on twice at least
            self.assertLessEqual(c["rounds"]["max"], 4)
            self.assertTrue(all(r["gen_tokens"][role] > 0 for role in ("planner", "worker", "aggregator")))
        self.assertGreater(max(r["credit"]["uses"] for r in rows), 0)
        self.assertGreater(max(r["credit"]["split"] for r in rows), 0)
        self.assertGreater(max(r["credit"]["rounds"]["max"] for r in rows), 2)
        self.assertEqual(sorted(p.name for p in (self.d / "full" / "final_model").iterdir()), ["planner", "worker"])
        samples = [json.loads(l) for l in (self.d / "full" / "samples.jsonl").read_text().splitlines()]
        for s in samples:
            self.assertEqual((s["update"], len(s["scores"]), len(s["replies"])), (0, len(s["rounds"]), len(s["rounds"]) + (s["ended"] == "done")))
        if len(samples) == 2:
            self.assertEqual(samples[0]["rounds"][:samples[0]["split"]], samples[1]["rounds"][:samples[0]["split"]])
        # each role continues from its own model: the Planner with small matrices next to its weights, the Workers with their weights
        planner, worker = self.weights("full", "final_model", "planner"), self.weights("full", "final_model", "worker")
        info = json.loads((self.d / "full" / "final_model" / "planner" / "lora.json").read_text())
        self.assertEqual((Path(info["base"]).name, info["rank"]), ("swarm", 16))
        self.assertTrue(any(k.endswith("_B") and v.abs().sum() > 0 for k, v in planner.items()))
        self.assertTrue(any("mlp" in k and k.endswith("_B") and v.abs().sum() > 0 for k, v in planner.items()))
        self.assertFalse(self.same(worker, self.weights("base")))
        gap = sum(float((worker[k] - v).norm() / v.norm()) for k, v in self.weights("base").items()) / len(worker)
        self.assertLess(gap, 0.2)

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
        began = self.d / "cut" / "config.json"                  # a state of the code before the present Worker credit is not continued
        kept = began.read_text()
        began.write_text(kept.replace('"worker_baseline": "stop"', '"remove_dependents": true'))
        with self.assertRaisesRegex(SystemExit, r"\(remove_dependents, worker_baseline\) and cannot be continued"):
            self.train("cut", *two)
        began.write_text(kept)
        questions = self.d / "train.jsonl"                      # nor one that was begun with other questions
        text = questions.read_text()
        questions.write_text(text.replace("when were", "in which years were"))
        with self.assertRaisesRegex(SystemExit, r"\(training_data\) and cannot be continued"):
            self.train("cut", *two)
        questions.write_text(text)
        self.assertIn("resumed at update 2", self.train("cut", *two))
        self.assertTrue(self.same(planner, self.weights("cut", "final_model", "planner")))
        self.assertTrue(self.same(worker, self.weights("cut", "final_model", "worker")))
        self.assertEqual([r["credit"]["score_mean"] for r in rows], [r["credit"]["score_mean"] for r in self.log("cut")])

        # with one GPU the Planner and the others take turns, which changes nothing
        self.train("turns", *two, "--take-turns")
        self.assertTrue(self.same(planner, self.weights("turns", "final_model", "planner")))
        self.assertTrue(self.same(worker, self.weights("turns", "final_model", "worker")))

        # the trained team, and the team with only the Planner replaced
        for name, worker_dir, turns in (("ours", self.d / "full" / "final_model" / "worker", ["--take-turns"]), ("planner_only", self.d / "base", [])):
            self.run_main(evaluate, "--bench", "jsonl", "--data", str(self.d / "dev.jsonl"), "--search", "corpus", "--index",
                          self.address, "--judge", "none", "--device", "cpu", "--out", str(self.d / name),
                          "--planner-model", str(self.d / "full" / "final_model" / "planner"), "--worker-model", str(worker_dir),
                          "--aggregator-model", str(self.d / "base"), "--planner-base", str(self.d / "swarm"), *turns)
            r = json.loads((self.d / name / "result.json").read_text())
            self.assertEqual((r["n_questions"], r["greedy_cost"]["reports"]["verified"]), (1, 3))      # 2 Workers, then 1, then DONE
            rounds = r["greedy_rounds"]
            self.assertEqual((rounds["mean"], rounds["ended"]["done"], rounds["malformed"], rounds["wrong_to_right"]), (2.0, 1, 0, 0))
            self.assertEqual(sorted(r["greedy_accuracy_after_round"], key=int), ["1", "2", "4", "8", "20"])
            self.assertEqual(set(r["greedy_accuracy_after_round"].values()), {r["greedy_accuracy"]})

    def test_an_evaluation_on_the_web(self):
        from rolemas import evaluate, judge, tools

        def web(url, body, key, timeout):
            self.assertEqual((url, key), ("https://api.deepseek.com/v1/tools/search", "x"))
            words = set(body["query"].split())
            best = sorted(DOCS, key=lambda d: -len(words & set(d[1].split())))[:body["count"]]
            return {"results": [{"url": "https://films.org/" + i, "title": i, "summary": "", "content": "[Films](/) " + t} for i, t in best]}
        with patch.object(tools, "_post", web), patch.dict("os.environ", {"DEEPSEEK_API_KEY": "x"}), \
                patch.object(judge.LLMJudge, "_one", lambda j, prompt, again=0, keep=True: "correct: yes"):
            for out in ("web", "again"):
                self.run_main(evaluate, "--bench", "jsonl", "--data", str(self.d / "dev.jsonl"), "--search", "deepseek", "--cache",
                              str(self.d / "cache"), "--judge", "deepseek", "--device", "cpu", "--out", str(self.d / out),
                              "--planner-model", str(self.d / "swarm"), "--worker-model", str(self.d / "base"),
                              "--aggregator-model", str(self.d / "base"))
        first, second = (json.loads((self.d / out / "result.json").read_text()) for out in ("web", "again"))
        self.assertEqual((first["greedy_accuracy"], first["greedy_cost"]["reports"]["verified"]), (1.0, 3))
        self.assertGreater(first["tool_stats"]["search_requests"], 0)
        self.assertEqual(second["tool_stats"]["search_requests"], 0)        # everything comes from the cache

    def test_an_evaluation_goes_on_after_the_last_finished_batch(self):
        from rolemas import evaluate
        from rolemas.config import Config
        from rolemas.tools import ServiceError

        def evaluation(out, *more):
            self.run_main(evaluate, "--bench", "jsonl", "--data", str(self.d / "train.jsonl"), "--search", "corpus", "--index",
                          self.address, "--judge", "none", "--device", "cpu", "--batch", "1", "--out", str(self.d / out),
                          "--planner-model", str(self.d / "swarm"), "--worker-model", str(self.d / "base"),
                          "--aggregator-model", str(self.d / "base"), *more)
        evaluation("at_once")
        real, calls = evaluate.T.run_team, []

        def dies(*a, **k):
            calls.append(1)
            if len(calls) == 2:
                raise ServiceError("no credits")
            return real(*a, **k)
        with patch.object(evaluate.T, "run_team", dies):
            with self.assertRaises(ServiceError):
                evaluation("in_parts")
            self.assertEqual([p.name for p in (self.d / "in_parts" / "parts").glob("*.pkl")], ["greedy_00000.pkl"])
            with self.assertRaises(SystemExit):                 # a batch of another experiment is not mixed in
                evaluation("in_parts", "--set", "rounds=2")
            f = self.d / "in_parts" / "parts" / "settings.json" # as an earlier version of the code wrote it, with all settings
            before = json.loads(f.read_text())
            before["config"] = dict(Config().to_dict(), gen_tokens=0, remove_dependents=True)
            del before["config"]["worker_baseline"]
            f.write_text(json.dumps(before, sort_keys=True, indent=1))
            calls.clear()
            calls.append(1)
            calls.append(1)
            evaluation("in_parts", "--set", "gen_tokens=5000")
        questions = len((self.d / "train.jsonl").read_text().splitlines())
        self.assertEqual(len(calls) - 2, questions - 1)         # the first batch is not run again
        self.assertFalse((self.d / "in_parts" / "parts").exists())
        a, b = (json.loads((self.d / name / "result.json").read_text()) for name in ("at_once", "in_parts"))
        for r in (a, b):
            r.pop("config")
            r["greedy_cost"].pop("seconds")
            r.pop("tool_stats")
        self.assertEqual(a, b)

    def test_the_whole_loop_with_real_generation(self):
        # nothing is scripted; the tiny models are only pushed towards tool calls, equally when they write and when they train
        from rolemas import credit
        from rolemas.policy import Policy

        real, assign, seen = Policy._sampling_logits, credit.assign_credit, []

        def pushed(policy, h):
            logits = real(policy, h)
            push = torch.zeros(logits.shape[-1])
            for word, by in ((TAGS[0], 8.0), (TAGS[1], 7.0), (TAGS[2], 7.0), ("1.", 4.0), ("<|im_end|>", 6.0)):
                push[policy.encode(word)[0]] = by
            return logits + push

        def watched(groups, worker, *args, **kw):
            samples, info = assign(groups, worker, *args, **kw)
            seen.append((worker, [s for s in samples if s.role == "worker" and s.replies]))
            return samples, info
        with patch.object(Policy, "_sampling_logits", pushed), patch.object(credit, "assign_credit", watched):
            out = self.train("real", "--planner-model", str(self.d / "swarm"), "--set", "worker_tool_calls=9", "--set", "max_new_report=8",
                             "--set", "max_shown_tokens=60", "--set", "max_seq_tokens=1000", "--set", "gen_tokens=3000",
                             "--set", "top_k=12", updates=2, real=True)
            for worker, samples in seen[-1:]:           # what was sampled can be sampled again, reply by reply
                for s in samples[:6]:
                    for a, e, _ in s.replies:
                        logp = worker._score([(s.ids[:a], s.ids[a:e])], worker._sampling_logprobs)[0]
                        self.assertGreater(logp, -1e3)
        for row in self.log("real"):
            c, w = row["credit"], row["update_info"]["worker"]
            self.assertEqual(c["steps"]["max"], 10)
            self.assertGreater(c["forced"]["calls"], 0)
            self.assertLessEqual(c["tokens"]["max"], 1000)
            self.assertEqual((w["skipped"], w["sequences"]), (0, 2 * row["workers_run"]))
            self.assertEqual(w["policy_steps"], c["worker_samples"])
            self.assertEqual(w["value_rows"], c["value_samples"])
            self.assertLess(w["support_added"], 0.02 * w["policy_tokens"])        # the tokens are where the update looks for them
            self.assertTrue(abs(w["approx_kl"]) < 1.0)
        self.assertIn("steps on average", out)

    def test_the_score_comes_from_the_frozen_aggregator(self):
        from rolemas.policy import Policy

        with patch.object(Policy, "update", autospec=True, side_effect=Policy.update) as update:
            self.train("same", "--planner-model", str(self.d / "swarm"), updates=2)
        self.assertEqual(len({id(c.args[0]) for c in update.call_args_list}), 2)          # Planner and Workers, nothing else
        self.train("other", "--planner-model", str(self.d / "swarm"), "--aggregator-model", str(self.d / "swarm"), updates=1)
        same, other = self.log("same")[0]["credit"], self.log("other")[0]["credit"]
        self.assertEqual(same["lines_mean"], other["lines_mean"])                      # the same rollouts ...
        self.assertNotAlmostEqual(same["score_mean"], other["score_mean"], places=6)   # ... scored by another Aggregator

    def test_single_round(self):
        self.train("one", "--planner-model", str(self.d / "swarm"), "--set", "rounds=1", updates=1)
        row = self.log("one")[0]["credit"]
        self.assertEqual((row["planner_samples"], len(row["lines_mean"]), row["split"]), (2 * 3, 1, 0))
        self.assertEqual(row["ended"], {"done": 0, "rounds": 6, "length": 0})

    def test_the_planner_model_must_be_named(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.train("none")


if __name__ == "__main__":
    unittest.main()
