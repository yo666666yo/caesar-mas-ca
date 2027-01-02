"""The model wrapper on a tiny randomly initialised network (CPU, seconds, no download):

    python -m unittest tests.test_policy_torch -v

Skipped when torch / transformers / tokenizers are not installed. Run it once on the training machine before the
first real run: it exercises generation, forward-only scoring, the reading and the clipped update end to end.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import re
import tempfile
import unittest
from unittest.mock import patch

from rolemas.plan_format import Form
from rolemas.sequences import Conversation, Read, Sample

try:
    import tokenizers  # noqa: F401
    import torch
    import transformers  # noqa: F401

    from rolemas import decoding
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

WORDS = ("the a question answer search report nolan villeneuve born 1970 1967 3 find year plan line one two "
         "how many years apart were and").split()
SPECIALS = ["<pad>", "<eos>", "<unk>", "<|box_start|>", "<|box_end|>", "<|system|>", "<|user|>", "<|assistant|>"]
TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} <eos> {% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def tiny_model(directory: str, experts: bool = False) -> None:
    """Qwen3 in miniature: more query than key/value heads, rotary positions, a chat template with an end token. experts: the
    mixture-of-experts version, the architecture of SearchSwarm-30B-A3B."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    vocab = {w: i for i, w in enumerate(SPECIALS + WORDS)}
    tk = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
                                  additional_special_tokens=SPECIALS[3:])
    tok.chat_template = TEMPLATE
    tok.save_pretrained(directory)
    torch.manual_seed(0)
    shape = dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, head_dim=8, eos_token_id=1, pad_token_id=0, initializer_range=0.2)
    if experts:
        model = Qwen3MoeForCausalLM(Qwen3MoeConfig(num_experts=4, num_experts_per_tok=2, norm_topk_prob=True,
                                                    moe_intermediate_size=32, **shape))
    else:
        model = Qwen3ForCausalLM(Qwen3Config(**shape))
    model.save_pretrained(directory)


@unittest.skipUnless(HAVE_TORCH, "torch / transformers / tokenizers not installed")
class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rolemas.policy import Policy

        cls.tmp = tempfile.TemporaryDirectory()
        tiny_model(cls.tmp.name)
        cls.Policy = Policy

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def policy(self, **kw):
        args = dict(lr=1e-2, device="cpu", grad_ckpt=False, top_k=0)
        args.update(kw)
        return self.Policy(self.tmp.name, **args)

    def ask(self, p, *questions):
        return [p.chat([{"role": "user", "content": q}]) for q in questions]

    def converse(self, p, prompts, act, max_new, greedy=False):
        chats = [Conversation(p.encode(x)) for x in prompts]
        p.converse(chats, act, max_new, greedy)
        return chats

    def write(self, p, prompts, max_new, greedy=False):
        """One reply to each prompt."""
        return self.converse(p, prompts, lambda done: [None] * len(done), max_new, greedy)

    def next_logits(self, p, ids):
        """The next token's logits by a plain forward pass over the whole text."""
        with torch.no_grad():
            return p.model(torch.tensor([ids])).logits[0, -1].double()

    def reference(self, p, ids):
        """log-probabilities of the next token after `ids` under temperature / top-k / reserved tokens, by hand."""
        logits = self.next_logits(p, ids) / p.temperature
        logits[p.read_ids] = float("-inf")
        if p.top_k:
            logits[logits < torch.sort(logits, descending=True).values[p.top_k - 1]] = float("-inf")
        return torch.log_softmax(logits, -1)

    # ---- generation ----------------------------------------------------------------------------------------------
    def test_long_conversations_are_written_as_if_every_reply_was_computed_from_scratch(self):
        p = self.policy(trainable=False)
        rng = random.Random(0)
        words = lambda n: " ".join(rng.choice(WORDS) for _ in range(n))  # noqa: E731
        prompts = self.ask(p, *[words(rng.randint(1, 30)) for _ in range(13)])
        turns = [rng.randint(1, 6) for _ in prompts]                # how many replies each conversation gets
        texts = [[words(rng.randint(1, 40)) for _ in range(6)] for _ in prompts]

        def act(done):
            for i, c in done:
                asked.append((i, len(c.replies)))
            return [texts[i][len(c.replies) - 1] if len(c.replies) < turns[i] else None for i, c in done]
        written = None
        # a cache that holds everything, one that forces the batch to be split and put together again, one row at a time
        for budget in (10 ** 6, 700, 60):
            for lag in (0.0, 0.25, 0.8):
                asked = []
                p.gen_tokens = budget
                with patch.object(decoding, "LAG", lag), patch.object(decoding, "READ", 16 if lag else 2048):
                    chats = self.converse(p, prompts, act, 7, greedy=True)
                self.assertEqual(sorted(asked), [(i, k + 1) for i, n in enumerate(turns) for k in range(n)])
                if written is None:
                    written = [c.ids for c in chats]
                    for i, c in enumerate(chats):
                        self.check_conversation(p, prompts[i], c, texts[i])
                self.assertEqual([c.ids for c in chats], written, (budget, lag))
        self.assertEqual({r.stopped for c in chats for r in c.replies}, {True, False})

    def check_conversation(self, p, prompt, c, texts, max_new=7):
        at = p.encode(prompt)
        self.assertEqual(c.ids[:len(at)], at)
        for k, r in enumerate(c.replies):
            self.assertEqual(r.start, len(at))
            for t in c.ids[r.start:r.end]:                          # greedy, from scratch for every single token
                logits = self.next_logits(p, at)
                logits[p.read_ids] = float("-inf")
                self.assertEqual(int(logits.argmax()), t)
                at = at + [t]
            self.assertEqual((r.stopped, len(at)), (at[-1] == 1, r.end))
            if not r.stopped:
                self.assertEqual(r.n_tokens, max_new)
            if k + 1 < len(c.replies):
                at = at + ([] if r.stopped else [1]) + p.encode("<|user|> {} <eos> <|assistant|>".format(texts[k]))
        self.assertEqual(c.ids, at)

    def test_a_conversation_can_be_continued_later(self):
        # the Planner writes one reply per round; its Workers run in between
        p = self.policy(trainable=False)
        prompts, messages = self.ask(p, "find the year", "how many years apart nolan"), ["one two", "three four plan"]
        want = self.converse(p, prompts, lambda done: [messages[len(c.replies) - 1] if len(c.replies) < 3 else None for _, c in done], 6, True)
        chats = self.write(p, prompts, 6, greedy=True)
        for m in messages:
            for c in chats:
                c.ids += p.template.closing(c.ids[-1]) + p.template.message(m)
            p.converse(chats, lambda done: [None] * len(done), 6, True)
        self.assertEqual([c.ids for c in chats], [c.ids for c in want])
        self.assertEqual([[(r.start, r.end, r) for r in c.replies] for c in chats], [[(r.start, r.end, r) for r in c.replies] for c in want])

    def test_a_mixture_of_experts_can_plan(self):
        with tempfile.TemporaryDirectory() as d:
            tiny_model(d, experts=True)
            p = self.Policy(d, device="cpu", trainable=False, top_k=0)
            prompts = self.ask(p, "find the year", "how many years apart were nolan and villeneuve born")
            for c, prompt in zip(self.converse(p, prompts, lambda done: ["one two" if len(c.replies) < 2 else None for _, c in done], 6, True), prompts):
                self.check_conversation(p, prompt, c, ["one two"], 6)

    def test_all_experts_at_once(self):
        from transformers import AutoModelForCausalLM

        from rolemas import experts

        with tempfile.TemporaryDirectory() as d:
            tiny_model(d, experts=True)
            library = AutoModelForCausalLM.from_pretrained(d).eval()
            p = self.Policy(d, device="cpu", trainable=False, top_k=0)
            self.assertEqual(sum(isinstance(m, experts.Experts) for m in p.model.modules()), 2)
            ids = torch.randint(3, len(SPECIALS) + len(WORDS), (3, 11))
            with torch.no_grad():
                want = library(ids).logits
                for few in (1024, 0):           # at once, and one expert after the other
                    with patch.object(experts, "FEW", few):
                        self.assertTrue(torch.allclose(p.model(ids).logits, want, atol=1e-5))

    # ---- LoRA and taking turns (the 30B Planner) ---------------------------------------------------------------------------
    def lesson(self, p, *credits):
        """Samples in which the Planner writes a plan in each of two rounds."""
        out = []
        for n, credit in enumerate(credits):
            chat = Conversation(p.encode(self.ask(p, "find the year " + WORDS[n])[0]))
            replies = []
            for text in (("search nolan born", "plan line two"), ("how many years apart", "answer 1967 and"))[n % 2]:
                start = len(chat.ids)
                chat.ids += p.completion_ids(text)
                replies.append((start, len(chat.ids), credit))
                chat.ids += p.encode(" <|user|> results <|assistant|>")
            out.append(Sample("planner", chat.ids, replies, []))
        return out

    def likelihood(self, p, sample):
        return [p._score([(sample.ids[:a], sample.ids[a:e])], p._sampling_logprobs)[0] for a, e, _ in sample.replies]

    def test_lora_trains_only_its_own_matrices(self):
        from transformers import AutoModelForCausalLM

        for experts in (False, True):
            with self.subTest(experts=experts), tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as saved:
                tiny_model(d, experts=experts)
                released = AutoModelForCausalLM.from_pretrained(d).eval()
                make = lambda path=d, **kw: self.Policy(path, device="cpu", top_k=0, lr=1e-2, lora_rank=4, lora_alpha=8, **kw)  # noqa: E731
                p = make()
                ids = torch.randint(3, len(SPECIALS) + len(WORDS), (2, 9))
                with torch.no_grad():
                    self.assertTrue(torch.allclose(p.model(ids).logits, released(ids).logits, atol=1e-5))       # nothing is added yet
                self.assertFalse(any(w.requires_grad for w in p.weights))
                if experts:                         # each of the 4 experts has a pair of rank 4 / 2, as a token goes through 2 of them
                    self.assertEqual([tuple(p.lora["model.layers.1.mlp.down_proj" + e].shape) for e in ("_A", "_B")], [(4, 32, 2), (4, 2, 32)])
                weights = [w.clone() for w in p.weights]
                good, bad = self.lesson(p, 1.0, -1.0)
                before = [self.likelihood(p, s) for s in (good, bad)]
                stats = p.update([good, bad], epochs=2)
                after = [self.likelihood(p, s) for s in (good, bad)]
                self.assertGreater(stats["grad_norm"], 0)
                self.assertTrue(all(b > a for a, b in zip(before[0], after[0])) and sum(after[1]) < sum(before[1]))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(weights, p.weights)))
                self.assertTrue(all(q.abs().sum() > 0 for n, q in p.lora.items() if n.endswith("B") and "self_attn" in n))
                # only the matrices are saved; a copy for the evaluation and one that goes on training compute the same
                p.save(saved, with_master=True)
                self.assertFalse(any(f.startswith("model") for f in os.listdir(saved)))
                copy, on = make(saved, trainable=False), make()
                on.load(saved)
                self.assertEqual([self.likelihood(copy, s) for s in (good, bad)], after)
                for q in (p, on):
                    q.update([good, bad], epochs=1)
                self.assertTrue(all(torch.equal(p.lora[n], on.lora[n]) for n in p.lora))
                with tempfile.TemporaryDirectory() as elsewhere:            # the released model may have moved
                    tiny_model(elsewhere, experts=experts)
                    with open(os.path.join(saved, "lora.json")) as f:
                        info = json.load(f)
                    with open(os.path.join(saved, "lora.json"), "w") as f:
                        json.dump(dict(info, base="/not/there/any/more"), f)
                    self.assertEqual([self.likelihood(make(saved, trainable=False, base=elsewhere), s) for s in (good, bad)], after)

    def test_few_and_many_tokens_give_the_experts_the_same_gradient(self):
        from rolemas import experts

        with tempfile.TemporaryDirectory() as d:
            tiny_model(d, experts=True)
            got = []
            for few in (1024, 0):
                p = self.Policy(d, device="cpu", top_k=0, lr=1e-2, lora_rank=4)
                with torch.no_grad():
                    for q in p.lora.values():
                        q.add_(0.01)
                with patch.object(experts, "FEW", few), patch.object(p, "_step", lambda norm: 0.0):
                    p.update(self.lesson(p, 1.0, -0.5), epochs=1)
                got.append({n: q.grad.clone() for n, q in p.lora.items() if q.grad is not None})
            self.assertEqual(got[0].keys(), got[1].keys())
            self.assertGreater(sum("mlp" in n for n in got[0]), 0)
            for n in got[0]:
                self.assertTrue(torch.allclose(got[0][n], got[1][n], atol=1e-6), n)

    def test_models_that_take_turns_learn_the_same(self):
        from rolemas.policy import Turns

        with tempfile.TemporaryDirectory() as d:
            tiny_model(d, experts=True)
            ends = []
            for turns in (False, True):
                planner = self.Policy(d, device="cpu", top_k=0, lr=1e-2, lora_rank=4, on_cpu=turns)
                worker, aggregator = self.policy(on_cpu=turns), self.policy(trainable=False, on_cpu=turns)
                if turns:
                    Turns([planner], [worker, aggregator])
                texts = []
                for _ in range(2):
                    for p in (planner, worker, planner):
                        texts.append([c.ids for c in self.write(p, self.ask(p, "find the year"), 5, greedy=True)])
                    texts.append(aggregator.logprob(["the plan"], ["line one"]))
                    for p in (worker, planner):
                        p.update(self.lesson(p, 1.0, -1.0), epochs=1)
                    if turns:               # the Planner's weights are there, the others wait
                        self.assertNotEqual(planner.weights[0].data_ptr(), planner.home[0].data_ptr())
                        self.assertEqual([p.weights[0].data_ptr() for p in (worker, aggregator)], [p.home[0].data_ptr() for p in (worker, aggregator)])
                with tempfile.TemporaryDirectory() as out:
                    worker.save(out)
                    texts.append(self.Policy(out, device="cpu", trainable=False, top_k=0).logprob(["the plan"], ["line one"]))
                ends.append((texts, [q.clone() for q in [*planner.params, *worker.params]]))
            self.assertEqual(ends[0][0], ends[1][0])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(ends[0][1], ends[1][1])))

    def test_running_out_of_memory_only_costs_time(self):
        p = self.policy(trainable=False)
        prompts = self.ask(p, "find the year", "how many years apart", "nolan born", "plan line one two")
        want = [c.ids for c in self.write(p, prompts, 8, greedy=True)]
        real, calls = decoding.KVCache.forward, []

        def fails(cache, body, ids, new):
            calls.append(len(ids))
            if len(calls) == 4:
                raise torch.cuda.OutOfMemoryError("too much")
            return real(cache, body, ids, new)
        p.gen_tokens = 1000
        with patch.object(decoding.KVCache, "forward", fails), contextlib.redirect_stdout(io.StringIO()) as out:
            got = self.write(p, prompts, 8, greedy=True)
        self.assertEqual([c.ids for c in got], want)
        self.assertIn("out of memory", out.getvalue())
        self.assertLess(p.gen_tokens, 1000)
        self.assertLess(max(calls[4:]), 4)

    def test_what_is_sampled_follows_the_distribution_that_is_trained(self):
        p = self.policy(trainable=False, temperature=0.7, top_k=4)
        prompt, = self.ask(p, "find the year")
        n, seen = 3000, []
        torch.manual_seed(3)
        chats = self.converse(p, [prompt] * n, lambda done: ["one two" if len(c.replies) == 1 else None for _, c in done], 1)
        for k in (0, 1):                    # the first token of the first reply, and of the reply to the next message
            by_context = {}
            for c in chats:
                r = c.replies[k]
                by_context.setdefault(tuple(c.ids[:r.start]), []).append(c.ids[r.start])
                self.assertEqual(r.n_tokens, 1)
            ids, drawn = max(by_context.items(), key=lambda kv: len(kv[1]))
            ref = self.reference(p, list(ids)).exp()
            self.assertEqual(int((ref > 0).sum()), 4)
            counts = torch.bincount(torch.tensor(drawn), minlength=len(ref)).double() / len(drawn)
            self.assertLess(float((counts - ref).abs().max()), 3 / math.sqrt(len(drawn)))
            self.assertGreater(len(drawn), 300)
            seen.append(ref)
        tokens = list(range(len(seen[0])))
        for t, lp in zip(tokens, p.sample_logprob([prompt] * len(tokens), [[t] for t in tokens])):
            self.assertAlmostEqual(math.exp(lp), float(seen[0][t]), places=5)
        self.assertTrue(all(float(ref[p.read_ids].sum()) == 0 for ref in seen))         # the reserved tokens are never produced

    def test_the_cache_uses_its_own_attention_and_puts_the_old_one_back(self):
        p = self.policy(trainable=False)
        before = p.model.config._attn_implementation
        with patch.object(decoding, "cached_attention", side_effect=decoding.cached_attention) as used:
            self.write(p, self.ask(p, "find the year"), 3, greedy=True)
        self.assertGreater(used.call_count, 0)
        self.assertEqual(p.model.config._attn_implementation, before)

    # ---- scoring -------------------------------------------------------------------------------------------------
    def test_logprob_matches_a_direct_forward_pass(self):
        p = self.policy(trainable=False)
        prompt, = self.ask(p, "find the year nolan born")
        pi, ci = p.encode(prompt), p.encode("answer 1970 report")
        ref = sum(float(torch.log_softmax(self.next_logits(p, pi + ci[:t]), -1)[ci[t]]) for t in range(len(ci)))
        got = p.logprob([prompt, prompt], ["answer 1970 report", "answer"])
        self.assertAlmostEqual(got[0], ref, places=4)
        self.assertLess(got[0], got[1])                                   # a longer completion is less likely

    def test_prompts_that_begin_alike_get_the_same_scores(self):
        from rolemas import policy

        p, rng = self.policy(trainable=False), random.Random(1)
        words = lambda n: " ".join(rng.choice(WORDS) for _ in range(n))  # noqa: E731
        prompts, alike = [], []
        for g, n in enumerate((1, 9, 6)):                                 # reports of three trajectories
            head, reports = "question " + words(5), [words(rng.randint(3, 30)) for _ in range(n)]
            sets = [reports[:t] for t in range(n + 1)] + [reports[:k] + reports[k + 1:] for k in range(n)]
            prompts += self.ask(p, *[" ".join([head] + kept) for kept in sets])
            alike += [g] * len(sets)
        answers = ["answer 1970" if g else "3" for g in alike]
        want = p.logprob(prompts, answers)
        for gen_tokens in (10 ** 6, 400):                                  # all at once, and in small batches
            p.gen_tokens = gen_tokens
            with patch.object(policy, "WORTH_SHARING", 20), patch.object(p, "_score", wraps=p._score) as plain:
                got = p.logprob(prompts, answers, alike)
            self.assertEqual(len(plain.call_args.args[0]), 3)              # only the small group is read in full
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=4)

    def conversation(self, p):
        """A conversation of three replies with a reading before each of them, two more at other places, and a plain one."""
        c, = self.converse(p, self.ask(p, "find the year"), lambda done: ["one two three" if len(c.replies) < 3 else None for _, c in done], 5)
        g = len(p.template.generation)
        suffixes = [p.template.message(t) for t in ("plan line one", "how many years apart were nolan and villeneuve born", "plan")]
        reads = [Read(r.start - g, suffixes[k], 0.1 * k) for k, r in enumerate(c.replies)]
        reads += [Read(c.replies[0].start - g, suffixes[1], -0.3), Read(len(c.ids), suffixes[0], 0.7)]
        long = Sample("worker", c.ids, [(r.start, r.end, a) for r, a in zip(c.replies, (1.0, -0.5, 0.25))], reads)
        short = p.encode(self.ask(p, "nolan born 1970")[0])
        return [long, Sample("worker", short, reads=[Read(len(short), suffixes[2], 0.5)]),
                Sample("worker", short + p.encode("answer 3"), [(len(short), len(short) + 2, 0.8)])]

    def test_a_reading_sees_the_conversation_up_to_its_cut_and_nothing_else(self):
        p = self.policy(trainable=False, readout_scale=2.0)
        samples = self.conversation(p)
        got = p.read(samples)
        self.assertEqual([len(v) for v in got], [5, 1, 0])
        for s, values in zip(samples, got):
            for r, v in zip(s.reads, values):
                logits = self.next_logits(p, s.ids[:r.cut] + r.suffix)
                self.assertAlmostEqual(v, 2.0 * float(logits[p.read_ids[0]] - logits[p.read_ids[1]]), places=4)
        for order in (samples[::-1], samples * 3):                        # batching and padding do not matter
            again = p.read(order)
            for s, values in zip(order, again):
                for a, b in zip(values, got[samples.index(s)]):
                    self.assertAlmostEqual(a, b, places=4)

    # ---- update --------------------------------------------------------------------------------------------------
    def by_hand(self, p, samples, value_coef):
        """The loss of the first optimiser step with one forward pass per reply and per reading."""
        replies = [(s.ids[:a], s.ids[a:e], adv) for s in samples for a, e, adv in s.replies]
        reads = [(s.ids[:r.cut] + r.suffix, r.target) for s in samples for r in s.reads]
        loss = 0.0
        for ids, tokens, a in replies:
            logits = p.model(torch.tensor([ids + tokens])).logits[0, len(ids) - 1:-1] / p.temperature
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[:, p.read_ids] = True
            logits = logits.masked_fill(mask, float("-inf"))
            if p.top_k:
                kth = torch.sort(logits, descending=True).values[:, p.top_k - 1:p.top_k]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            logp = torch.log_softmax(logits, -1)
            loss = loss - a * logp[torch.arange(len(tokens)), torch.tensor(tokens)].mean() / len(replies)
        for ids, target in reads:
            logits = p.model(torch.tensor([ids])).logits[0, -1]
            v = p.readout_scale * (logits[p.read_ids[0]] - logits[p.read_ids[1]])
            loss = loss + value_coef * (v - target) ** 2 / len(reads)
        return loss

    def test_one_pass_per_conversation_gives_the_gradient_of_one_pass_per_step(self):
        for kw, train_tokens in ((dict(temperature=0.7, top_k=6), 16384), (dict(top_k=0, grad_ckpt=True), 40)):
            torch.manual_seed(1)
            p = self.policy(train_tokens=train_tokens, **kw)
            samples = self.conversation(p)
            replies = sum(len(s.replies) for s in samples)
            if p.top_k:             # the last sample was not drawn from the model: keep only what can be sampled
                samples = samples[:2]
                replies -= 1
            expected = torch.autograd.grad(self.by_hand(p, samples, 0.5), p.params, allow_unused=True)
            got = []
            p._step = lambda _: got.extend(None if q.grad is None else q.grad.clone() for q in p.params) or 0.0
            stats = p.update(samples, epochs=1, value_coef=0.5)
            self.assertEqual((stats["support_added"], stats["skipped"], stats["policy_steps"], stats["value_rows"]), (0, 0, replies, 6))
            self.assertEqual(stats["policy_tokens"], sum(e - a for s in samples for a, e, _ in s.replies))
            for e, g in zip(expected, got):
                if e is not None:
                    self.assertTrue(torch.allclose(e, g, atol=2e-5), float((e - g).abs().max()))

    def test_long_replies_are_trained_in_pieces(self):
        from rolemas import policy

        for top_k in (0, 4):
            got = []
            for piece in (1024, 3):
                p = self.policy(top_k=top_k)
                with patch.object(policy, "PIECE", piece), patch.object(p, "_step", lambda norm: 0.0):
                    stats = p.update(self.lesson(p, 1.0, -0.5), epochs=1)
                got.append((stats, [q.grad.clone() for q in p.params]))
            (a, x), (b, y) = got
            self.assertEqual((a["support_added"], a["policy_tokens"]), (b["support_added"], b["policy_tokens"]))
            self.assertGreater(a["policy_tokens"], 12)
            self.assertAlmostEqual(a["loss_pi"], b["loss_pi"], places=6)
            self.assertTrue(all(torch.allclose(m, n, atol=1e-6) for m, n in zip(x, y)))

    def test_update_stays_finite_when_tokens_leave_the_top_k(self):
        p = self.policy(lr=0.3, top_k=2)
        ids = p.encode(self.ask(p, "find the year")[0])
        ref = self.reference(p, ids)
        inside, outside = int(ref.argmax()), int((ref == float("-inf")).nonzero()[-1])
        n = len(ids)
        stats = p.update([Sample("planner", ids + [inside], [(n, n + 1, -1.0)]), Sample("planner", ids + [outside], [(n, n + 1, 1.0)])], epochs=4)
        self.assertEqual(stats["support_added"], 1)
        for key in ("loss_pi", "grad_norm", "approx_kl"):
            self.assertTrue(math.isfinite(stats[key]))

    def sample(self, p, prompt, text, advantage):
        ids = p.encode(prompt)
        tokens = list(p.completion_ids(text))
        return Sample("planner", ids + tokens, [(len(ids), len(ids) + len(tokens), advantage)])

    def test_update_moves_policy_and_reading(self):
        for offload in (False, True):
            p = self.policy(offload=offload)
            prompt, other = self.ask(p, "find the year nolan born", "how many years apart")
            good, bad = p.completion_ids("answer 1970"), p.completion_ids("report 3")
            ctx = Sample("worker", p.encode(prompt), reads=[Read(3, p.template.message("plan line one"))])
            before, v0 = p.sample_logprob([prompt, other], [good, bad]), p.read([ctx])[0][0]
            ctx.reads[0].target = v0 + 1.0
            for _ in range(3):
                stats = p.update([self.sample(p, prompt, "answer 1970", 1.0), self.sample(p, other, "report 3", -1.0),
                                  self.sample(p, prompt, "plan", 0.0), ctx], clip_eps=0.2, epochs=2, value_coef=0.5)
            after = p.sample_logprob([prompt, other], [good, bad])
            self.assertGreater(after[0], before[0])                       # positive credit: more likely
            self.assertLess(after[1], before[1])                          # negative credit: less likely
            self.assertLess(abs(p.read([ctx])[0][0] - ctx.reads[0].target), 1.0)
            self.assertEqual((stats["policy_steps"], stats["sequences"]), (2, 3))       # the zero-credit sample is left out
            self.assertEqual(stats["epochs"], 2)
            self.assertTrue(math.isfinite(stats["grad_norm"]))
        self.assertEqual(p.update([ctx], max_seq_tokens=5)["skipped"], 1)
        # a reply whose credit is exactly 0 (DONE) still counts as one of the replies the loss is averaged over
        one = [self.sample(p, prompt, "answer 1970", 1.0)]
        with patch.object(p, "_step", return_value=0.0):
            alone, among = p.update(one, epochs=1), p.update(one + [self.sample(p, prompt, "plan", 0.0)], epochs=1)
        self.assertAlmostEqual(among["loss_pi"], alone["loss_pi"] / 2, places=5)

    def test_save_and_load(self):
        p = self.policy()
        prompt, = self.ask(p, "find the year")
        p.update([self.sample(p, prompt, "answer 1970", 1.0)], epochs=1)
        ref = p.logprob([prompt], ["answer 1970"])[0]
        with tempfile.TemporaryDirectory() as d:
            p.save(os.path.join(d, "ckpt"), with_master=True)
            q = self.policy()
            self.assertNotAlmostEqual(q.logprob([prompt], ["answer 1970"])[0], ref, places=6)
            q.load(os.path.join(d, "ckpt"))
            self.assertAlmostEqual(q.logprob([prompt], ["answer 1970"])[0], ref, places=5)
            r = self.Policy(os.path.join(d, "ckpt"), device="cpu", trainable=False, top_k=0)
            self.assertAlmostEqual(r.logprob([prompt], ["answer 1970"])[0], ref, places=5)

    def test_readout_tokens_must_be_single_tokens(self):
        with self.assertRaises(ValueError):
            self.policy(trainable=False, readout_plus="nolan villeneuve")


@unittest.skipUnless(HAVE_TORCH, "torch / transformers / tokenizers not installed")
class PlanTest(unittest.TestCase):
    """Plans in the format of the v2 protocol are trained with the probabilities with which they were drawn."""

    @classmethod
    def setUpClass(cls):
        from tests import tiny

        cls.tmp = tempfile.TemporaryDirectory()
        tok = tiny.tokenizer(["find the birth year of nolan. how many films by varda? 1. 2. 3. 4. search again\n"] * 9)
        tiny.save_model(cls.tmp.name, tok, initializer_range=0.2)
        cls.words = {i: w for w, i in tok.get_vocab().items()}
        cls.text = {w for w in cls.words.values() if re.fullmatch(r"[^<>čĉĊ]*Ċ*", w) and w != "DONE"}       # and what of it can begin a line
        cls.begin = {w for w in cls.text if re.match("Ġ*[A-Za-z0-9]", w) and "Ċ" not in w}
        cls.push = torch.zeros(len(tok) + 9)                    # these tiny models would hardly ever write a second line
        for w, by in (("Ċ", 6.0), ("<|im_end|>", 3.0), ("2", 4.0), ("3", 4.0), ("4", 4.0)):
            cls.push[tok.get_vocab()[w]] = by

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def policy(self, **kw):
        from rolemas.policy import Policy

        p = Policy(self.tmp.name, **dict(dict(lr=1e-2, device="cpu", grad_ckpt=False, top_k=5, temperature=0.7), **kw))
        real = p._sampling_logits
        p._sampling_logits = lambda h: real(h) + self.push
        return p

    def possible(self, p, reply, form):
        """The tokens that the format leaves after the tokens `reply`: the rules once more, in terms of the words of the vocabulary."""
        words, left, end = [self.words[t] for t in reply], form.tokens - len(reply), {"<|im_end|>"}
        later = form.later
        if form.review and words[:1] != ["DONE"]:
            if len(words) < 2:
                return {"Ċ"} if words else {"DONE", "MORE"}
            self.assertEqual(words[:2], ["MORE", "Ċ"])
            words, later = words[2:], False
        if not words:
            return {"1", "DONE"} if later else {"1"}
        if words == ["DONE"]:
            return end
        line = words[max([0] + [i + 1 for i, w in enumerate(words) if w.endswith("Ċ")]):]
        finished = sum(w.endswith("Ċ") for w in words)
        if not line:
            return end | ({str(finished + 1)} if finished < form.lines and left >= 10 else set())
        if len(line) == 1:
            return {"."}
        if len(line) == 2:
            return self.begin
        said = {line[i + 4] for i in range(len(line) - 4) if line[i:i + 4] == line[-4:]}
        return self.text - said - {"Ċ"} if len(line) < 5 else (self.text | end) - said

    def reference(self, p, ids, start, form):
        """log-probabilities of the token after ids, of which ids[start:] belongs to the reply, by a pass over the whole text."""
        logits = p.model(torch.tensor([ids])).logits[0, -1] / p.temperature + self.push
        left = self.possible(p, ids[start:], form)
        logits = torch.where(torch.tensor([self.words.get(i) in left for i in range(len(logits))]), logits, torch.tensor(float("-inf")))
        if p.top_k and len(left) > p.top_k:
            logits = torch.where(logits < torch.sort(logits, descending=True).values[p.top_k - 1], torch.tensor(float("-inf")), logits)
        return torch.log_softmax(logits, -1)

    def write(self, p, forms, n=1, seed=0):
        torch.manual_seed(seed)
        chats = [Conversation(p.encode(p.chat([{"role": "user", "content": "how many films by varda?" + " again" * (i % 3)}])), form=form)
                 for i in range(n) for form in forms]
        p.converse(chats, lambda done: [None] * len(done), forms[0].tokens)
        return chats

    def test_what_is_drawn(self):
        p, form, n = self.policy(trainable=False), Form(True, 4, 3), 3000
        chats = self.write(p, [form], n=3 * n)[::3]             # all of them after the same prompt
        start = chats[0].replies[0].start
        first = self.reference(p, chats[0].ids[:start], start, form).exp()
        drawn = torch.bincount(torch.tensor([c.ids[start] for c in chats]), minlength=len(first)).double() / n
        self.assertEqual(int((first > 0).sum()), 2)             # the first line or DONE
        self.assertLess(float((drawn - first).abs().max()), 3 / math.sqrt(n))
        plans = [c for c in chats if c.replies[0].startswith("1.")]
        self.assertTrue(all(c.replies[0] == "DONE" for c in chats if c not in plans))
        third = self.reference(p, plans[0].ids[:start + 2], start, form).exp()
        drawn = torch.bincount(torch.tensor([c.ids[start + 2] for c in plans]), minlength=len(third)).double() / len(plans)
        self.assertEqual(int((third > 0).sum()), 5)             # the best five among the words that can begin a line
        self.assertLess(float((drawn - third).abs().max()), 3 / math.sqrt(len(plans)))

    FORMS = [Form(False, 4, 60), Form(True, 2, 60), Form(True, 4, 60, True)]

    def test_the_update_finds_the_probabilities_again(self):
        for kw in (dict(), dict(top_k=0), dict(top_k=3, grad_ckpt=True, train_tokens=90)):
            p = self.policy(**kw)
            chats = self.write(p, self.FORMS, n=3, seed=1)
            self.assertEqual({str(c.replies[0]).split("\n")[0][:4] for c in chats} & {"MORE", "DONE"}, {"MORE", "DONE"})
            self.assertTrue(any("\n3." in c.replies[0] for c in chats))
            samples, loss, want = [], 0.0, {}                   # want: the tokens of a reply -> their probabilities, in each conversation
            for i, c in enumerate(chats):
                r, a = c.replies[0], 1.0 - 0.3 * i
                lp = torch.stack([self.reference(p, c.ids[:t], r.start, c.form)[c.ids[t]] for t in range(r.start, r.end)])
                want.setdefault(tuple(c.ids[r.start:]), []).append(lp.detach())
                loss = loss - a * lp.mean() / len(chats)
                samples.append(Sample("planner", c.ids, [(r.start, r.end, a)], forms={r.start: c.form}))
            self.assertEqual(float(want[tuple(chats[0].ids[chats[0].replies[0].start:])][0][:2].abs().max()), 0.0)      # "1" and "." are given
            expected = torch.autograd.grad(loss, p.params, allow_unused=True)
            got, seen, real = [], [], p._reply_logprobs

            def watched(h, targets, *args):
                out = real(h, targets, *args)
                seen.append((targets.tolist(), out[0].detach()))
                return out
            p._step = lambda _: got.extend(None if q.grad is None else q.grad.clone() for q in p.params) or 0.0
            p._reply_logprobs = watched
            stats = p.update(samples, epochs=1)
            self.assertEqual((stats["support_added"], stats["policy_steps"]), (0, len(chats)))
            for targets, values in seen:                        # replies one after the other, as many as went through the model together
                while targets:
                    n = next(n for n in range(1, len(targets) + 1) if tuple(targets[:n]) in want)
                    self.assertLess(min(float((values[:n] - lp).abs().max()) for lp in want[tuple(targets[:n])]), 2e-4)
                    targets, values = targets[n:], values[n:]
            for e, g in zip(expected, got):
                if e is not None:
                    self.assertTrue(torch.allclose(e, g, atol=5e-5), float((e - g).abs().max()))

    def test_a_second_step_keeps_the_sets(self):
        p = self.policy(lr=0.05)
        chats = self.write(p, self.FORMS, n=3)
        samples = [Sample("planner", c.ids, [(c.replies[0].start, c.replies[0].end, (-1.0) ** i)], forms={c.replies[0].start: c.form})
                   for i, c in enumerate(chats)]
        sets, real = [], p._support_logprobs

        def watched(logits, targets, support):
            values = real(logits, targets, support)
            sets.append([x.clone() for x in support])
            self.assertTrue(bool(torch.isfinite(values).all()))
            return values
        p._support_logprobs = watched
        stats = p.update(samples, epochs=3)
        for later in sets[1:]:
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(sets[0], later)))
        self.assertEqual(stats["support_added"], 0)
        self.assertGreater(stats["clip_frac"], 0)
        self.assertTrue(all(math.isfinite(stats[k]) for k in ("loss_pi", "grad_norm", "approx_kl")))

    def test_a_reply_that_breaks_its_format_is_an_error(self):
        p = self.policy()
        c, = self.write(p, [Form(False, 4, 60)])
        start = c.replies[0].start
        for form in (Form(True, 4, 60, True), Form(False, 4, 5)):           # written under another form
            if form.tokens == 5:
                c.ids[start + 1] = p.encode("2")[0]
            with self.assertRaisesRegex(RuntimeError, "its format excludes"):
                p.update([Sample("planner", c.ids, [(start, len(c.ids), 1.0)], forms={start: form})])


if __name__ == "__main__":
    unittest.main()
