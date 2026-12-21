"""The model wrapper on a tiny randomly initialised network (CPU, seconds, no download):

    python -m unittest tests.test_policy_torch -v

Skipped when torch / transformers / tokenizers are not installed. Run it once on the training machine before the
first real run: it exercises generation, forward-only scoring, the reading and the clipped update end to end.
"""
from __future__ import annotations

import math
import os
import tempfile
import unittest

try:
    import tokenizers  # noqa: F401
    import torch
    import transformers  # noqa: F401
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

WORDS = ("the a question answer search report nolan villeneuve born 1970 1967 3 find year plan line one two "
         "how many years apart were and").split()
SPECIALS = ["<pad>", "<eos>", "<unk>", "<|box_start|>", "<|box_end|>", "<|system|>", "<|user|>", "<|assistant|>"]
TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} {% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def tiny_model(directory: str) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(SPECIALS + WORDS)}
    tk = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
                                  additional_special_tokens=SPECIALS[3:])
    tok.chat_template = TEMPLATE
    tok.save_pretrained(directory)
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=32, n_layer=2, n_head=2,
                        bos_token_id=1, eos_token_id=1)
    GPT2LMHeadModel(config).save_pretrained(directory)


@unittest.skipUnless(HAVE_TORCH, "torch / transformers / tokenizers not installed")
class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rolepo.policy import Policy

        cls.tmp = tempfile.TemporaryDirectory()
        tiny_model(cls.tmp.name)
        cls.Policy = Policy

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def policy(self, **kw):
        args = dict(lr=1e-2, device="cpu", grad_ckpt=False, top_k=0, explicit_kv=False)
        args.update(kw)
        return self.Policy(self.tmp.name, **args)

    def test_generate(self):
        p = self.policy(trainable=False)
        prompts = [p.chat([{"role": "user", "content": "find the year nolan born"}]),
                   p.chat([{"role": "user", "content": "how many years apart"}])]
        out = p.generate(prompts, 6, greedy=True)
        self.assertEqual(len(out), 2)
        self.assertEqual(out, p.generate(prompts, 6, greedy=True))        # greedy decoding is deterministic
        sampled = p.generate(prompts * 8, 6)
        self.assertEqual(len(sampled), 16)
        for text in out + sampled:                                        # the reserved tokens are never produced
            self.assertNotIn("box_start", text)
            self.assertNotIn("box_end", text)

    def test_logprob_matches_a_direct_forward_pass(self):
        p = self.policy(trainable=False)
        prompt = p.chat([{"role": "user", "content": "find the year nolan born"}])
        completion = "answer 1970 report"
        pi, ci = p._encode(prompt), p._encode(completion)
        with torch.no_grad():
            logits = p.model(torch.tensor([pi + ci])).logits[0]
        ref = sum(float(torch.log_softmax(logits[len(pi) + t - 1].float(), -1)[ci[t]]) for t in range(len(ci)))
        got = p.logprob([prompt, prompt], [completion, "answer"])
        self.assertAlmostEqual(got[0], ref, places=4)
        self.assertLess(got[0], got[1])                                   # a longer completion is less likely

    def reference(self, p, ids):
        """log-probabilities of the next token after `ids` under temperature / top-k / reserved tokens, by hand."""
        with torch.no_grad():
            logits = p.model(torch.tensor([ids])).logits[0, -1].double() / p.temperature
        logits[p.read_ids] = float("-inf")
        if p.top_k:
            logits[logits < torch.sort(logits, descending=True).values[p.top_k - 1]] = float("-inf")
        return torch.log_softmax(logits, -1)

    def test_sample_logprob_is_the_distribution_generate_draws_from(self):
        p = self.policy(trainable=False, temperature=0.7, top_k=4)
        with torch.no_grad():
            p.head.weight.mul_(8.0)             # a peaked distribution, so that temperature and top-k matter
        prompt = p.chat([{"role": "user", "content": "find the year"}])
        ref = self.reference(p, p._encode(prompt)).exp()
        self.assertEqual(int((ref > 0).sum()), 4)
        n, counts = 4000, torch.zeros(len(ref), dtype=torch.double)
        torch.manual_seed(3)
        for g in p.generate([prompt] * n, 1):
            counts[g.token_ids[0]] += 1
        self.assertLess(float((counts / n - ref).abs().max()), 0.03)
        tokens = list(range(len(ref)))
        for t, lp in zip(tokens, p.sample_logprob([prompt] * len(tokens), [[t] for t in tokens])):
            self.assertAlmostEqual(math.exp(lp), float(ref[t]), places=5)

    def test_generated_tokens_and_stop_reason(self):
        p = self.policy(trainable=False, top_k=5)
        prompts = [p.chat([{"role": "user", "content": c}]) for c in ("find the year", "how many years apart")] * 40
        eos = p.tok.eos_token_id
        seen = set()
        for prompt, g in zip(prompts, p.generate(prompts, 6)):
            seen.add(g.stopped)
            self.assertEqual(g.stopped, g.token_ids[-1] == eos)
            self.assertNotIn(eos, g.token_ids[:-1])
            if not g.stopped:
                self.assertEqual(len(g.token_ids), 6)
            ids, total = p._encode(prompt), 0.0
            for t in g.token_ids:
                total += float(self.reference(p, ids)[t])
                ids = ids + [t]
            self.assertAlmostEqual(p.sample_logprob([prompt], [g.token_ids])[0], total, places=3)
        self.assertEqual(seen, {True, False})

    def test_update_gradient_is_that_of_the_sampling_distribution(self):
        p = self.policy(temperature=0.7, top_k=4)
        for m in p.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        prompts = [p.chat([{"role": "user", "content": c}]) for c in ("find the year", "how many years apart")]
        done, cut = p.generate(prompts, 5)
        samples = [(prompts[0], done.token_ids, 1.0), (prompts[1], cut.token_ids[:3], -0.5)]
        loss = 0.0
        for prompt, tokens, a in samples:
            ids = p._encode(prompt)
            logits = p.model(torch.tensor([ids + list(tokens)])).logits[0, len(ids) - 1:-1] / p.temperature
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[:, p.read_ids] = True
            logits = logits.masked_fill(mask, float("-inf"))
            kth = torch.sort(logits, descending=True).values[:, p.top_k - 1:p.top_k]
            logp = torch.log_softmax(logits.masked_fill(logits < kth, float("-inf")), -1)
            loss = loss - a * logp[torch.arange(len(tokens)), torch.tensor(tokens)].mean() / len(samples)
        expected = torch.autograd.grad(loss, p.params, allow_unused=True)
        got = []
        p._step = lambda _: got.extend(None if q.grad is None else q.grad.clone() for q in p.params) or 0.0
        stats = p.update(samples, [], epochs=1)
        self.assertEqual((stats["support_added"], stats["policy_tokens"]), (0, len(done.token_ids) + 3))
        for e, g in zip(expected, got):
            if e is not None:
                self.assertTrue(torch.allclose(e, g, atol=1e-5))

    def test_update_stays_finite_when_tokens_leave_the_top_k(self):
        p = self.policy(lr=0.3, top_k=2)
        prompt = p.chat([{"role": "user", "content": "find the year"}])
        ref = self.reference(p, p._encode(prompt))
        inside, outside = int(ref.argmax()), int((ref == float("-inf")).nonzero()[-1])
        stats = p.update([(prompt, [inside], -1.0), (prompt, [outside], 1.0)], [], epochs=4)
        self.assertEqual(stats["support_added"], 1)
        for key in ("loss_pi", "grad_norm", "approx_kl"):
            self.assertTrue(math.isfinite(stats[key]))

    def test_read(self):
        p = self.policy(trainable=False, readout_scale=2.0)
        ctx = [p.chat([{"role": "user", "content": "plan line one"}]),
               p.chat([{"role": "user", "content": "how many years apart were nolan and villeneuve born"}])]
        got = p.read(ctx)
        for c, g in zip(ctx, got):
            ids = p._encode(c)
            with torch.no_grad():
                logits = p.model(torch.tensor([ids])).logits[0, -1].float()
            self.assertAlmostEqual(g, 2.0 * float(logits[p.read_ids[0]] - logits[p.read_ids[1]]), places=4)
        self.assertEqual(got, p.read(ctx))
        self.assertAlmostEqual(p.read(ctx[::-1])[1], got[0], places=5)    # batching and padding do not matter

    def test_update_moves_policy_and_reading(self):
        for offload in (False, True):
            p = self.policy(offload=offload)
            prompt = p.chat([{"role": "user", "content": "find the year nolan born"}])
            other = p.chat([{"role": "user", "content": "how many years apart"}])
            ctx = p.chat([{"role": "user", "content": "plan line one"}])
            good, bad = "answer 1970", "report 3"
            good, bad = p.completion_ids(good), p.completion_ids(bad)
            before = p.sample_logprob([prompt, other], [good, bad])
            v0 = p.read([ctx])[0]
            target = v0 + 1.0
            stats = None
            for _ in range(3):
                stats = p.update([(prompt, good, 1.0), (other, bad, -1.0), (prompt, p.completion_ids("plan"), 0.0)], [(ctx, target)],
                                 clip_eps=0.2, epochs=2, value_coef=0.5)
            after = p.sample_logprob([prompt, other], [good, bad])
            self.assertGreater(after[0], before[0])                       # positive credit: more likely
            self.assertLess(after[1], before[1])                          # negative credit: less likely
            self.assertLess(abs(p.read([ctx])[0] - target), abs(v0 - target))
            self.assertEqual(stats["policy_steps"], 2)                    # the zero-credit sample is skipped
            self.assertEqual(stats["epochs"], 2)
            self.assertTrue(math.isfinite(stats["grad_norm"]))

    def test_save_and_load(self):
        p = self.policy()
        prompt = p.chat([{"role": "user", "content": "find the year"}])
        p.update([(prompt, p.completion_ids("answer 1970"), 1.0)], [], epochs=1)
        ref = p.logprob([prompt], ["answer 1970"])[0]
        with tempfile.TemporaryDirectory() as d:
            p.save(os.path.join(d, "ckpt"), with_master=True)
            q = self.policy()
            self.assertNotAlmostEqual(q.logprob([prompt], ["answer 1970"])[0], ref, places=6)
            q.load(os.path.join(d, "ckpt"))
            self.assertAlmostEqual(q.logprob([prompt], ["answer 1970"])[0], ref, places=5)
            r = self.Policy(os.path.join(d, "ckpt"), device="cpu", trainable=False, top_k=0, explicit_kv=False)
            self.assertAlmostEqual(r.logprob([prompt], ["answer 1970"])[0], ref, places=5)

    def test_checkpointed_update_with_grouped_query_attention(self):
        # Qwen3 shape: more query than key/value heads, gradient checkpointing on, and a batch without padding
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        with tempfile.TemporaryDirectory() as d:
            tok = AutoTokenizer.from_pretrained(self.tmp.name)
            tok.save_pretrained(d)
            torch.manual_seed(0)
            Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, head_dim=8)).save_pretrained(d)
            p = self.Policy(d, lr=1e-2, device="cpu", grad_ckpt=True, explicit_kv=True, top_k=0)
            prompt = p.chat([{"role": "user", "content": "find the year"}])
            before = p.logprob([prompt], ["answer 1970"])[0]
            p.update([(prompt, p.completion_ids("answer 1970"), 1.0)], [], epochs=2)
            self.assertGreater(p.logprob([prompt], ["answer 1970"])[0], before)

    def test_readout_tokens_must_be_single_tokens(self):
        with self.assertRaises(ValueError):
            self.policy(trainable=False, readout_plus="nolan villeneuve")


if __name__ == "__main__":
    unittest.main()
