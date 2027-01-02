"""Small random models for the tests, with a small tokenizer of the kind that Qwen has: a byte-level BPE, learned from the texts of the
tests. The format of the plans in the v2 protocol (rolemas/plan_format.py) looks at the tokens of such a vocabulary."""
from __future__ import annotations

import json
from typing import Iterable, Sequence

SPECIALS = ["<pad>", "<|im_end|>", "<|box_start|>", "<|box_end|>", "<|system|>", "<|user|>", "<|assistant|>"]
TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")
FILL = 5100                     # words that no text holds: plan_format.py wants a vocabulary of thousands of words


def tokenizer(texts: Iterable[str], whole: Sequence[str] = ()):
    """whole: texts that are one token each."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator([*texts, *["DONE", "MORE"] * 1000], trainers.BpeTrainer(
        vocab_size=1500, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    spec = json.loads(tk.to_str())
    vocab = spec["model"]["vocab"]
    for i in range(FILL):
        vocab["Ġw{}".format(i)] = len(vocab)
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(spec)), pad_token="<pad>", eos_token="<|im_end|>",
                                  additional_special_tokens=SPECIALS[2:], clean_up_tokenization_spaces=False)
    tok.add_tokens(list(whole))
    tok.chat_template = TEMPLATE
    return tok


def save_model(directory: str, tok, seed: int = 0, experts: bool = False, **more) -> None:
    """Qwen3 in miniature; experts: the mixture-of-experts version, the architecture of SearchSwarm-30B-A3B."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    tok.save_pretrained(directory)
    torch.manual_seed(seed)
    shape = dict(dict(vocab_size=len(tok) + 9, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id), **more)
    if experts:
        model = Qwen3MoeForCausalLM(Qwen3MoeConfig(num_experts=4, num_experts_per_tok=2, norm_topk_prob=True, moe_intermediate_size=32,
                                                   tie_word_embeddings=False, **shape))
    else:
        model = Qwen3ForCausalLM(Qwen3Config(tie_word_embeddings=True, **shape))
    model.save_pretrained(directory)
