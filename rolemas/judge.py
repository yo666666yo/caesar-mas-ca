"""Answer checking for evaluation.

rule_match / gaia_match   string rules (no model): the monitoring signal during training and GAIA's official
                          quasi-exact match (numbers, comma / semicolon lists, normalised strings).
LLMJudge                  an OpenAI-compatible chat endpoint, by default DeepSeek. The key is read from the
                          environment variable named by `key_env` (DEEPSEEK_API_KEY) and never appears on argv or
                          in logs. The prompt is the grader of the BrowseComp release: question, response,
                          reference answer -> correct yes / no.

Neither is used to compute training credit: credit uses only the Aggregator's probability of the reference answer.
"""
from __future__ import annotations

import json
import math
import os
import re
import string
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence

from .tools import AGENT, ServiceError

DEEPSEEK_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-v4-pro"
DEEPSEEK_KEY_ENV = "DEEPSEEK_API_KEY"

GRADER_TEMPLATE = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available."""

REMINDER = "\n\nWrite all four fields. The line \"correct: yes\" or \"correct: no\" must not be missing."


# ---- string rules -------------------------------------------------------------------------------------------------
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = "".join(" " if ch in string.punctuation else ch for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def rule_match(pred: Optional[str], gold: str, max_words: int = 20) -> bool:
    """Normalised exact match, or the reference answer inside a short prediction."""
    if pred is None:
        return False
    p, g = normalize(pred), normalize(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    return len(p.split()) <= max_words and re.search(r"(^| )" + re.escape(g) + r"( |$)", p) is not None


def _num(s: str) -> float:
    for ch in ("$", "%", ","):
        s = s.replace(ch, "")
    try:
        return float(s)
    except ValueError:
        return math.inf


def _is_float(s) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _norm_str(s: str, remove_punct: bool = True) -> str:
    s = re.sub(r"\s", "", s)
    if remove_punct:
        s = s.translate(str.maketrans("", "", string.punctuation))
    return s.lower()


def gaia_match(pred: Optional[str], gold: str) -> bool:
    """GAIA quasi-exact match, re-implemented from the public scorer."""
    if pred is None:
        return False
    pred, gold = str(pred), str(gold)
    if _is_float(gold):
        return _num(pred) == float(gold)
    if any(c in gold for c in ",;"):
        g = [x.strip() for x in re.split(r"[,;]", gold)]
        p = [x.strip() for x in re.split(r"[,;]", pred)]
        if len(g) != len(p):
            return False
        return all((_num(pe) == float(ge)) if _is_float(ge) else (_norm_str(pe, False) == _norm_str(ge, False))
                   for pe, ge in zip(p, g))
    return _norm_str(pred) == _norm_str(gold)


# ---- LLM judge ----------------------------------------------------------------------------------------------------
def parse_correct(reply: str) -> Optional[bool]:
    found = re.findall(r"correct:\s*\**\s*(yes|no)", reply or "", flags=re.I)
    return None if not found else found[-1].lower() == "yes"


class LLMJudge:
    def __init__(self, base_url: str = DEEPSEEK_URL, model: str = DEEPSEEK_MODEL, key_env: str = DEEPSEEK_KEY_ENV,
                 max_tokens: int = 16384, timeout: float = 600.0, retries: int = 6, workers: int = 32):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens, self.timeout, self.retries, self.workers = model, max_tokens, timeout, retries, workers
        self.key = os.environ.get(key_env, "")
        if not self.key:
            raise RuntimeError("environment variable {} is not set".format(key_env))
        self.stats = {"requests": 0, "failures": 0, "unparsed": 0}

    def _one(self, prompt: str) -> str:
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "temperature": 0.0, "max_tokens": self.max_tokens}).encode()
        error = ""
        for attempt in range(self.retries):
            try:
                self.stats["requests"] += 1
                req = urllib.request.Request(self.url, body, {"Content-Type": "application/json",
                                                              "Authorization": "Bearer " + self.key, **AGENT})
                with urllib.request.urlopen(req, timeout=self.timeout) as f:
                    return json.loads(f.read())["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as exc:
                error = "HTTP {}".format(exc.code)
                if exc.code in (401, 402, 403, 404):
                    why = {401: ", wrong key", 402: ", no balance left"}.get(exc.code, "")
                    raise ServiceError("the judge {} refuses to answer: {}{}".format(self.model, error, why)) from None
                if exc.code in (400, 422):              # this text is not accepted, now or later
                    self.stats["failures"] += 1
                    return ""
            except Exception as exc:  # noqa: BLE001 - timeouts, broken connections, incomplete replies
                error = type(exc).__name__
            time.sleep(min(30.0, 2.0 ** attempt))
        raise ServiceError("the judge {} did not answer {} times in a row: {}".format(self.model, self.retries, error))

    def check(self) -> None:
        """One request, so that a wrong key shows before the evaluation and not after it."""
        self._one("Reply with the word yes.")

    def grade(self, items: Sequence[Dict]) -> List[Optional[bool]]:
        """items: {"question", "response", "answer"}. Returns True / False, or None when no reply can be read (counted, and scored
        as wrong by the caller). When the response is just the right answer, DeepSeek sometimes repeats it and gives no verdict, so
        an unreadable reply is asked for again."""
        prompts = [GRADER_TEMPLATE.format(question=x["question"], response=x["response"], correct_answer=x["answer"])
                   for x in items]
        out: List[Optional[bool]] = [None] * len(prompts)
        for attempt in range(5):
            todo = [i for i, verdict in enumerate(out) if verdict is None]
            with ThreadPoolExecutor(self.workers) as ex:
                replies = list(ex.map(self._one, [prompts[i] + (REMINDER if attempt else "") for i in todo]))
            for i, reply in zip(todo, replies):
                out[i] = parse_correct(reply)
        self.stats["unparsed"] += sum(verdict is None for verdict in out)
        return out
