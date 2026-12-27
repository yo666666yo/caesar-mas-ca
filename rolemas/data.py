"""Question sets. Every loader returns rows {"qid", "question", "answer", ...}.

Training      OpenResearcher: the questions that a team can search for and that have a short answer (openresearcher_questions).
              scripts/download_assets.py writes them as JSONL; which ones they are is fixed in data/.
GAIA          validation metadata.parquet; by default only the questions without an attached file.
BrowseComp    the official encrypted CSV, all 1,266 questions, evaluated in two parts: the 300 whose row numbers are in data/ (the
              ablations are evaluated on these only) and the other 966. Only row numbers are stored: the decrypted questions are
              never written to the repository.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import re
import unicodedata
from typing import Dict, Iterable, List, Sequence, Tuple

BROWSECOMP_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({"qid": str(r.get("qid", r.get("id", i))), "question": r["question"],
                         "answer": str(r["answer"]), "level": str(r.get("level", ""))})
    return rows


def load_gaia(path: str, text_only: bool = True) -> List[Dict]:
    import pyarrow.parquet as pq

    rows = []
    for r in pq.read_table(path).to_pylist():
        if text_only and (r.get("file_name") or "").strip():
            continue
        rows.append({"qid": str(r["task_id"]), "question": r["Question"], "answer": str(r["Final answer"]),
                     "level": str(r["Level"])})
    return rows


# ---- BrowseComp ---------------------------------------------------------------------------------------------------
def _derive_key(password: str, length: int) -> bytes:
    key = hashlib.sha256(password.encode()).digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    """The XOR scheme of the official BrowseComp release (simple-evals)."""
    data = base64.b64decode(ciphertext_b64)
    key = _derive_key(password, len(data))
    return bytes(a ^ b for a, b in zip(data, key)).decode()


def encrypt(plaintext: str, password: str) -> str:
    data = plaintext.encode()
    key = _derive_key(password, len(data))
    return base64.b64encode(bytes(a ^ b for a, b in zip(data, key))).decode()


def load_browsecomp(csv_path: str) -> List[Dict]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            rows.append({"qid": "bc{:04d}".format(i), "row": i, "question": decrypt(r["problem"], r["canary"]),
                         "answer": decrypt(r["answer"], r["canary"]), "level": r.get("problem_topic", "")})
    return rows


def fingerprint(question: str) -> str:
    text = unicodedata.normalize("NFKC", question or "").lower()
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", " ", text).strip().encode()).hexdigest()


def load_browsecomp_part(csv_path: str, subset_path: str, rest: bool = False) -> List[Dict]:
    """The questions whose row numbers are in the file (the fixed 300), or all the others."""
    with open(subset_path) as f:
        chosen = set(json.load(f)["rows"])
    return [r for r in load_browsecomp(csv_path) if (r["row"] in chosen) != rest]


# ---- OpenResearcher (training) ---------------------------------------------------------------------------------------
FORMAT_NOTE = re.compile(r"\s*You should follow the format instruction in the requestion strictly and wrap the final answer in \\boxed\{\}\.?")
FILE = re.compile(r"associated with this task|\battach(?:ed|ment)|\.(?:xlsx?|csv|pdf|docx?|pptx?|png|jpe?g|gif|mp3|mp4|wav|m4a|txt|json|jsonld|xml|py|zip|pdb)\b", re.I)
MAX_ANSWER_WORDS = 5


def clean_answer(answer: str) -> str:
    """Without \\boxed{...}, \\text{...}, escaped signs, quotation marks around it and a full stop at the end."""
    a = answer.strip()
    boxed = re.fullmatch(r"\$*\s*\\boxed\{(.*)\}\s*\$*\.?", a, re.S)
    a = re.sub(r"\\text(?:bf|it)?\{([^{}]*)\}", r"\1", boxed.group(1) if boxed else a)
    a = re.sub(r"\\([%$&#_])", r"\1", re.sub(r"\\[ ,;!]", " ", a))
    a = " ".join(a.split())
    a = a[:-1] if a.endswith(".") and not re.search(r"\b\w\.$", a) else a            # but not "Washington, D.C."
    quoted = re.fullmatch(r"[\"\u201c]([^\"\u201c\u201d]*)[\"\u201d]", a)
    return quoted.group(1) if quoted else a


def why_not(question: str, answer: str) -> str:
    """Why a question of OpenResearcher cannot be used, or "". The team searches English text, and what counts is the probability of
    exactly the reference answer, so that has to be short, as the answers of BrowseComp and GAIA are (93% have at most 5 words)."""
    if FILE.search(question):
        return "needs a file"
    if re.search(r"[\u0400-\u06ff\u0900-\u0eff\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]", question + answer):
        return "not in English"
    if not 1 <= len(answer.split()) <= MAX_ANSWER_WORDS:
        return "long answer"
    if answer.lower() in ("yes", "no", "true", "false"):
        return "yes or no"
    if re.search(r"\\|[=^{}]|\$[^$]*[a-zA-Z(][^$]*\$", question + " " + answer):
        return "formula"
    return ""


def openresearcher_questions(rows: Iterable[Dict]) -> Tuple[List[Dict], Dict[str, int]]:
    """rows with qid, question, answer -> the questions that can be used, each once, and how many were left out for which reason."""
    kept, left, seen = [], {}, set()
    for r in sorted(rows, key=lambda r: int(r["qid"])):
        question = FORMAT_NOTE.sub("", r["question"]).strip()
        answer = clean_answer(r["answer"])
        reason = why_not(question, answer) or ("asked before" if fingerprint(question) in seen else "")
        if reason:
            left[reason] = left.get(reason, 0) + 1
            continue
        seen.add(fingerprint(question))
        kept.append({"qid": str(r["qid"]), "question": question, "answer": answer})
    return kept, left


def held_out(qids: Sequence[str], n: int, seed: int) -> List[str]:
    """n of the questions, those with the smallest sha256("<seed>:<qid>")."""
    return sorted(qids, key=lambda q: hashlib.sha256("{}:{}".format(seed, q).encode()).hexdigest())[:n]
