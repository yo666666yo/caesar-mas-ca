"""Question sets. Every loader returns rows {"qid", "question", "answer", ...}.

Training      BrowseComp-Plus train split (parquet, as on the lab servers) or any JSONL with question / answer.
GAIA          validation metadata.parquet; by default only the questions without an attached file.
BrowseComp    the official encrypted CSV. The evaluation subset is n questions (300) chosen by a fixed seed with a
              hash ranking that does not depend on the Python version; the seed and the chosen row numbers are
              saved to a JSON file and reused afterwards. Questions that occur in the training split are excluded
              BEFORE the choice (BrowseComp-Plus is built from BrowseComp questions), and the count is recorded.
              Only row numbers are stored: the decrypted questions are never written to the repository.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence

BROWSECOMP_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({"qid": str(r.get("qid", r.get("id", i))), "question": r["question"],
                         "answer": str(r["answer"]), "level": str(r.get("level", ""))})
    return rows


def load_bcp_split(data_dir: str, split: str) -> List[Dict]:
    """BrowseComp-Plus: <data_dir>/echo_bcp_{train,test}.parquet with query_id, query, answer."""
    import pyarrow.parquet as pq

    tab = pq.read_table(os.path.join(data_dir, "echo_bcp_{}.parquet".format(split)),
                        columns=["query_id", "query", "answer"]).to_pylist()
    rows = [{"qid": str(r["query_id"]), "question": r["query"], "answer": str(r["answer"]), "level": ""}
            for r in tab]
    rows.sort(key=lambda x: (0, int(x["qid"])) if x["qid"].isdigit() else (1, x["qid"]))
    return rows


def fixed_sample(rows: Sequence[Dict], n: int, seed: int = 2027) -> List[Dict]:
    """The n rows with the smallest sha256('sample:<seed>:<qid>'): the same ones on every machine."""
    rank = lambda r: hashlib.sha256("sample:{}:{}".format(seed, r["qid"]).encode()).hexdigest()  # noqa: E731
    kept = {r["qid"] for r in sorted(rows, key=rank)[:n]}
    return [r for r in rows if r["qid"] in kept]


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


def choose_subset(rows: Sequence[Dict], n: int, seed: int, exclude_questions: Iterable[str] = ()) -> Dict:
    """Pick n rows by ranking sha256('<seed>:<row>'); rows whose question is in `exclude_questions` are removed
    first. Returns the record that is saved next to the results."""
    banned = {fingerprint(q) for q in exclude_questions}
    kept = [r for r in rows if fingerprint(r["question"]) not in banned]
    if len(kept) < n:
        raise ValueError("only {} questions left after the exclusion, {} requested".format(len(kept), n))
    ranked = sorted(kept, key=lambda r: hashlib.sha256("{}:{}".format(seed, r["row"]).encode()).hexdigest())
    chosen = sorted(r["row"] for r in ranked[:n])
    return {"benchmark": "BrowseComp", "n": n, "seed": seed, "total_rows": len(rows),
            "excluded_as_training_overlap": len(rows) - len(kept), "rows": chosen}


def browsecomp_subset(csv_path: str, subset_path: str, n: int = 300, seed: int = 2027,
                      exclude_questions: Optional[Iterable[str]] = None) -> List[Dict]:
    """Load the saved subset, or create and save it on first use."""
    rows = load_browsecomp(csv_path)
    if os.path.exists(subset_path):
        with open(subset_path) as f:
            record = json.load(f)
    else:
        record = choose_subset(rows, n, seed, exclude_questions or ())
        os.makedirs(os.path.dirname(os.path.abspath(subset_path)), exist_ok=True)
        with open(subset_path, "w") as f:
            json.dump(record, f, indent=1)
    wanted = set(record["rows"])
    picked = [r for r in rows if r["row"] in wanted]
    if exclude_questions is not None:
        banned = {fingerprint(q) for q in exclude_questions}
        overlap = [r["qid"] for r in picked if fingerprint(r["question"]) in banned]
        if overlap:
            raise ValueError("saved subset contains {} training questions, e.g. {}".format(len(overlap), overlap[:3]))
    return picked
