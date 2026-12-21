"""Search tools for the Workers. All share one interface:

    search(queries, k)   -> per query a list of {"docid", "title", "text"}
    open(ids, words)     -> per id the text of that document / page, or None

TavilyTools   live web (GAIA, BrowseComp). The key is read from the environment variable TAVILY_API_KEY and is never
              written to disk, logs or argv. Every response is cached on disk by (endpoint, argument), so a rerun of
              an evaluation sends no new requests and every arm that shares the cache directory sees the same pages.
BM25Tools     a fixed local corpus (training on BrowseComp-Plus), fully offline.
StaticTools   a dictionary; for tests and dry runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

TAVILY_KEY_ENV = "TAVILY_API_KEY"
TAVILY_SEARCH = "https://api.tavily.com/search"
TAVILY_EXTRACT = "https://api.tavily.com/extract"


def _post(url: str, body: Dict, key: str, timeout: float) -> Dict:
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read())


class TavilyTools:
    def __init__(self, cache_dir: str, timeout: float = 30.0, retries: int = 3, workers: int = 8,
                 search_depth: str = "basic"):
        self.key = os.environ.get(TAVILY_KEY_ENV, "")
        if not self.key:
            raise RuntimeError("environment variable {} is not set".format(TAVILY_KEY_ENV))
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.timeout, self.retries, self.workers, self.search_depth = timeout, retries, workers, search_depth
        self.stats = {"search_requests": 0, "open_requests": 0, "cache_hits": 0, "failures": 0}

    def _cached(self, kind: str, arg, fetch):
        name = hashlib.sha256(json.dumps(["tavily", kind, arg]).encode()).hexdigest()
        f = self.cache / (name + ".json")
        if f.exists():
            self.stats["cache_hits"] += 1
            return json.loads(f.read_text())
        for attempt in range(self.retries):
            try:
                self.stats[kind + "_requests"] += 1
                value = fetch()
                tmp = f.with_suffix(".tmp{}".format(os.getpid()))
                tmp.write_text(json.dumps(value, ensure_ascii=False))
                tmp.replace(f)
                return value
            except Exception:  # noqa: BLE001 - a failed request behaves like an empty result
                time.sleep(2 ** attempt)
        self.stats["failures"] += 1
        return None

    def _search_one(self, query: str, k: int) -> List[Dict]:
        def fetch():
            d = _post(TAVILY_SEARCH, {"query": query, "max_results": k, "search_depth": self.search_depth},
                      self.key, self.timeout)
            return [{"docid": r.get("url", ""), "title": r.get("title", ""), "text": r.get("content", "")}
                    for r in d.get("results", [])][:k]
        return self._cached("search", [query, k], fetch) or []

    def _open_one(self, url: str) -> Optional[str]:
        if not re.match(r"^https?://", url or ""):
            return None

        def fetch():
            d = _post(TAVILY_EXTRACT, {"urls": [url], "format": "text"}, self.key, max(self.timeout, 60.0))
            results = d.get("results", [])
            return results[0].get("raw_content", "") if results else ""
        return self._cached("open", [url], fetch) or None

    def search(self, queries: Sequence[str], k: int) -> List[List[Dict]]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda q: self._search_one(q, k), queries))

    def open(self, ids: Sequence[str], words: int) -> List[Optional[str]]:
        with ThreadPoolExecutor(self.workers) as ex:
            pages = list(ex.map(self._open_one, ids))
        return [" ".join(p.split()[:words]) if p else None for p in pages]


class BM25Tools:
    """BM25 over a fixed corpus, built by `python -m rolemas.tools build --corpus <dir of parquet> --out <index>`.
    Tokenisation: lower case, split on non-alphanumerics, no stemming. A hit shows the window of the document with
    the most distinct query terms; open() returns the document from its beginning."""

    TOKEN = re.compile(r"[a-z0-9]+")
    WINDOW, STRIDE = 120, 60

    def __init__(self, index_dir: str):
        import bm25s
        import numpy as np

        self.model = bm25s.BM25.load(os.path.join(index_dir, "bm25"), mmap=True)
        with open(os.path.join(index_dir, "docids.json")) as f:
            self.docids = json.load(f)
        self.texts = np.load(os.path.join(index_dir, "texts.npy"), allow_pickle=True)
        with open(os.path.join(index_dir, "vocab.json")) as f:
            self.vocab = json.load(f)
        self.row = {d: i for i, d in enumerate(self.docids)}
        self.cache: Dict[str, List[Dict]] = {}
        self.stats = {"searches": 0, "opens": 0}

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        return cls.TOKEN.findall((text or "").lower())

    @staticmethod
    def split_front_matter(text: str):
        """(title, body) from the corpus format '---\\ntitle: ...\\n---\\nbody'."""
        title, body = "", text or ""
        if body.startswith("---"):
            end = body.find("\n---", 3)
            if end > 0:
                head, body = body[3:end], body[end + 4:]
                for line in head.splitlines():
                    if line.lower().startswith("title:"):
                        title = line.split(":", 1)[1].strip()
        return title, body.strip()

    @classmethod
    def best_window(cls, body: str, query_terms: set) -> str:
        words = body.split()
        if len(words) <= cls.WINDOW:
            return " ".join(words)
        lowered = [set(cls.TOKEN.findall(w.lower())) for w in words]
        starts = list(range(0, len(words) - cls.WINDOW + 1, cls.STRIDE))
        if starts[-1] != len(words) - cls.WINDOW:
            starts.append(len(words) - cls.WINDOW)
        best, best_score = 0, -1
        for s in starts:
            seen = set()
            for toks in lowered[s:s + cls.WINDOW]:
                seen |= toks & query_terms
            if len(seen) > best_score:
                best, best_score = s, len(seen)
        return " ".join(words[best:best + cls.WINDOW])

    def search(self, queries: Sequence[str], k: int) -> List[List[Dict]]:
        todo = [q for q in dict.fromkeys(queries) if q not in self.cache]
        ids = [[self.vocab[t] for t in self.tokenize(q) if t in self.vocab] for q in todo]
        for q, x in zip(todo, ids):
            if not x:
                self.cache[q] = []
        nonempty = [i for i, x in enumerate(ids) if x]
        if nonempty:
            docs, scores = self.model.retrieve([ids[i] for i in nonempty], k=k, show_progress=False, n_threads=4)
            for row, i in enumerate(nonempty):
                terms = set(self.tokenize(todo[i]))
                hits = []
                for d, sc in zip(docs[row], scores[row]):
                    if sc <= 0:
                        continue
                    title, body = self.split_front_matter(str(self.texts[int(d)]))
                    hits.append({"docid": self.docids[int(d)], "title": title, "score": float(sc),
                                 "text": self.best_window(body, terms)})
                self.cache[todo[i]] = hits
        self.stats["searches"] += len(queries)
        out = [self.cache[q] for q in queries]
        if len(self.cache) > 200_000:
            self.cache.clear()
        return out

    def open(self, ids: Sequence[str], words: int) -> List[Optional[str]]:
        self.stats["opens"] += len(ids)
        out: List[Optional[str]] = []
        for d in ids:
            i = self.row.get(str(d).strip())
            if i is None:
                out.append(None)
                continue
            title, body = self.split_front_matter(str(self.texts[i]))
            out.append(" ".join((title + ". " + body).split()[:words]))
        return out


class StaticTools:
    """search() returns the documents whose text shares the most words with the query; open() returns a document."""

    def __init__(self, docs: Dict[str, str]):
        self.docs = dict(docs)
        self.stats = {"searches": 0, "opens": 0}

    def search(self, queries: Sequence[str], k: int) -> List[List[Dict]]:
        self.stats["searches"] += len(queries)
        out = []
        for q in queries:
            terms = set(q.lower().split())
            ranked = sorted(self.docs.items(), key=lambda kv: -len(terms & set(kv[1].lower().split())))
            out.append([{"docid": d, "title": d, "text": t} for d, t in ranked[:k]
                        if terms & set(t.lower().split())])
        return out

    def open(self, ids: Sequence[str], words: int) -> List[Optional[str]]:
        self.stats["opens"] += len(ids)
        return [" ".join(self.docs[d].split()[:words]) if d in self.docs else None for d in ids]


def build_bm25(corpus_dir: str, out_dir: str) -> None:
    import glob

    import bm25s
    import numpy as np
    import pyarrow.parquet as pq

    docids, texts = [], []
    for f in sorted(glob.glob(os.path.join(corpus_dir, "*.parquet"))):
        t = pq.read_table(f, columns=["docid", "text"])
        docids += [str(x) for x in t.column("docid").to_pylist()]
        texts += t.column("text").to_pylist()
    vocab: Dict[str, int] = {}
    corpus_ids = [[vocab.setdefault(tok, len(vocab)) for tok in BM25Tools.tokenize(text)] for text in texts]
    model = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
    model.index((corpus_ids, vocab), show_progress=True)
    os.makedirs(out_dir, exist_ok=True)
    model.save(os.path.join(out_dir, "bm25"))
    with open(os.path.join(out_dir, "docids.json"), "w") as f:
        json.dump(docids, f)
    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    np.save(os.path.join(out_dir, "texts.npy"), np.array(texts, dtype=object), allow_pickle=True)
    print(json.dumps({"docs": len(docids), "vocab": len(vocab)}))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the BM25 index of a corpus")
    b.add_argument("--corpus", required=True)
    b.add_argument("--out", required=True)
    q = sub.add_parser("query", help="try one query against an index")
    q.add_argument("--index", required=True)
    q.add_argument("text")
    args = ap.parse_args()
    if args.cmd == "build":
        build_bm25(args.corpus, args.out)
    else:
        for hit in BM25Tools(args.index).search([args.text], 5)[0]:
            print(hit["docid"], round(hit["score"], 2), hit["title"], "|", hit["text"][:200])
