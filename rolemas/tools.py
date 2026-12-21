"""Search tools for the Workers. All share one interface:

    search(queries, k)   -> per query a list of {"docid", "title", "text"}
    open(ids, words)     -> per id the text of that document / page, or None

TavilyTools   live web (GAIA, BrowseComp). The key is read from the environment variable TAVILY_API_KEY and is never
              written to disk, logs or argv. Every response is cached on disk by (endpoint, argument), so a rerun of
              an evaluation sends no new requests and every arm that shares the cache directory sees the same pages.
              When the key is refused or out of credits, the program stops: searches without results would look like
              mistakes of the team.
BM25Tools     a fixed local corpus (training on BrowseComp-Plus), fully offline.
StaticTools   a dictionary; for tests and dry runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

TAVILY_KEY_ENV = "TAVILY_API_KEY"
TAVILY_SEARCH = "https://api.tavily.com/search"
TAVILY_EXTRACT = "https://api.tavily.com/extract"
MAX_QUERY = 1500                        # characters of a query that Tavily accepts
AGENT = {"User-Agent": "rolemas/1.0"}   # some services turn the default of urllib away
TAVILY_REFUSES = {401: "it does not accept the key", 432: "the key or its plan has no credits left",
                  433: "the pay-as-you-go limit of the account is reached"}


class ServiceError(RuntimeError):
    """A web service does not answer any more. What has been finished so far is on disk; the same command goes on from there."""


def _post(url: str, body: Dict, key: str, timeout: float) -> Dict:
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key, **AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read())


class TavilyTools:
    def __init__(self, cache_dir: str, timeout: float = 30.0, retries: int = 6, workers: int = 8,
                 search_depth: str = "basic", max_requests: int = 0):
        """max_requests: stop when the cache holds this many answers, from all programs that share it (0: no limit)."""
        self.key = os.environ.get(TAVILY_KEY_ENV, "")
        if not self.key:
            raise RuntimeError("environment variable {} is not set".format(TAVILY_KEY_ENV))
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.timeout, self.retries, self.workers, self.search_depth = timeout, retries, workers, search_depth
        self.stats = {"search_requests": 0, "open_requests": 0, "cache_hits": 0, "failures": 0}
        self.max_requests, self.answers, self.failed_in_a_row, self.stopped = max_requests, self._count(), 0, ""

    def _count(self) -> int:
        return sum(e.name.endswith(".json") for e in os.scandir(self.cache))

    def _stop(self, why: str) -> None:
        """No more requests, also not by the threads that are still running."""
        self.stopped = why
        raise ServiceError(why)

    def _check_limit(self) -> None:
        if self.stopped:
            self._stop(self.stopped)
        if self.max_requests and self.answers % 100 == 0:
            self.answers = self._count()                        # other programs may have added some
        if self.max_requests and self.answers >= self.max_requests:
            self._stop("the limit of {} web requests is reached (--max-requests)".format(self.max_requests))

    def _cached(self, kind: str, arg, fetch, nothing):
        name = hashlib.sha256(json.dumps(["tavily", kind, arg]).encode()).hexdigest()
        f = self.cache / (name + ".json")
        if f.exists():
            self.stats["cache_hits"] += 1
            return json.loads(f.read_text())
        self._check_limit()
        error = ""
        for attempt in range(self.retries):
            try:
                self.stats[kind + "_requests"] += 1
                value = fetch()
            except urllib.error.HTTPError as exc:
                error = "HTTP {}".format(exc.code)
                if exc.code in TAVILY_REFUSES:
                    self._stop("Tavily: {} (HTTP {})".format(TAVILY_REFUSES[exc.code], exc.code))
                if exc.code in (400, 404, 422):                 # this query or address is not accepted, now or later
                    break
                after = (exc.headers or {}).get("Retry-After") or ""
                time.sleep(min(60.0, float(after)) if after.isdigit() else 2.0 ** attempt)
                continue
            except Exception as exc:  # noqa: BLE001 - timeouts, broken connections
                error = type(exc).__name__
                time.sleep(2.0 ** attempt)
                continue
            tmp = f.with_suffix(".tmp{}-{}".format(os.getpid(), threading.get_ident()))
            tmp.write_text(json.dumps(value, ensure_ascii=False))
            tmp.replace(f)
            self.answers += 1
            self.failed_in_a_row = 0
            return value
        self.stats["failures"] += 1                             # a single failure behaves like an empty result
        self.failed_in_a_row += 1
        if self.failed_in_a_row >= 20:
            self._stop("Tavily: {} requests in a row failed, the last one with {}".format(self.failed_in_a_row, error))
        return nothing

    def _search_one(self, query: str, k: int) -> List[Dict]:
        def fetch():
            d = _post(TAVILY_SEARCH, {"query": query[:MAX_QUERY], "max_results": k, "search_depth": self.search_depth},
                      self.key, self.timeout)
            return [{"docid": r.get("url", ""), "title": r.get("title", ""), "text": r.get("content", "")}
                    for r in d.get("results", [])][:k]
        return self._cached("search", [query, k], fetch, []) if query.strip() else []

    def _open_one(self, url: str) -> Optional[str]:
        if not re.match(r"^https?://", url or ""):
            return None

        def fetch():
            d = _post(TAVILY_EXTRACT, {"urls": [url], "format": "text"}, self.key, max(self.timeout, 60.0))
            results = d.get("results", [])
            return results[0].get("raw_content", "") if results else ""
        return self._cached("open", [url], fetch, "") or None

    def _each_once(self, get, args: Sequence[str]) -> List:
        """get() of every argument, many at a time; an argument that occurs twice is asked for once."""
        once = list(dict.fromkeys(args))
        with ThreadPoolExecutor(self.workers) as ex:
            found = dict(zip(once, ex.map(get, once)))
        return [found[a] for a in args]

    def search(self, queries: Sequence[str], k: int) -> List[List[Dict]]:
        return self._each_once(lambda q: self._search_one(q, k), queries)

    def open(self, ids: Sequence[str], words: int) -> List[Optional[str]]:
        return [" ".join(p.split()[:words]) if p else None for p in self._each_once(self._open_one, ids)]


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
