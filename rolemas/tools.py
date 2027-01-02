"""Search tools for the Workers. All share one interface:

    search(queries, k)          -> per query a list of {"docid", "title", "text"}
    open(ids, words)            -> per id the text of that document / page, or None
    open_logged(ids, words)     -> per id the same and what is recorded about it, above all its "outcome": for the v2 protocol

In the v2 protocol (team.py) the tools have numbered_web = True, and a Worker sees and opens hits by number.

DeepSeekTools   the live web (GAIA, BrowseComp) through the Search and Fetch services of DeepSeek; same key as the judge
NumberedDeepSeekTools   the same for the v2 protocol
TavilyTools     the same through Tavily (--search tavily), only v1; teams that are compared must use the same service
CorpusTools     the offline search engine of the training (rolemas/corpus.py): a fixed corpus of 15 million web documents
StaticTools     a dictionary; for tests and dry runs

Everything from the web passes the filter of leaks.py first: pages with the questions of the benchmarks are never shown to a team.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .leaks import the_filter

AGENT = {"User-Agent": "rolemas/1.0"}   # some services turn the default of urllib away


class ServiceError(RuntimeError):
    """A web service does not answer any more. What has been finished so far is on disk; the same command goes on from there."""


def _post(url: str, body: Dict, key: str, timeout: float) -> Dict:
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key, **AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read())


def plain_text(markdown: Optional[str]) -> str:
    """Without images and without the addresses of links, which would use up the words that a Worker is shown."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", markdown or "")
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).strip()


def shorten(text: str, tokens: int = 200) -> str:
    """About so many tokens of a text: four letters, or one digit, or one character of another alphabet each. Lengths are otherwise
    given in words, and a table of numbers or a text without spaces would push the other hits out of what a Worker is shown."""
    left = float(tokens)
    for i, c in enumerate(text):
        left -= 1.0 if c.isdigit() or c > "\x7f" else 0.25
        if left < 0:
            return text[:i]
    return text


def same_page(url: str) -> str:
    """What the addresses of one page have in common, whatever their protocol, escapes, mobile version or section."""
    parts = urllib.parse.urlsplit(urllib.parse.unquote(url))
    return (parts.netloc.replace(".m.", ".") + parts.path.replace(" ", "_").rstrip("/")).lower()


class WebTools:
    """A web search service. The key is read from the environment and never written to disk, logs or argv. Every answer is cached on
    disk by its request, so a rerun of an evaluation sends no new requests, and every team that shares the cache directory sees the
    same pages. When the service refuses the key or the account is empty, the program stops: searches without results would look
    like mistakes of the team.

    A page that gives a question of the benchmarks away is dropped before the hits are chosen and before anything is cached. The version
    of the filter is a part of every key, so an answer that was cached with another filter, or with none, is never used."""

    name = key_env = ""
    refuses: Dict[int, str] = {}        # status codes after which no other request can succeed

    def __init__(self, cache_dir: str, timeout: float = 60.0, retries: int = 6, workers: int = 8, max_requests: int = 0):
        """max_requests: stop when the cache holds this many answers, from all programs that share it (0: no limit)."""
        self.key = os.environ.get(self.key_env, "")
        if not self.key:
            raise RuntimeError("environment variable {} is not set".format(self.key_env))
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.timeout, self.retries, self.workers = timeout, retries, workers
        self.leaks = the_filter()
        self.stats = {"search_requests": 0, "open_requests": 0, "cache_hits": 0, "failures": 0, "searches_with_dropped_hits": 0,
                      "dropped_hits_address": 0, "dropped_hits_question": 0, "dropped_hits_page": 0, "dropped_hits_name": 0, "dropped_hits_log": 0,
                      "dropped_pages": 0}
        self.max_requests, self.answers, self.failed_in_a_row, self.stopped = max_requests, self._count(), 0, ""
        self.searched = self.found = 0

    def _ask(self, kind: str, arg: List) -> Dict:
        """One request. For a search [query, k]: {"hits": the best k, "dropped": [[address, why], ...]}; for the page [url]: {"text": ...,
        "dropped": why or ""}."""
        raise NotImplementedError

    def _choose(self, results: Sequence[Dict], k: int, texts: Callable[[Dict], Tuple[str, str]], keep: Callable = None) -> Dict:
        """The first k results that are neither leaks nor copies of each other. texts: of a result, what a Worker is shown and all the text
        that came with it. If one part of a page gives a question away, its other parts are dropped too: they may hold the answer. keep:
        called with the address and the whole text of every hit that is chosen."""
        read = [texts(r) for r in results]
        why = [self.leaks.reason(r["url"], r.get("title"), shown, page) for r, (shown, page) in zip(results, read)]
        told = {r["url"].split("#")[0] for r, w in zip(results, why) if w == "question"}
        why = [w or ("page" if r["url"].split("#")[0] in told else "") for r, w in zip(results, why)]
        hits: List[Dict] = []
        for r, w, (shown, page) in zip(results, why, read):
            if w or len(hits) == k or any(shown == h["text"] for h in hits):
                continue
            hits.append({"docid": r["url"], "title": r.get("title") or "", "text": shown})
            if keep and page:
                keep(r["url"], page)
        return {"hits": hits, "dropped": [[r["url"], w] for r, w in zip(results, why) if w]}

    def _page(self, url: str, text: Optional[str]) -> Dict:
        why = self.leaks.reason(url, text)
        return {"text": "" if why else plain_text(text), "dropped": why}

    def _file(self, kind: str, arg: List, suffix: str = ".json") -> Path:
        key = [self.name + "+" + self.leaks.version, kind, arg]
        return self.cache / (hashlib.sha256(json.dumps(key).encode()).hexdigest() + suffix)

    @staticmethod
    def _write(f: Path, value) -> None:
        tmp = f.with_suffix(".tmp{}-{}".format(os.getpid(), threading.get_ident()))
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(f)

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

    def _answer(self, kind: str, arg: List) -> Dict:
        nothing = {"hits": [], "dropped": []} if kind == "search" else {"text": "", "dropped": ""}
        f = self._file(kind, arg)
        if f.exists():
            self.stats["cache_hits"] += 1
            return json.loads(f.read_text())
        self._check_limit()
        error = ""
        for attempt in range(self.retries):
            try:
                self.stats[kind + "_requests"] += 1
                value = self._ask(kind, arg)
            except urllib.error.HTTPError as exc:
                error = "HTTP {}".format(exc.code)
                if exc.code in self.refuses:
                    self._stop("{}: {} (HTTP {})".format(self.name, self.refuses[exc.code], exc.code))
                if exc.code in (400, 404, 413, 422):            # this query or address is not accepted, now or later
                    break
                after = (exc.headers or {}).get("Retry-After") or ""
                time.sleep(min(60.0, float(after)) if after.isdigit() else 2.0 ** attempt)
                continue
            except Exception as exc:  # noqa: BLE001 - timeouts, broken connections, answers in another format
                error = type(exc).__name__
                time.sleep(2.0 ** attempt)
                continue
            self._write(f, value)
            self.answers += 1
            self.failed_in_a_row = 0
            if kind == "search":
                self.searched, self.found = self.searched + 1, self.found + bool(value["hits"] or value["dropped"])
                if self.searched >= 50 and not self.found:
                    self._stop("{}: {} searches in a row found nothing at all".format(self.name, self.searched))
            return value
        self.stats["failures"] += 1                             # a single failure behaves like an empty result
        self.failed_in_a_row += 1
        if self.failed_in_a_row >= 20:
            self._stop("{}: {} requests in a row failed, the last one with {}".format(self.name, self.failed_in_a_row, error))
        return nothing

    def _read(self, url: str) -> Dict:
        if not re.match(r"^https?://", url or ""):
            return {"text": "", "dropped": ""}
        return {"text": "", "dropped": "address"} if self.leaks.address(url) else self._answer("open", [url])

    def _each_once(self, get, args: Sequence[str]) -> List:
        """get() of every argument, many at a time; an argument that occurs twice is asked for once."""
        once = list(dict.fromkeys(args))
        with ThreadPoolExecutor(self.workers) as ex:
            found = dict(zip(once, ex.map(get, once)))
        return [found[a] for a in args]

    def search(self, queries: Sequence[str], k: int) -> List[List[Dict]]:
        answers = self._each_once(lambda q: self._answer("search", [q, k]) if q.strip() else {"hits": [], "dropped": []}, queries)
        for dropped in (a["dropped"] for a in answers if a["dropped"]):
            self.stats["searches_with_dropped_hits"] += 1
            for _, why in dropped:
                self.stats["dropped_hits_" + why] += 1
        return [a["hits"] for a in answers]

    def open(self, ids: Sequence[str], words: int) -> List[Optional[str]]:
        pages = self._each_once(self._read, ids)
        self.stats["dropped_pages"] += sum(bool(p["dropped"]) for p in pages)
        return [" ".join(p["text"].split()[:words]) if p["text"] else None for p in pages]


class DeepSeekTools(WebTools):
    """https://api-docs.deepseek.com/guides/search/. A hit is a part of a page, up to some 3,000 words. The Worker is shown the
    "summary", which consists of sentences that the service picks from the page for the query (tried on 2026-12-21: 97% of it stands in
    the page word for word, and it holds the answer more often than the passage with the most words of the query). It can open
    the hit, which needs no other request, because the text of the page comes with it."""

    name, key_env = "deepseek", "DEEPSEEK_API_KEY"
    refuses = {401: "it does not accept the key", 402: "the account has no balance left"}
    URL = "https://api.deepseek.com/v1/tools/"
    KEEP = 1000                         # words of a hit that are kept for opening it
    # Results to ask for, so that enough are left after the filter. A search costs the same with any number up to 50 (documentation of
    # 2027-01-01); the second, larger one is only sent, and paid, when the first did not leave enough.
    COUNTS = (20, 50)

    def _hits(self, query: str, count: int) -> List[Dict]:
        body = {"query": query[:10000], "count": count, "need_content": True}
        return _post(self.URL + "search", body, self.key, self.timeout)["results"]

    def _ask(self, kind, arg):
        if kind == "open":
            try:
                return self._page(arg[0], _post(self.URL + "fetch", {"url": arg[0]}, self.key, self.timeout)["content"])
            except urllib.error.HTTPError as exc:
                if exc.code not in (403, 404):
                    raise
                return self._look_up(arg[0])
        query, k = arg
        for count in self.COUNTS:
            if count != self.COUNTS[0]:
                self.stats["search_requests"] += 1              # the first one is counted by _answer
            results = self._hits(query, count)
            chosen = self._choose(results, k, self._texts, self._keep)
            if len(chosen["hits"]) == k or len(results) < count:
                break
        return chosen

    @staticmethod
    def _texts(r: Dict) -> Tuple[str, str]:
        page = plain_text(r.get("content"))
        return shorten(plain_text(r.get("summary")) or page), page

    def _look_up(self, url: str) -> Dict:
        """The Fetch service cannot read some sites, Wikipedia among them, but the Search service knows their pages."""
        parts = urllib.parse.urlsplit(urllib.parse.unquote(url))
        words = re.sub(r"[\W_]+", " ", parts.path.rstrip("/").rsplit("/", 1)[-1]).strip()
        found = self._hits("site:{} {}".format(parts.netloc.replace(".m.", "."), words), 10) if words else []
        same = [self._page(r["url"], r.get("content")) for r in found if same_page(r["url"]) == same_page(url)]
        return next((p for p in same if p["dropped"]), same[0] if same else {"text": "", "dropped": ""})

    def _keep(self, url: str, page: str) -> None:
        for u in {url, url.split("#")[0]}:                      # a Worker may leave out the number of the part
            f = self._file("open", [u], ".page")
            if not f.exists():
                self._write(f, " ".join(page.split()[:self.KEEP]))

    def _read(self, url):
        f = self._file("open", [url], ".page")
        return {"text": json.loads(f.read_text()), "dropped": ""} if f.exists() else super()._read(url)


class NumberedDeepSeekTools(DeepSeekTools):
    """The services and the cache of DeepSeekTools for the v2 protocol (--numbered-web-v2): a Worker opens a hit by its number, and it is
    recorded how every page was read. That is the text that came with the hit; a page without it is fetched, and one that cannot be
    fetched is looked up with the Search service. To read pages in another way, replace `page`."""

    numbered_web = True

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.address: Dict[str, str] = {}   # tidy address -> the one that the service gave, by which the cache knows the page

    @staticmethod
    def canonical_url(url: str) -> str:
        """One address for one hit; ValueError if it is none. The number behind "#" says which part of the page the hit is, so it stays."""
        u = urllib.parse.urlsplit(re.sub(r"\s", "%20", url.strip()))
        if u.scheme not in ("http", "https") or not u.hostname or u.username is not None or u.password is not None or len(url) > 2000:
            raise ValueError("not the address of a page")
        return urllib.parse.urlunsplit((u.scheme, u.netloc.lower(), u.path or "/", u.query, u.fragment if u.fragment.isdigit() else ""))

    def search(self, queries, k):
        out: List[List[Dict]] = []
        for hits in super().search(queries, k):
            out.append([])
            for h in hits:
                try:
                    url = self.canonical_url(h["docid"])
                except ValueError:
                    continue
                self.address.setdefault(url, h["docid"])
                out[-1].append(dict(h, docid=url))
        return out

    def page(self, url: str) -> Tuple[Dict, str, bool]:
        """({"text": of a page or "", "dropped": why it must not be shown or ""}, how it was read, whether it was there already). Every
        answer has to pass the filter (_page) and to be kept in the cache directory, so that all teams that are compared read the same."""
        url = self.address.get(url, url)
        how = "search_page" if self._file("open", [url], ".page").exists() else "page"
        there = how == "search_page" or self._file("open", [url]).exists()
        return self._read(url), how, there

    def open_logged(self, ids: Sequence[str], words: int) -> List[Tuple[Optional[str], Dict]]:
        """Per id its text, or None, and what is recorded about it. outcome: search_page (the text came with a hit), page or unavailable."""
        out, seen = [], set()
        for url, (page, outcome, there) in zip(ids, self._each_once(self.page, ids)):
            text, why = page["text"], page["dropped"]
            outcome, again = outcome if text else "unavailable", url in seen
            seen.add(url)
            self.stats["dropped_pages"] += bool(why)
            if not again:
                self.stats["open_" + outcome] = self.stats.get("open_" + outcome, 0) + 1
            asked = [] if there or again else [dict(attempt=1, outcome=outcome, http=0, status=0, tool_error=False, rid="", retryable=False)]
            out.append((" ".join(text.split()[:words]) if text else None,
                        dict(outcome=outcome, cache=there, merged=again, doc=hashlib.sha256(url.encode()).hexdigest()[:24], attempts=asked,
                             **({"dropped": why} if why else {}))))
        return out


class TavilyTools(WebTools):
    """https://docs.tavily.com, basic search and extract."""

    name, key_env = "tavily", "TAVILY_API_KEY"
    refuses = {401: "it does not accept the key", 432: "the key or its plan has no credits left",
               433: "the pay-as-you-go limit of the account is reached"}

    def _ask(self, kind, arg):
        if kind == "open":
            results = _post("https://api.tavily.com/extract", {"urls": arg, "format": "text"}, self.key, self.timeout)["results"]
            return self._page(arg[0], results[0].get("raw_content") if results else "")
        body = {"query": arg[0][:1500], "max_results": 20, "search_depth": "basic"}        # the most that it returns; some are dropped
        found = _post("https://api.tavily.com/search", body, self.key, self.timeout)["results"]
        return self._choose(found, arg[1], lambda r: (r.get("content") or "", ""))


class OfflineTools:
    """Documents that do not change. numbered: for the v2 protocol."""

    def __init__(self, numbered: bool = False):
        self.numbered_web = numbered
        self.stats = {"searches": 0, "opens": 0}

    def open_logged(self, ids: Sequence[str], words: int) -> List[Tuple[Optional[str], Dict]]:
        return [(text, {"outcome": "page" if text else "unavailable"}) for text in self.open(ids, words)]


class CorpusTools(OfflineTools):
    """The offline search engine of the training. It is a program of its own that runs next to the training (rolemas/corpus.py), because
    all processes of the training share it. address: of that program, like 127.0.0.1:8765."""

    PATIENCE = 120.0                    # seconds until an engine that does not answer is given up

    def __init__(self, address: str, numbered: bool = False):
        super().__init__(numbered)
        self.address = address

    def _ask(self, body: Dict):
        from .corpus import ask

        end = time.time() + self.PATIENCE
        while True:
            try:
                return ask(self.address, body)
            except Exception as exc:  # noqa: BLE001 - it is gone, or it reports an error, such as a lack of GPU memory
                if time.time() > end:
                    raise ServiceError("the search engine at {} does not answer: {!r}".format(self.address, exc))
            time.sleep(2.0)

    def search(self, queries: Sequence[str], k: int) -> List[List[Dict]]:
        self.stats["searches"] += len(queries)
        return self._ask({"queries": list(queries), "k": k})

    def open(self, ids: Sequence[str], words: int) -> List[Optional[str]]:
        self.stats["opens"] += len(ids)
        return self._ask({"open": list(ids), "words": words})


class StaticTools(OfflineTools):
    """search() returns the documents whose text shares the most words with the query; open() returns a document."""

    def __init__(self, docs: Dict[str, str], numbered: bool = False):
        super().__init__(numbered)
        self.docs = dict(docs)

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
