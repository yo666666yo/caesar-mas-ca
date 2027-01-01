"""Keeps the benchmarks out of what a team reads on the web.

Questions of BrowseComp and GAIA stand on public pages together with their answers: copies of the data sets, and logs of other systems that
were evaluated on them. A search for the words of a question finds these pages, and then a team only has to copy. So every web tool of
the evaluation (tools.py) drops a page, before the hits that a Worker sees are chosen, if

    address    it is in data/leak_sources.txt: Hugging Face as a whole, single repositories, papers that print questions, ...
    question   its text has a good part of one question: at least SHARE of the pieces of 8 words in a row that the question consists of,
    name       it mentions BrowseComp. No question is about it, and such pages print questions also in translation or in other words, which
               the pieces do not find.

The questions themselves are not in the repository, only a number for each piece (data/leak_questions.json, from all 1,266 questions of
BrowseComp and all 165 of the validation set of GAIA). Pieces that lie in a long quotation do not count: the page that is quoted has them
too, and it may be what the question asks for.

Both files and the rule are the same for all teams and do not change during a run: `version` names them, it is a part of the key of every
cached answer and is written into the results.

    python -m rolemas.leaks scan <cache> [--out drops.jsonl]           what the filter drops in a cache that was made without it
    python -m rolemas.leaks build --browsecomp <csv> --gaia <parquet>  writes data/leak_questions.json
"""
from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import html
import json
import math
import os
import re
import sys
import urllib.parse
import zlib
from array import array
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

DATA = Path(__file__).resolve().parent.parent / "data"
PIECE = 8               # words in a row
SHARE, LEAST = 0.3, 3   # of the pieces of a question; of short questions at least so many, or all
NAME = re.compile(r"b ?rowse(?:c ?omp|[\s_*\-\u2010-\u2015]{1,3}c ?omp(?![a-z]))", re.I)      # also as "B ROWSE C OMP", as PDF files have it
QUOTED = re.compile(r'"([^"]{40,})"|\u201c([^\u201d]{40,})\u201d|\u2018([^\u2019]{40,})\u2019')


def words(text: str) -> bytes:
    """The words of a text with one space between them. Escapes of JSON and HTML are undone: many of the pages are raw data files."""
    if "\\" in text:
        text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
        text = re.sub(r"\\[nrt\"'/\\]", " ", text)
    if "&" in text:
        text = html.unescape(text)
    return " ".join(re.findall(r"[a-z0-9]+", text.lower())).encode()


def pieces(text: Optional[str]) -> Set[int]:
    """One number for every 8 words in a row."""
    line = memoryview(words(text or ""))
    begins = [0] + [m.end() for m in re.finditer(b" ", line)]
    ends = [b - 1 for b in begins[1:]] + [len(line)]
    return {zlib.crc32(line[b:e]) for b, e in zip(begins, ends[PIECE - 1:])}


def of_question(question: str) -> Set[int]:
    """The pieces of a question that lie outside of long quotations; all of them if hardly any is left."""
    every = pieces(question)
    quoted: Set[int] = set()
    for found in QUOTED.findall(question):
        quoted |= pieces(max(found, key=len))
    return every - quoted if len(every - quoted) >= 2 * PIECE else every


class Source:
    """One line of data/leak_sources.txt."""

    def __init__(self, line: str):
        kind, name = line.split(None, 1)
        self.hint = name.lower()
        end = r"(?![\w.-])"
        if kind == "site":                                      # with everything below it, also inside the address of a proxy
            self.rule = re.compile(r"(?:^|[/.@=:])" + re.escape(self.hint) + end)
        elif kind == "repo":                                    # owner/name on GitHub, its raw files and its mirrors
            owner, repo = self.hint.split("/")
            self.rule = re.compile(r"/{0}/{1}(?:\.git)?{2}|[/.]{0}\.github\.io/{1}{2}".format(re.escape(owner), re.escape(repo), end))
            self.hint = repo
        elif kind == "paper":                                   # the number on arXiv, on whatever site
            self.rule = re.compile(r"(?<![\d.])" + re.escape(self.hint) + r"(?!\d)")
        elif kind == "text":                                    # a regular expression for any part of the address
            self.rule, self.hint = re.compile(self.hint), ""
        else:
            raise ValueError("data/leak_sources.txt: " + line)


class LeakFilter:
    def __init__(self, questions: Iterable[Iterable[int]], sources: Iterable[str], version: str = ""):
        self.version = version
        self.sources = [Source(line) for line in sources]
        self.need: List[int] = []
        self.size: List[int] = []
        self.of: Dict[int, List[int]] = {}                      # piece -> the questions that have it
        for i, own in enumerate(questions):
            own = set(own)
            self.size.append(len(own))
            self.need.append(min(len(own), max(LEAST, math.ceil(SHARE * len(own) - 1e-9))))
            for p in own:
                self.of.setdefault(p, []).append(i)

    def address(self, url: str) -> bool:
        url = urllib.parse.unquote(urllib.parse.unquote(url or "")).lower()
        url = re.sub(r"([a-z0-9-]+)\.translate\.goog", lambda m: m.group(1).replace("-", "."), url)
        return any(s.hint in url and s.rule.search(url) for s in self.sources)

    def closest(self, *texts: Optional[str]) -> Tuple[bool, int, float]:
        """Whether the texts of one page give a question away, and how much of the closest question they have: pieces, and their share."""
        found: Dict[int, int] = {}
        for p in set().union(*map(pieces, texts)) & self.of.keys():
            for i in self.of[p]:
                found[i] = found.get(i, 0) + 1
        if not found:
            return False, 0, 0.0
        best = max(found, key=lambda i: (found[i] >= self.need[i], found[i] / self.size[i]))
        return found[best] >= self.need[best], found[best], round(found[best] / self.size[best], 3)

    def reason(self, url: str, *texts: Optional[str]) -> str:
        """Why a page must not be shown: "address", "question", "name", or "" if it may."""
        if self.address(url):
            return "address"
        if self.closest(*texts)[0]:
            return "question"
        return "name" if any(NAME.search(t) for t in texts if t) else ""


def read_sources(text: str) -> List[str]:
    lines = (line.split("#")[0].strip() for line in text.splitlines())
    return [line for line in lines if line]


@functools.lru_cache(maxsize=1)
def the_filter() -> LeakFilter:
    """The one that all evaluations use."""
    questions, sources = (DATA / "leak_questions.json").read_text(), (DATA / "leak_sources.txt").read_text()
    rule = [PIECE, SHARE, LEAST, json.loads(questions), read_sources(sources), NAME.pattern]
    return LeakFilter((decode(q) for q in rule[3]["questions"]), rule[4], hashlib.sha256(json.dumps(rule).encode()).hexdigest()[:8])


def encode(own: Iterable[int]) -> str:
    a = array("I", sorted(own))
    assert a.itemsize == 4
    if sys.byteorder == "big":
        a.byteswap()
    return base64.b64encode(a.tobytes()).decode()


def decode(text: str) -> array:
    a = array("I", base64.b64decode(text))
    if sys.byteorder == "big":
        a.byteswap()
    return a


# ---- command line --------------------------------------------------------------------------------------------------
def build(browsecomp: str, gaia: str) -> None:
    from . import data as D

    rows = D.load_browsecomp(browsecomp) + D.load_gaia(gaia, text_only=False)
    out = {"about": "numbers of the pieces of {} words of the questions of BrowseComp and GAIA; made by rolemas/leaks.py".format(PIECE),
           "questions": [encode(of_question(r["question"])) for r in rows]}
    (DATA / "leak_questions.json").write_text(json.dumps(out, indent=0) + "\n")
    print("{} questions, {} pieces".format(len(rows), sum(len(decode(q)) for q in out["questions"])))


def _scan_file(job) -> List[List]:
    """The hits of one answer in a cache of before the filter: [address, why it is dropped, pieces, share]."""
    path, name = job
    try:
        with open(path) as f:
            hits = json.load(f)
    except ValueError:
        return []
    out = []
    for h in hits if isinstance(hits, list) else []:
        page = Path(path).parent / (hashlib.sha256(json.dumps([name, "open", [h["docid"]]]).encode()).hexdigest() + ".page")
        texts = [h.get("title"), h.get("text"), json.loads(page.read_text()) if page.exists() else ""]
        _, n, share = the_filter().closest(*texts)
        out.append([h["docid"], the_filter().reason(h["docid"], *texts), n, share])
    return out


def scan(cache: str, out: str, name: str, workers: int) -> None:
    from multiprocessing import Pool

    jobs = [(e.path, name) for e in os.scandir(cache) if e.name.endswith(".json")]
    hits, empty, touched, pages = 0, 0, 0, {}
    with Pool(workers) as pool:
        for found in pool.imap_unordered(_scan_file, jobs, chunksize=64):
            hits += len(found)
            dropped = sum(bool(why) for _, why, _, _ in found)
            touched, empty = touched + bool(dropped), empty + (bool(found) and dropped == len(found))
            pages.update((url, [url, why, n, share]) for url, why, n, share in found)
    why = Counter(p[1] or "kept" for p in pages.values())
    print("filter {}: {:,} hits in {:,} files, {:,} different pages: {}".format(the_filter().version, hits, len(jobs), len(pages), dict(why)))
    print("searches with a dropped hit: {:,}; with no other hit: {:,}".format(touched, empty))
    sites = Counter(urllib.parse.urlsplit(p[0]).netloc for p in pages.values() if p[1])
    print("dropped pages by site:", ", ".join("{} {}".format(s, n) for s, n in sites.most_common(25)))
    if out:
        with open(out, "w") as f:
            for p in pages.values():
                f.write(json.dumps(p) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--browsecomp", required=True)
    b.add_argument("--gaia", required=True)
    s = sub.add_parser("scan")
    s.add_argument("cache")
    s.add_argument("--out", default="", help="one line per page: address, why it is dropped, pieces, share; no text of a question")
    s.add_argument("--name", default="deepseek", help="of the service in the keys of this cache")
    s.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.command == "build":
        build(args.browsecomp, args.gaia)
    else:
        scan(args.cache, args.out, args.name, args.workers)


if __name__ == "__main__":
    main()
