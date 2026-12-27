"""The offline search engine of the training: the 14,878,084 web documents of OpenResearcher with their published embeddings.

    python -m rolemas.corpus build --documents <dir of parquet> --embeddings <corpus.pkl> --out <index>     once, no GPU needed
    python -m rolemas.corpus serve --index <index> --encoder <Qwen3-Embedding-8B>                           runs next to a training
    python -m rolemas.corpus query "director of inception"                                                  to try it

The authors of the corpus embedded every document with Qwen3-Embedding-8B. Of the 4,096 numbers of a vector the first 1,024 are kept
and scaled to length one, which this model is trained to allow: 30 GB instead of 122 GB. (Tried on 12,000 of the vectors: the nearest
neighbour under the full vectors is among the ten nearest under the short ones in 99.5% of the cases.) A search compares the query
with every document, nothing is approximated.

One program per machine answers all processes of a training. The vectors, and the layers of the model that reads the queries (16 GB),
are divided evenly among the GPUs that hold the Workers, which have room for them: 3 GB on each when there are 16 GPUs, 7 GB when
there are 8. The texts stay on the disk. Queries that arrive at the same time are answered together. The address is a local one and
nobody else can reach it.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import http.client
import json
import os
import queue
import re
import struct
import sys
import threading
import time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .crew import CREW_FROM, planners

PORT = 8765
WIDTH, DIMS = 4096, 1024        # numbers of a published vector, and how many of them are kept
PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"     # of the embedding model
BLOCK = 2 ** 20                 # vectors that are compared at a time
DEPTH = 10                      # documents looked up per query; a search shows the first few that differ from each other
PASSAGE = 120                   # words of a hit
LOOK = 1_000_000                # characters of a document that are searched for the passage (a few documents are whole books)
COMMON = set("a an and are as at be by did do does for from had has have he her his how in is it its not of on or she that the their "
             "they this to was were what when where which who whom whose why will with".split())


# ---- the documents ---------------------------------------------------------------------------------------------------
def plain(url: str) -> str:
    """An address without its protocol and without a slash at the end."""
    return re.sub(r"^https?://", "", url.strip()).rstrip("/")


def url_key(url: str) -> int:
    return int.from_bytes(hashlib.blake2b(plain(url).encode(), digest_size=8).digest(), "little")


def passage(text: str, query: str, words: int = PASSAGE) -> str:
    """The part of a document that holds the most different words of the query (the earliest, if several do), from the beginning of a
    sentence on."""
    text = text[:LOOK]
    terms = set(re.findall(r"\w+", query.lower()))
    terms = terms - COMMON or terms
    found = [(m.start(), m.group()) for m in re.finditer(r"\b(?:{})\b".format("|".join(map(re.escape, sorted(terms)))), text.lower())]
    best, begin, inside, last = 0, 0, {}, 0
    for at, term in found:
        while last < len(found) and found[last][0] < at + 6 * words:        # about so many letters in so many words
            inside[found[last][1]] = inside.get(found[last][1], 0) + 1
            last += 1
        if len(inside) > best:
            best, begin = len(inside), at
        inside[term] -= 1
        if not inside[term]:
            del inside[term]
    before = text[max(0, begin - 200):begin]
    ends = [m.end() for m in re.finditer(r"[.!?]\s+|\n+", before)]
    if ends:
        begin -= len(before) - ends[-1]
    elif begin <= 200:
        begin = 0
    return " ".join(text[begin:begin + 20 * words].split()[:words])


def split_title(text: str) -> Tuple[str, str]:
    """(title, the rest). The corpus has no titles of its own; the first line is taken for one if it looks like it."""
    line, _, rest = text[:LOOK].lstrip().partition("\n")
    if rest.strip() and len(line) < 200 and len(line.split()) <= 15 and not line.rstrip().endswith((".", ",", ":", ";")):
        return line.strip(), rest
    return "", text


class Documents:
    def __init__(self, path):
        path = Path(path)
        self.begin = {name: np.load(path / (name + ".npy"), mmap_mode="r") for name in ("texts", "urls")}
        self.data = {name: np.memmap(path / (name + ".bin"), np.uint8, "r") for name in ("texts", "urls")}
        self.keys, self.rows = np.load(path / "url_keys.npy"), np.load(path / "url_rows.npy")

    def __len__(self) -> int:
        return len(self.rows)

    def _get(self, name: str, row: int) -> str:
        a, b = self.begin[name][row:row + 2]
        return bytes(self.data[name][a:b]).decode("utf-8", "replace")

    def find(self, url: str) -> Optional[int]:
        """The row of the document with this address."""
        i = int(np.searchsorted(self.keys, np.uint64(url_key(url))))
        while i < len(self.keys) and int(self.keys[i]) == url_key(url):
            if plain(self._get("urls", self.rows[i])) == plain(url):
                return int(self.rows[i])
            i += 1
        return None

    def hits(self, rows: Sequence[int], query: str, k: int) -> List[Dict]:
        """What a search shows of these documents: the first k whose passages differ (some pages are in the corpus twice)."""
        out: Dict[str, Dict] = {}
        for row in rows:
            if len(out) == k:
                break
            title, text = split_title(self._get("texts", row))
            show = passage(text, query)
            if show:
                out.setdefault(show, {"docid": self._get("urls", row), "title": title, "text": show})
        return list(out.values())

    def page(self, url: str, words: int) -> Optional[str]:
        row = self.find(url)
        return None if row is None else " ".join(self._get("texts", row)[:40 * words].split()[:words])


# ---- building the index ------------------------------------------------------------------------------------------------
def write_documents(folder: str, out: Path) -> int:
    """texts.bin and urls.bin hold the documents one after the other, texts.npy and urls.npy where each begins; the other two files
    find a document by its address. -> how many there are"""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    begin, keys, n = {"text": [np.zeros(1, np.int64)], "url": [np.zeros(1, np.int64)]}, [], 0
    with open(out / "texts.bin", "wb") as texts, open(out / "urls.bin", "wb") as urls:
        for name in sorted(glob.glob(os.path.join(folder, "*.parquet"))):
            for batch in pq.ParquetFile(name).iter_batches(4096, columns=["docid", "text", "url"]):
                if batch.column("docid").to_pylist() != [str(i) for i in range(n, n + len(batch))]:
                    raise ValueError("{}: the documents are not numbered as expected after {}".format(name, n))
                for column, f in (("text", texts), ("url", urls)):
                    c = pc.fill_null(batch.column(column), "").cast(pa.large_string())
                    ends = np.frombuffer(c.buffers()[1], np.int64)[c.offset:c.offset + len(c) + 1]
                    f.write(memoryview(c.buffers()[2] or b"")[ends[0]:ends[-1]])
                    begin[column].append(begin[column][-1][-1] + ends[1:] - ends[0])
                keys.append(np.array([url_key(u or "") for u in batch.column("url").to_pylist()], np.uint64))
                n += len(batch)
            print("  {:,} documents".format(n), flush=True)
    keys = np.concatenate(keys)
    order = np.argsort(keys, kind="stable")
    np.save(out / "url_keys.npy", keys[order])
    np.save(out / "url_rows.npy", order.astype(np.int32))
    np.save(out / "urls.npy", np.concatenate(begin["url"]))
    np.save(out / "texts.npy", np.concatenate(begin["text"]))               # the last file of this step
    return n


def find_matrix(path: str, n: int, width: int) -> int:
    """Where the numbers begin in the file of the authors, a pickled pair of a matrix (n x width, half precision) and the list of the
    document numbers. It is not unpickled: that would take 122 GB of memory and run whatever a pickle tells it to. Its beginning says
    how many bytes the matrix has, and its end holds the document numbers, which must be 0, 1, 2, ..."""
    size = 2 * n * width
    with open(path, "rb") as f:
        head = f.read(4096)
        mark = b"\x8e" + struct.pack("<Q", size) if size >= 2 ** 32 else b"B" + struct.pack("<I", size)
        if b"\x02f2" not in head or mark not in head:
            raise ValueError("{} does not begin with {} x {} numbers in half precision".format(path, n, width))
        at = head.index(mark) + len(mark)
        f.seek(at + size)
        numbers = np.array(re.findall(rb"\x8c.(\d+)\x94", f.read(), re.S)).astype(np.int64)
    if not np.array_equal(numbers, np.arange(n)):
        raise ValueError("{}: the vectors are not in the order of the documents".format(path))
    return at


def write_vectors(path: str, out: Path, n: int, dims: int = DIMS, width: int = WIDTH) -> None:
    source = np.memmap(path, np.float16, "r", find_matrix(path, n, width), (n, width))
    vectors = np.lib.format.open_memmap(out / "vectors.npy", "w+", np.float16, (n, dims))
    for a in range(0, n, 50_000):
        part = np.asarray(source[a:a + 50_000, :dims], np.float32)
        vectors[a:a + 50_000] = part / np.maximum(np.linalg.norm(part, axis=1, keepdims=True), 1e-6)
        if a % 1_000_000 == 0:
            print("  {:,} vectors".format(a), flush=True)
    vectors.flush()


def build(documents: str, embeddings: str, out: str, dims: int = DIMS, width: int = WIDTH) -> None:
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    n = len(np.load(path / "texts.npy", mmap_mode="r")) - 1 if (path / "texts.npy").exists() else write_documents(documents, path)
    write_vectors(embeddings, path, n, dims, width)
    (path / "index.json").write_text(json.dumps({"documents": n, "dims": dims}))            # written last: the index is complete


# ---- searching -----------------------------------------------------------------------------------------------------------
def places(local: int, first: int, size: int, device: str = "cuda") -> Tuple[List[str], List[str]]:
    """(where the vectors go, where the encoder goes) on a machine with the processes first ... first + local - 1 of a training that has
    `size`: both to all GPUs that hold the Workers. A training with fewer GPUs than a crew needs has no room for the vectors; they
    stay in CPU memory, and with a single GPU the encoder, too. Nothing: there are no Workers on this machine."""
    if not device.startswith("cuda"):
        return ["cpu"], ["cpu"]
    if size < CREW_FROM:
        return ["cpu"], ["cuda:0" if local > 1 else "cpu"]
    mine = ["cuda:{}".format(i) for i in range(local) if first + i >= planners(size)]
    return mine, mine


def move(x, device):
    if isinstance(x, (tuple, list)):
        return type(x)(move(y, device) for y in x)
    return x.to(device) if hasattr(x, "to") else x


class Engine:
    """The vectors and the model that reads the queries."""

    def __init__(self, vectors: np.ndarray, encoder: str, devices: Sequence[str], encoder_devices: Sequence[str]):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.dims = torch, vectors.shape[1]
        self.tokenizer = AutoTokenizer.from_pretrained(encoder, padding_side="left")
        self.model = AutoModel.from_pretrained(encoder, dtype=torch.float32 if encoder_devices[0] == "cpu" else torch.bfloat16).eval()
        layers = self.model.layers
        at = [encoder_devices[i * len(encoder_devices) // len(layers)] for i in range(len(layers))]
        for part, device in ((self.model.embed_tokens, at[0]), (self.model.rotary_emb, at[0]), (self.model.norm, at[-1])):
            part.to(device)
        for layer, device in zip(layers, at):                   # the layers one after the other on the devices
            layer.to(device)
            layer.register_forward_pre_hook(lambda m, args, kw, d=device: (move(args, d), {k: move(v, d) for k, v in kw.items()}), with_kwargs=True)
        self.model.norm.to(at[-1])
        self.device, self.parts = at[0], []
        for i, device in enumerate(devices):
            a, b = (len(vectors) * j // len(devices) for j in (i, i + 1))
            part = torch.empty(b - a, self.dims, dtype=torch.float16, device=device)
            for c in range(a, b, BLOCK // 4):
                part[c - a:c - a + BLOCK // 4] = torch.from_numpy(np.array(vectors[c:min(b, c + BLOCK // 4)]))
            self.parts.append((a, part))
        self.nearest(["find " * 100] * 64)                      # takes the memory it will need before the training takes the rest

    def encode(self, queries: Sequence[str]):
        batch = self.tokenizer([PROMPT + q for q in queries], padding=True, truncation=True, max_length=512, return_tensors="pt")
        ids, mask = batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device)
        with self.torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, -1, :self.dims].float()
        return out / out.norm(dim=1, keepdim=True)              # the last token of every row is the end token the tokenizer adds

    def nearest(self, queries: Sequence[str], k: int = DEPTH) -> List[List[int]]:
        """The rows of the k documents whose vectors are closest to each query. Half precision only picks the candidates."""
        torch = self.torch
        with torch.inference_mode():
            q, found = self.encode(queries), []
            for first, part in self.parts:                      # every GPU works on its part at the same time
                here = q.to(part.device)
                for a in range(0, len(part), BLOCK):
                    block = part[a:a + BLOCK]
                    score = block @ here.half().T if part.is_cuda else block.float() @ here.T
                    rows = score.topk(min(3 * k, len(block)), dim=0).indices.T
                    found.append((torch.einsum("qkd,qd->qk", block[rows].float(), here), rows + first + a))
            score, rows = (torch.cat([f[i].cpu() for f in found], dim=1) for i in (0, 1))
            return rows.gather(1, score.topk(min(k, rows.shape[1]), dim=1).indices).tolist()


class Desk:
    """Takes queries from all processes. Those that wait at the same time go through the engine together, and none goes twice."""

    def __init__(self, engine, most: int = 64):
        self.engine, self.most, self.known, self.lock, self.inbox = engine, most, {}, threading.Lock(), queue.SimpleQueue()
        threading.Thread(target=self._work, daemon=True).start()

    def nearest(self, queries: Sequence[str]) -> List[List[int]]:
        answers = []
        with self.lock:
            if len(self.known) > 500_000:
                self.known.clear()
            for q in queries:
                if q not in self.known:
                    self.known[q] = Future()
                    self.inbox.put((q, self.known[q]))
                answers.append(self.known[q])
        return [a.result() for a in answers]

    def _work(self) -> None:
        while True:
            jobs = [self.inbox.get()]
            while len(jobs) < self.most and not self.inbox.empty():
                jobs.append(self.inbox.get())
            try:
                for (_, answer), rows in zip(jobs, self.engine.nearest([q for q, _ in jobs])):
                    answer.set_result(rows)
            except Exception as exc:  # noqa: BLE001 - the processes that asked are told, and may ask again
                for q, answer in jobs:
                    self.known.pop(q, None)
                    if not answer.done():
                        answer.set_exception(exc)


class Listener(ThreadingHTTPServer):
    request_queue_size = 256


def server(documents: Documents, engine, port: int = PORT) -> Listener:
    """{"queries": [...], "k": 3} -> the hits of each;  {"open": [address, ...], "words": 400} -> the texts;  GET: is it ready?"""
    desk = Desk(engine)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self, code: int, value) -> None:
            data = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.answer(200, {"documents": len(documents)})

        def do_POST(self):
            try:
                ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "queries" in ask:
                    value = [documents.hits(rows, q, ask["k"]) for q, rows in zip(ask["queries"], desk.nearest(ask["queries"]))]
                else:
                    value = [documents.page(url, ask["words"]) for url in ask["open"]]
            except Exception as exc:  # noqa: BLE001
                return self.answer(500, {"error": repr(exc)})
            self.answer(200, value)

    return Listener(("127.0.0.1", port), Handler)


def ask(address: str, body: Optional[Dict] = None, timeout: float = 600.0):
    """One request to the engine. It does not go through urllib, which would send it to the proxy of the machine if there is one."""
    connection = http.client.HTTPConnection(address, timeout=timeout)
    try:
        connection.request("POST" if body else "GET", "/", json.dumps(body) if body else None)
        reply = connection.getresponse()
        value = json.loads(reply.read())
    finally:
        connection.close()
    if reply.status != 200:
        raise RuntimeError(value.get("error"))
    return value


def follow(parent: int) -> None:
    """The GPU memory must not stay taken when the script was killed."""
    while os.getppid() == parent:
        time.sleep(5)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--documents", required=True)
    b.add_argument("--embeddings", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--dims", type=int, default=DIMS)
    s = sub.add_parser("serve")
    s.add_argument("--index", required=True)
    s.add_argument("--encoder", required=True)
    s.add_argument("--port", type=int, default=PORT)
    s.add_argument("--device", default="cuda")
    s.add_argument("--local", type=int, default=0, help="processes of the training on this machine (default: one per GPU)")
    s.add_argument("--first", type=int, default=0, help="the number of the first of them")
    s.add_argument("--size", type=int, default=0, help="processes of the whole training (default: --local)")
    s.add_argument("--follow", action="store_true", help="stop when the script that started this program is gone")
    w = sub.add_parser("wait", help="until the engine is ready; fails when its process is gone")
    w.add_argument("--port", type=int, default=PORT)
    w.add_argument("--pid", type=int, required=True)
    q = sub.add_parser("query")
    q.add_argument("--port", type=int, default=PORT)
    q.add_argument("text")
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.documents, args.embeddings, args.out, args.dims)
    elif args.cmd == "serve":
        t = time.time()
        if args.follow:
            threading.Thread(target=follow, args=(os.getppid(),), daemon=True).start()
        local = args.local
        if not local and args.device.startswith("cuda"):
            import torch

            local = torch.cuda.device_count()
        devices, encoder_devices = places(local, args.first, args.size or local, args.device)
        documents = Documents(args.index)
        print("{:,} documents; vectors on {}; encoder on {}".format(len(documents), " ".join(devices) or "-", " ".join(encoder_devices) or "-"), flush=True)
        engine = None
        if devices:
            engine = Engine(np.load(os.path.join(args.index, "vectors.npy"), mmap_mode="r"), args.encoder, devices, encoder_devices)
        running = server(documents, engine, args.port)
        print("ready after {:.0f} s, port {}".format(time.time() - t, args.port), flush=True)
        running.serve_forever()
    elif args.cmd == "wait":
        while True:
            try:
                return ask("127.0.0.1:{}".format(args.port), timeout=10)
            except OSError:
                time.sleep(2)
            try:
                os.kill(args.pid, 0)
            except OSError:
                sys.exit("the search engine did not start")
    else:
        for hit in ask("127.0.0.1:{}".format(args.port), {"queries": [args.text], "k": 5})[0]:
            print("{}\n  {}\n  {}\n".format(hit["docid"], hit["title"], hit["text"][:300]))


if __name__ == "__main__":
    main()
