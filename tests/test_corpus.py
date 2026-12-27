"""The offline search engine: index, passages, service (no model), and the search with a tiny random encoder (torch).

    python -m unittest tests.test_corpus -v
"""
from __future__ import annotations

import pickle
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rolemas import corpus as C
from rolemas.tools import CorpusTools, ServiceError

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:  # noqa: BLE001
    pa = None
try:
    import torch
    import transformers  # noqa: F401
except Exception:  # noqa: BLE001
    torch = None

PAGES = [("https://en.wikipedia.org/wiki/Christopher_Nolan", "Christopher Nolan\n\nNolan was born in London in 1970. He directed Inception."),
         ("http://films.org/moonlight/", "Moonlight is a film of 2016. It was directed by Barry Jenkins, who was born in Miami in 1979."),
         ("http://films.org/moonlight", "Another page with nearly the same address."),
         ("http://copy.org/nolan", "Christopher Nolan\n\nNolan was born in London in 1970. He directed Inception."),
         ("http://\u00e9t\u00e9.fr", "\u00c9t\u00e9 85 est un film de Fran\u00e7ois Ozon."), ("http://empty.org", None)]


class Words:
    """An engine without a model: the documents that share the most words with the query come first."""

    def __init__(self, documents):
        self.texts = [set(documents._get("texts", i).lower().split()) for i in range(len(documents))]
        self.asked = []

    def nearest(self, queries, k=C.DEPTH):
        self.asked.append(list(queries))
        return [sorted(range(len(self.texts)), key=lambda i: (-len(self.texts[i] & set(q.lower().split())), i))[:k] for q in queries]


def make_index(folder, pages, dims=8, width=64, order=None):
    """The index of a few pages with random vectors, made from files like the published ones. -> the vectors"""
    folder = Path(folder)
    (folder / "documents").mkdir(parents=True)
    half = len(pages) // 2
    for name, a, b in (("0", 0, half), ("1", half, len(pages))):
        pq.write_table(pa.table({"docid": [str(i) for i in range(a, b)], "text": pa.array([t for _, t in pages[a:b]], pa.string()),
                                 "url": [u for u, _ in pages[a:b]]}), folder / "documents" / (name + ".parquet"))
    matrix = np.random.default_rng(0).normal(size=(len(pages), width)).astype(np.float16)
    (folder / "vectors.pkl").write_bytes(pickle.dumps((matrix, [str(i) for i in order or range(len(pages))]), protocol=4))
    C.build(str(folder / "documents"), str(folder / "vectors.pkl"), str(folder / "index"), dims, width)
    return matrix


def serve(documents, engine):
    """-> (address, the running server)"""
    running = C.server(documents, engine, 0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    return "127.0.0.1:{}".format(running.server_address[1]), running


@unittest.skipUnless(pa, "pyarrow not installed")
class IndexTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        with patch("builtins.print"):
            self.matrix = make_index(self.d / "a", PAGES)
        self.documents = C.Documents(self.d / "a" / "index")

    def test_documents_are_found_by_their_address(self):
        self.assertEqual(len(self.documents), 6)
        for i, (url, text) in enumerate(PAGES):
            self.assertEqual((self.documents._get("urls", i), self.documents._get("texts", i)), (url, text or ""))
        for url, row in (("http://en.wikipedia.org/wiki/Christopher_Nolan/", 0), ("films.org/moonlight", 1), (PAGES[4][0], 4), ("films.org", None)):
            self.assertEqual(self.documents.find(url), row, url)            # two pages differ by a slash only: the first one
        self.assertEqual(self.documents.page("http://copy.org/nolan", 5), "Christopher Nolan Nolan was born")
        self.assertIsNone(self.documents.page("nonsense", 5))

    def test_the_vectors_are_cut_and_have_length_one(self):
        kept = np.load(self.d / "a" / "index" / "vectors.npy").astype(np.float32)
        want = self.matrix[:, :8].astype(np.float32)
        np.testing.assert_allclose(kept, want / np.linalg.norm(want, axis=1, keepdims=True), atol=1e-3)

    def test_a_wrong_order_or_size_is_noticed(self):
        with patch("builtins.print"), self.assertRaisesRegex(ValueError, "not in the order"):
            make_index(self.d / "b", PAGES, order=[1, 0, 2, 3, 4, 5])
        self.assertFalse((self.d / "b" / "index" / "index.json").exists())
        with self.assertRaisesRegex(ValueError, "does not begin with 5 x 64"):
            C.find_matrix(str(self.d / "a" / "vectors.pkl"), 5, 64)
        table = pq.read_table(self.d / "a" / "documents" / "1.parquet")
        (self.d / "c").mkdir()
        pq.write_table(table, self.d / "c" / "0.parquet")                  # the first file is missing
        with self.assertRaisesRegex(ValueError, "not numbered as expected"):
            C.write_documents(str(self.d / "c"), self.d / "c")

    def test_the_service(self):
        engine = Words(self.documents)
        address, running = serve(self.documents, engine)
        self.addCleanup(running.shutdown)
        tools = CorpusTools(address)
        first, second = tools.search(["Where was Nolan born", "Barry Jenkins"], 2)
        self.assertEqual([h["docid"] for h in first], [PAGES[0][0], PAGES[1][0]])                  # not the copy of the first page
        self.assertEqual((first[0]["title"], first[0]["text"]), ("Christopher Nolan", "Nolan was born in London in 1970. He directed Inception."))
        self.assertEqual((second[0]["docid"], second[0]["title"]), (PAGES[1][0], ""))
        self.assertEqual(tools.search(["Barry Jenkins"], 1), [second[:1]])
        self.assertEqual(sum(q == "Barry Jenkins" for asked in engine.asked for q in asked), 1)      # known from the first time
        self.assertEqual(tools.open([PAGES[4][0], "http://films.org/none"], 3), ["\u00c9t\u00e9 85 est", None])
        self.assertEqual(tools.stats, {"searches": 3, "opens": 2})

        # many processes ask at the same time
        answers = {}
        threads = [threading.Thread(target=lambda i=i: answers.update({i: CorpusTools(address).search(["film {}".format(i % 7), "Miami"], 1)}))
                   for i in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual({answers[i][1][0]["docid"] for i in range(40)}, {PAGES[1][0]})

        # an engine that fails is asked again, and then given up
        real, calls = engine.nearest, []

        def fails(queries, k=C.DEPTH):
            calls.append(1)
            if len(calls) < 3:
                raise MemoryError("no room")
            return real(queries, k)
        with patch.object(engine, "nearest", fails), patch("rolemas.tools.time.sleep"):
            self.assertEqual(tools.search(["Inception"], 1)[0][0]["docid"], PAGES[0][0])
            self.assertEqual(len(calls), 3)
            calls.clear()
            with patch.object(CorpusTools, "PATIENCE", -1), self.assertRaisesRegex(ServiceError, "no room"):
                tools.search(["something new"], 1)
        running.shutdown()
        running.server_close()
        with patch.object(CorpusTools, "PATIENCE", -1), self.assertRaisesRegex(ServiceError, "does not answer"):
            tools.open(["x"], 1)


class PassageTest(unittest.TestCase):
    def test_the_passage_holds_the_words_of_the_query(self):
        filler = "Nothing to see here. " * 300
        text = "Studio news\n" + filler + "In May the prize went to Jane Campion. She was born in Wellington, New Zealand! " + filler + "Campion again."
        shown = C.passage(text, "Where was Jane Campion born?", 20)
        self.assertTrue(shown.startswith("In May the prize went to Jane Campion. She was born in Wellington"), shown)
        self.assertEqual(len(shown.split()), 20)
        self.assertEqual(C.passage(text, "unknown words", 3), "Studio news Nothing")
        self.assertEqual(C.passage("a b c", "", 2), "a b")
        self.assertEqual(C.passage("", "x"), "")
        self.assertEqual(C.passage("x" * 5000 + " a great prize", "the prize", 5), "prize")                 # no sentence begins nearby
        self.assertEqual(C.passage("One two. Of the and. Three.", "of the and", 3), "Of the and.")          # nothing but common words

    def test_titles(self):
        self.assertEqual(C.split_title("\n1977 VFL grand final\n\nThe 1977 final was a series."), ("1977 VFL grand final", "\nThe 1977 final was a series."))
        for text in ("We went to the lake. It was cold.\nThen we left.", "word " * 40 + "\nmore", "a page of one line", ""):
            self.assertEqual(C.split_title(text), ("", text))


class PlacesTest(unittest.TestCase):
    def test_the_engine_is_on_the_gpus_of_the_workers(self):
        cards = lambda a, b: (["cuda:{}".format(i) for i in range(a, b)],) * 2  # noqa: E731
        self.assertEqual(C.places(16, 0, 16), cards(2, 16))
        self.assertEqual(C.places(8, 0, 16), cards(2, 8))
        self.assertEqual(C.places(8, 8, 16), cards(0, 8))
        self.assertEqual(C.places(6, 0, 6), cards(1, 6))
        self.assertEqual(C.places(8, 0, 64), ([], []))                     # nothing but Planners on this machine
        self.assertEqual(C.places(2, 0, 2), (["cpu"], ["cuda:0"]))
        self.assertEqual(C.places(1, 0, 1), (["cpu"], ["cpu"]))
        self.assertEqual(C.places(3, 0, 3, "cpu"), (["cpu"], ["cpu"]))


@unittest.skipUnless(pa and torch, "torch / transformers / pyarrow not installed")
class EngineTest(unittest.TestCase):
    def test_the_nearest_documents_are_found_on_every_device(self):
        from tests.test_train_torch import tiny_qwen

        with tempfile.TemporaryDirectory() as d:
            tiny_qwen(d, seed=3)
            vectors = np.random.default_rng(1).normal(size=(3000, 16)).astype(np.float32)
            vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float16)
            with patch.object(C, "BLOCK", 512):
                engine = C.Engine(vectors, d, ["cpu:0", "cpu:1", "cpu:2", "cpu:3", "cpu:4", "cpu:5", "cpu:6"], ["cpu", "cpu:1"])
                self.assertEqual([(a, len(p)) for a, p in engine.parts][:2] + [(engine.parts[-1][0] + len(engine.parts[-1][1]), 7)],
                                 [(0, 428), (428, 429), (3000, len(engine.parts))])
                whole = transformers.AutoModel.from_pretrained(d)           # a model in one piece computes the same
                ids = engine.tokenizer([C.PROMPT + "gerwig"], return_tensors="pt")["input_ids"]
                h = whole(input_ids=ids).last_hidden_state[0, -1, :16].detach().numpy()
                np.testing.assert_allclose(engine.encode(["gerwig"]).numpy()[0], h / np.linalg.norm(h), atol=1e-5)
                np.testing.assert_array_equal(torch.cat([p for _, p in engine.parts]).numpy(), vectors)
                queries = ["nolan was born", "films by varda and leone in 1929", "gerwig"]
                q = engine.encode(queries)
                self.assertEqual(q.shape, (3, 16))
                np.testing.assert_allclose(q.norm(dim=1).numpy(), 1, atol=1e-5)
                for i, one in enumerate(queries):                           # what is next to a query in the batch does not matter
                    np.testing.assert_allclose(engine.encode([one]).numpy()[0], q[i].numpy(), atol=1e-5)
                score = q.numpy() @ vectors.astype(np.float32).T
                self.assertEqual(engine.nearest(queries), np.argsort(-score, axis=1)[:, :C.DEPTH].tolist())


if __name__ == "__main__":
    unittest.main()
