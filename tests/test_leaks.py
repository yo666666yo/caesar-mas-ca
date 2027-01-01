"""The filter that keeps the questions of the benchmarks, and with them their answers, out of what a team reads on the web."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from rolemas import leaks as L
from rolemas import tools as TL

QUESTION = ("A director who was born in London made a film about dreams that won four prizes in one night. Name the small town in which the "
            "composer of its music bought his first piano, as he told a newspaper in the spring before the film came out.")
QUOTING = ('Which poet wrote "and the long grey evening laid its hand upon the roofs of the sleeping town until every window had gone dark" '
           "in a letter to a friend, and in which year was the letter sold at an auction in the city where the poet had studied law?")
FILTER = L.LeakFilter([L.of_question(QUESTION), L.of_question(QUOTING), L.of_question("How many windows does the old town hall have today")],
                      ["site huggingface.co", "site r.jina.ai", "repo Some-Lab/deep.search", "paper 2504.12516", r"text browse[-_. +]?comp"], "test")


class RuleTest(unittest.TestCase):
    def gives_away(self, text):
        return FILTER.closest(text)[0]

    def test_a_page_with_a_question(self):
        for text in (QUESTION, "Task 17\n" + QUESTION.upper() + "\nAnswer: Hay-on-Wye", json.dumps({"q": QUESTION.replace("born", "born\n")}),
                     QUESTION[:len(QUESTION) // 2], "&quot;" + QUESTION.replace("'", "&#39;")):
            self.assertTrue(self.gives_away(text), text)
        self.assertTrue(self.gives_away("how many windows does the old town hall have today?"))

    def test_a_page_that_only_shares_some_words(self):
        for text in (None, "", "A director who was born in London made a film about dreams that was never shown.",
                     "How many windows does the old town hall have?", "the composer of its music bought his first piano in 1971"):
            self.assertFalse(self.gives_away(text), text)

    def test_the_page_that_a_question_quotes_is_evidence(self):
        quote = QUOTING.split('"')[1]
        self.assertFalse(self.gives_away("Letters, vol. 2. " + quote + " and so on."))
        self.assertTrue(self.gives_away(QUOTING))

    def test_addresses(self):
        bad = ("https://huggingface.co/datasets/a/b#3", "https://datasets-server.huggingface.co/rows?x=1", "https://HuggingFace.co", "https://r.jina.ai/https://a.org/x",
               "https://docs.google.com/viewer?url=https%3A%2F%2Fhuggingface.co%2Fx", "https://huggingface-co.translate.goog/x",
               "https://github.com/some-lab/Deep.Search", "https://raw.githubusercontent.com/Some-Lab/deep.search/main/x.json#2",
               "https://github.com/some-lab/deep.search.git", "https://some-lab.github.io/deep.search/x", "https://arxiv.org/pdf/2504.12516v2#4",
               "https://ar5iv.org/abs/2504.12516", "https://a.org/data/BrowseComp_plus.json", "https://a.org/browse-comp")
        good = ("https://github.com/some-lab/deep.search2", "https://github.com/some-lab/other", "https://github.com/other/deep.search", "https://arxiv.org/abs/2504.125161",
                "https://arxiv.org/abs/12504.12516", "https://myhuggingface.com/x", "https://huggingface.community/x", "https://en.wikipedia.org/wiki/Browser", "", None)
        for url in bad:
            self.assertEqual(FILTER.reason(url), "address", url)
        for url in good:
            self.assertEqual(FILTER.reason(url), "", url)

    def test_pages_that_name_the_benchmark(self):
        for text in ("\u5728 BrowseComp \u4e0a\u7684\u6837\u4f8b\uff1a\u95ee\u9898\u2026\u771f\u5b9e\u503c\uff1aHay-on-Wye", "results on browsecomp-plus", "BROWSE-COMP", "Browse Comp.", "the B ROWSE C OMP\ntasks",
                     "Browse-\nComp", "browse_comp_test_set", "**Browse**Comp"):
            self.assertEqual(FILTER.reason("https://a.org/x", "title", text), "name", text)
            self.assertEqual(FILTER.reason("https://a.org/x", text), "name", text)
        for text in ("Browse companies", "browse compatible parts", "Browse computers", "browse the competition", "browser comparison", "to browse. Comp 2"):
            self.assertEqual(FILTER.reason("https://a.org/x", text), "", text)
        self.assertEqual(FILTER.reason("https://a.org/x", "BrowseComp: " + QUESTION), "question")       # then the other parts of the page are dropped too

    def test_pages_about_gaia_the_benchmark(self):
        for text in ("gaia_validation_results.jsonl", "on GAIA, our multi-agent system", "the GAIA Benchmark", "GAIA level 2", "GAIA traces show that assistant thoughts are wrong",
                     "a question from GAIA. GPT-4 fails", "GAIA \u4e2d\u7684\u6848\u4f8b \u5927\u6a21\u578b", "Gaia benchmark for AI agents", "gaia-find-flavor ... GAIA 2023 validation"):
            self.assertEqual(L.about(text), "name", text)
        for text in ("Gaia DR3 validation: the astrometric solution", "the GAIA benchmark stars", "Gaia-level astrometry of 2 billion stars", "a GRB with prompt emission; stars from the GAIA dataset",
                     "Lovelock on Gaia and the future of humanity, after years of deep research", "the GAIA network against incinerators and toxic agents", "Gaia, level 3 boss",
                     "Gaia Rossi, JD, LLM", "Assistant Professor; she works with the GAIA dataset", "ga\u00efa"):
            self.assertEqual(L.about(text), "", text)

    def test_logs_of_agents(self):
        for text in ('{"level": 1, "model_answer": "21", "ground_truth": "21"}', "<think>First I search", "</tool_response>", "Results for tool call crawl_page with arguments", 'final_answer("x")',
                     "Example 1\nPrompt: Which film ...\nGround Truth: X", "a/b \u00b7 Datasets at Hugging Face\nrows", "</\u5de5\u5177_\u54cd\u5e94>",
                     "The LLM attributes the failure to step 2 of the trajectory. Reference answer. 9. HotpotQA", "In ReAct the LLM asks an orchestrator; the final answer is X",
                     "The agent translated the sentence; the LLM judge and the multi-agent trajectory agree"):
            self.assertEqual(L.about(text), "log", text)
        for text in ("Publications: Towards LLM Agents for Earth Observation; Trajectory Prediction; Multi-Agent RL", "We analyze neural language models on paraphrased theses",
                     "make_scorer(score_func): ground_truth and predictions", '{"text": "Paris", "is_correct": true}', "The agent searched the flat. Final answer of the court: no",
                     "We thank the authors; data from c/d \u00b7 Datasets at Hugging Face".rjust(300), "ground truth: soil samples", "I think the final answer is 42", "LLM in tax law"):
            self.assertEqual(L.about(text), "", text)

    def test_the_files_of_the_repository(self):
        f = L.the_filter()
        self.assertEqual(len(f.size), 1266 + 165)
        self.assertTrue(all(0 < need <= size for need, size in zip(f.need, f.size)))
        self.assertRegex(f.version, "^[0-9a-f]{8}$")
        for url in ("https://huggingface.co/datasets/x/y", "https://github.com/hkust-nlp/deepsearch-tts", "https://ar5iv.labs.arxiv.org/html/2610.18272#5",
                    "https://github.com/GML-FMGroup/adk-gaia/blob/main/x.jsonl#3", "https://raw.githubusercontent.com/some/repo/main/multi_agent/log.md", "https://hjfy.top/arxiv/1"):
            self.assertTrue(f.address(url), url)
        for url in ("https://github.com/python/cpython", "https://github.com/a/b/blob/main/user-agent.py", "https://github.com/numpy/numpy/issues/1", "https://agent.com/github", "https://en.wikipedia.org/wiki/Gaia", "https://gea.esac.esa.int/archive/", "https://arxiv.org/abs/2207.01510"):
            self.assertFalse(f.address(url), url)
        self.assertEqual(list(L.decode(L.encode({5, 2 ** 32 - 1, 0}))), [0, 5, 2 ** 32 - 1])


class SearchTest(unittest.TestCase):
    """Both protocols, with a stand-in for the Search and Fetch services. No request leaves the machine."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results, self.pages, self.asked = [], {}, []
        for p in (mock.patch.object(TL, "the_filter", lambda: FILTER), mock.patch.object(TL, "_post", self.post), mock.patch.object(TL.time, "sleep"),
                  mock.patch.dict(os.environ, DEEPSEEK_API_KEY="x", TAVILY_API_KEY="x")):
            p.start()
            self.addCleanup(p.stop)

    def post(self, url, body, key, timeout):
        self.asked.append(body.get("count") or body.get("max_results") or body.get("url"))
        if "query" in body:
            return {"results": self.results[:body.get("count", 20)]}
        return {"content": self.pages[body["url"]]}

    @staticmethod
    def hit(url, content="", summary=""):
        return {"url": url, "title": "t", "summary": summary or "about " + url, "content": content or "text of " + url}

    def both(self):
        return [cls(self.tmp.name + "/" + cls.__name__) for cls in (TL.DeepSeekTools, TL.NumberedDeepSeekTools)]

    def test_leaks_are_dropped_before_the_hits_are_chosen(self):
        late = "word " * 2500 + QUESTION                        # far behind what is kept of a page or shown to a Worker
        self.results = [self.hit("https://huggingface.co/datasets/a/b#1"), self.hit("https://a.org/log#2"), self.hit("https://b.org/1", summary=QUESTION),
                        self.hit("https://a.org/log#1", late), self.hit("https://c.org/1"), self.hit("https://c.org/2"), self.hit("https://c.org/3"), self.hit("https://c.org/4")]
        for web in self.both():
            for _ in range(2):                                  # the second time from the cache
                self.assertEqual([h["docid"] for h in web.search(["q"], 3)[0]], ["https://c.org/1", "https://c.org/2", "https://c.org/3"])
            self.assertEqual({k: n for k, n in web.stats.items() if "dropped" in k},
                             {"searches_with_dropped_hits": 2, "dropped_hits_address": 2, "dropped_hits_question": 4, "dropped_hits_page": 2,
                              "dropped_hits_name": 0, "dropped_hits_log": 0, "dropped_pages": 0})
            self.assertEqual(web.stats["search_requests"], 1)
            self.assertFalse(any("Name the small town" in f.read_text() for f in web.cache.iterdir()))

    def test_more_results_are_asked_for_only_when_too_few_are_left(self):
        self.results = [self.hit("https://huggingface.co/{}".format(i)) for i in range(25)] + [self.hit("https://c.org/{}".format(i)) for i in range(25)]
        for web in self.both():
            self.asked = []
            self.assertEqual([h["docid"] for h in web.search(["q"], 3)[0]], ["https://c.org/0", "https://c.org/1", "https://c.org/2"])
            self.assertEqual((self.asked, web.stats["search_requests"]), ([20, 50], 2))
        self.results = self.results[:4]
        web = TL.DeepSeekTools(self.tmp.name)
        self.asked = []
        self.assertEqual((web.search(["q"], 3), self.asked), ([[]], [20]))

    def test_pages(self):
        self.pages = {"https://c.org/log": "An example. " + QUESTION, "https://c.org/good": "nothing special here"}
        v1, v2 = self.both()
        ids = ["https://huggingface.co/x", "https://c.org/log", "https://c.org/good"]
        for _ in range(2):
            self.assertEqual(v1.open(ids, 9), [None, None, "nothing special here"])
        self.assertEqual((sorted(self.asked), v1.stats["dropped_pages"]), (["https://c.org/good", "https://c.org/log"], 4))
        self.assertEqual([(text, e["outcome"], e.get("dropped")) for text, e in v2.open_logged(ids[1:], 9)],
                         [(None, "unavailable", "question"), ("nothing special here", "page", None)])

    def test_the_name_in_a_hit_or_a_page(self):
        self.results = [self.hit("https://c.org/1", "word " * 2000 + "BrowseComp"), self.hit("https://c.org/2", summary="browse-comp"), self.hit("https://c.org/3")]
        self.pages = {"https://c.org/log": "a sample of BrowseComp"}
        for web in self.both():
            self.assertEqual([h["docid"] for h in web.search(["q"], 3)[0]], ["https://c.org/3"])
            self.assertEqual(web.stats["dropped_hits_name"], 2)
            self.assertEqual(web.open(["https://c.org/log"], 9), [None])

    def test_an_answer_of_another_filter_is_not_used(self):
        self.results = [self.hit("https://c.org/1")]
        web = TL.DeepSeekTools(self.tmp.name)
        web.search(["q"], 3)
        with mock.patch.object(FILTER, "version", "newer"):
            web.search(["q"], 3)
        self.assertEqual(self.asked, [20, 20])

    def test_tavily(self):
        self.results = [self.hit("https://huggingface.co/1"), self.hit("https://b.org/1", QUESTION), self.hit("https://c.org/1")]
        web = TL.TavilyTools(self.tmp.name)
        self.assertEqual([h["docid"] for h in web.search(["q"], 3)[0]], ["https://c.org/1"])


if __name__ == "__main__":
    unittest.main()
