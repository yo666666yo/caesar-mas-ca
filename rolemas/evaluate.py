"""Evaluate a team on GAIA or BrowseComp. A team is three models:

    --planner-model      the model that writes the plans of both rounds
    --worker-model       the model of the Workers
    --aggregator-model   the frozen Aggregator, the same one for every team that is compared (Qwen3-4B-Instruct-2507)

The teams of the main table (scripts/run_eval.sh runs all of them, with the same two rounds, prompts and limits):
    Qwen3-4B    planner Qwen3-4B              workers Qwen3-4B
    WideSeek    planner WideSeek-R1-4b        workers Qwen3-4B            where our training starts
    RoleMAS      planner final_model/planner   workers final_model/worker  the same team after our training

    # GAIA validation, questions without attachments, live web search (Tavily), DeepSeek judge
    python -m rolemas.evaluate --bench gaia --data <gaia metadata.parquet> \
        --planner-model <planner> --worker-model <workers> --aggregator-model <Qwen3-4B-Instruct-2507> \
        --search tavily --cache <shared cache dir> --judge deepseek --out results/gaia_<name>

    # BrowseComp, 300 questions fixed by seed (rows saved in data/browsecomp_eval300_seed2027.json)
    python -m rolemas.evaluate --bench browsecomp --data <browse_comp_test_set.csv> \
        --exclude-train <browsecomp-plus dir> --planner-model <planner> --worker-model <workers> \
        --aggregator-model <Qwen3-4B-Instruct-2507> \
        --search tavily --cache <shared cache dir> --judge deepseek --out results/bc_<name>

Modes
    --mode decompose   the Planner's plans are executed (default)
    --mode control     no-decomposition control: in each round as many Workers as the Planner's plan has lines, the same
                       step budget, each Worker sent after the original question; after DONE nobody is sent.
                       Accuracy(decompose) - accuracy(control) is the decomposition gain reported in the paper.
    --prune-threshold  drop a subtask before execution when the Worker model's start reading is below the
                       threshold (needs a RoleMAS-trained Worker model, whose readings are trained).

Keys are read from the environment (TAVILY_API_KEY, DEEPSEEK_API_KEY); they are never arguments.
Decoding is greedy; --samples n adds n sampled runs per question (avg@n, pass@n). The answer after the first round is graded
too (first_round_accuracy), which shows what the second round adds.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import data as D
from . import evidence as E
from . import judge as J
from . import team as T
from .config import load_config
from .runtime import build_tools, derive_seed, mean, spread


def load_bench(args):
    if args.bench == "gaia":
        return D.load_gaia(args.data, text_only=not args.all_gaia)
    if args.bench == "browsecomp":
        exclude = None
        if args.exclude_train:
            exclude = [r["question"] for r in D.load_bcp_split(args.exclude_train, "train")]
        elif args.exclude_train_jsonl:
            exclude = [r["question"] for r in D.load_jsonl(args.exclude_train_jsonl)]
        subset = args.subset or os.path.join("data", "browsecomp_eval{}_seed{}.json".format(args.n, args.subset_seed))
        return D.browsecomp_subset(args.data, subset, n=args.n, seed=args.subset_seed, exclude_questions=exclude)
    if args.bench == "bcp":
        return D.load_bcp_split(args.data, "test")
    return D.load_jsonl(args.data)


def prune(rollouts, t, worker, cfg, source, threshold):
    """Drop a line of round t before execution when its start reading is below the threshold. The start reading sees the
    question, the plans and the line, and needs no search. The best line of a plan is always kept."""
    jobs, samples = [], []
    for r in rollouts:
        plans = [rd.lines for rd in r.rounds[:t + 1]]
        for k, b in enumerate(r.rounds[t].blocks):
            jobs.append(b)
            samples.append(T.start_sample(r.question, plans, k, worker, cfg, source))
    for b, values in zip(jobs, worker.read(samples)):
        b.readings = values
    for r in rollouts:
        blocks = r.rounds[t].blocks
        best = max(range(len(blocks)), key=lambda k: blocks[k].readings[0], default=None)
        for k, b in enumerate(blocks):
            b.pruned = k != best and b.readings[0] < threshold


def run(rows, n_per_question, greedy, team, tools, cfg, source, args, seed):
    import torch

    torch.manual_seed(seed)

    def on_plan(rollouts, t):
        if args.mode == "control":
            for r in rollouts:
                T.control_round(r.rounds[t])
        if cfg.prune_threshold is not None:
            prune(rollouts, t, team.worker.model, cfg, source, cfg.prune_threshold)

    starts = [T.Rollout(r["qid"], r["question"], r["answer"]) for r in rows for _ in range(n_per_question)]
    rollouts = []
    for s in range(0, len(starts), args.batch):
        families = T.run_team(starts[s:s + args.batch], team, tools, cfg, source, greedy, on_plan=on_plan)
        rollouts += [r for family in families for r in family]
        print("[eval] {} / {} rollouts".format(len(rollouts), len(starts)), flush=True)
    return rollouts


def grade(rollouts, texts, match, judge):
    """texts: what the Aggregator wrote for each rollout. Returns (verdicts of the string rule, verdicts of the LLM judge or
    None without a judge, number of unreadable verdicts)."""
    answers = [T.extract_answer(text) for text in texts]
    rule = [float(match(a, r.gold)) for r, a in zip(rollouts, answers)]
    if judge is None:
        return rule, None, 0
    grades = judge.grade([{"question": r.question, "response": a if a is not None else text, "answer": r.gold}
                          for r, a, text in zip(rollouts, answers, texts)]) if rollouts else []
    return rule, [float(bool(g)) for g in grades], sum(g is None for g in grades)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=["gaia", "browsecomp", "bcp", "jsonl"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--planner-model", required=True)
    ap.add_argument("--worker-model", required=True)
    ap.add_argument("--aggregator-model", required=True, help="frozen; the same one for every team that is compared")
    ap.add_argument("--planner-thinking", action="store_true", help="let the Planner think first (thinking checkpoints)")
    ap.add_argument("--planner-max-new", type=int, default=0, help="token budget of a plan (raise it with thinking)")
    ap.add_argument("--mode", default="decompose", choices=["decompose", "control"])
    ap.add_argument("--search", default="tavily", choices=["tavily", "bm25"])
    ap.add_argument("--cache", default="", help="web search cache; share it between all systems that are compared")
    ap.add_argument("--index", default="")
    ap.add_argument("--judge", default="deepseek", choices=["deepseek", "none"])
    ap.add_argument("--judge-url", default=J.DEEPSEEK_URL)
    ap.add_argument("--judge-model", default=J.DEEPSEEK_MODEL)
    ap.add_argument("--judge-key-env", default=J.DEEPSEEK_KEY_ENV)
    ap.add_argument("--all-gaia", action="store_true", help="include questions with attached files (not readable)")
    ap.add_argument("--n", type=int, default=300, help="BrowseComp: size of the evaluation subset")
    ap.add_argument("--subset-seed", type=int, default=2027, help="BrowseComp: seed of the subset")
    ap.add_argument("--subset", default="", help="BrowseComp: file with the saved subset (created on first use)")
    ap.add_argument("--exclude-train", default="", help="BrowseComp-Plus directory whose train questions are excluded")
    ap.add_argument("--exclude-train-jsonl", default="", help="JSONL of training questions to exclude")
    ap.add_argument("--samples", type=int, default=0, help="extra sampled runs per question")
    ap.add_argument("--limit", type=int, default=0, help="smoke runs: only the first n questions")
    ap.add_argument("--batch", type=int, default=64, help="rollouts per pass (progress and memory)")
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--prune-threshold", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from .policy import Policy

    cfg = load_config(args.config or None, args.set)
    if args.prune_threshold is not None:
        cfg.prune_threshold = args.prune_threshold
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_bench(args)
    if args.limit:
        rows = rows[:args.limit]
    tools, source = build_tools(args.search, args.index, args.cache)
    judge = None
    if args.judge == "deepseek":
        judge = J.LLMJudge(args.judge_url, args.judge_model, args.judge_key_env)

    loaded = {}

    def load(path, thinking=False):                     # roles that are played by the same checkpoint share one copy
        if (path, thinking) not in loaded:
            loaded[path, thinking] = Policy(path, device=args.device, trainable=False, gen_tokens=cfg.gen_tokens,
                                            readout_plus=cfg.readout_plus, readout_minus=cfg.readout_minus,
                                            readout_scale=cfg.readout_scale, temperature=cfg.temperature, top_k=cfg.top_k,
                                            enable_thinking=thinking)
        return loaded[path, thinking]

    def make_team():
        return T.Team(T.Role(load(args.planner_model, args.planner_thinking), args.planner_max_new),
                      T.Role(load(args.worker_model)), T.Role(load(args.aggregator_model)))

    match = J.gaia_match if args.bench == "gaia" else J.rule_match
    result = {"bench": args.bench, "mode": args.mode, "planner_model": args.planner_model,
              "worker_model": args.worker_model, "aggregator_model": args.aggregator_model, "n_questions": len(rows),
              "prune_threshold": cfg.prune_threshold, "judge": args.judge_model if judge else None, "config": cfg.to_dict()}
    per_q = {r["qid"]: {"gold": r["answer"], "level": r.get("level", "")} for r in rows}
    for mode, n in (("greedy", 1), ("sampled", args.samples)):
        if n == 0:
            continue
        t0 = time.time()
        team = make_team()
        rollouts = run(rows, n, mode == "greedy", team, tools, cfg, source, args, derive_seed("eval", args.seed, mode))
        preds = [T.extract_answer(r.answer_text) for r in rollouts]
        rule, llm, unparsed = grade(rollouts, [r.answer_text for r in rollouts], match, judge)
        main_score = llm if llm is not None else rule
        result[mode + "_accuracy"] = mean(main_score)
        result[mode + "_accuracy_rule"] = mean(rule)
        if llm is not None:
            result[mode + "_accuracy_llm"] = mean(llm)
            result[mode + "_judge_unparsed"] = unparsed
        first_score = main_score
        if cfg.rounds > 1:                              # what the second round adds: grade the answer after the first one
            changed = [i for i, r in enumerate(rollouts) if T.extract_answer(r.first_answer) != preds[i]]
            first_rule, first_llm, _ = grade([rollouts[i] for i in changed], [rollouts[i].first_answer for i in changed],
                                             match, judge)
            first_score = list(main_score)              # an unchanged answer keeps its verdict
            for i, v in zip(changed, first_llm if first_llm is not None else first_rule):
                first_score[i] = v
            result[mode + "_first_round_accuracy"] = mean(first_score)
            result[mode + "_second_round"] = {
                "sent_out": mean(not r.rounds[1].done for r in rollouts),
                "malformed": mean(r.rounds[1].meta["malformed"] for r in rollouts),
                "wrong_to_right": sum(a < b for a, b in zip(first_score, main_score)),
                "right_to_wrong": sum(a > b for a, b in zip(first_score, main_score))}
        if mode == "sampled":
            result["pass@{}".format(n)] = mean(max(main_score[i * n:(i + 1) * n]) for i in range(len(rows)))
        levels = sorted({r.get("level", "") for r in rows} - {""})
        if mode == "greedy":
            for lv in levels:
                idx = [i for i, r in enumerate(rows) if r.get("level", "") == lv]
                result["greedy_accuracy_level_{}".format(lv)] = mean(main_score[i] for i in idx)
                result["n_level_{}".format(lv)] = len(idx)
        blocks = [b for r in rollouts for b in r.blocks]
        executed = [b for b in blocks if not b.pruned]
        result[mode + "_cost"] = {
            "lines_per_question": mean(len(r.blocks) for r in rollouts),
            "workers_run_per_question": len(executed) / max(1, len(rollouts)),
            "workers_pruned_share": 1.0 - len(executed) / max(1, len(blocks)),
            "tool_calls_per_question": sum(b.tool_calls for b in executed) / max(1, len(rollouts)),
            "steps_per_worker": spread([len(b.steps) for b in executed]),
            "tokens_per_worker": spread([len(b.chat.ids) for b in executed]),
            "forced_reports": {why: sum(b.forced == why for b in executed) for why in ("calls", "length")},
            "planner_tokens_per_question": team.planner.tokens / max(1, len(rollouts)),
            "worker_tokens_per_question": team.worker.tokens / max(1, len(rollouts)),
            "aggregator_tokens_per_question": team.aggregator.tokens / max(1, len(rollouts)),
            "reports": {s: sum(b.status == s for b in executed)
                        for s in (E.VERIFIED, E.FABRICATED, E.UNSUPPORTED, E.EMPTY)},
            "seconds": round(time.time() - t0, 1)}
        for i, r in enumerate(rows):
            per_q[r["qid"]][mode] = main_score[i * n:(i + 1) * n]
            per_q[r["qid"]][mode + "_rule"] = rule[i * n:(i + 1) * n]
            per_q[r["qid"]][mode + "_first_round"] = first_score[i * n:(i + 1) * n]
        with (out / "{}_{}.jsonl".format(args.bench, mode)).open("w") as f:
            for r, p in zip(rollouts, preds):
                f.write(json.dumps({
                    "qid": r.qid, "gold": r.gold, "answer": p, "first_answer": T.extract_answer(r.first_answer),
                    "rounds": [{"reply": str(rd.text), "plan": rd.lines, "uses": rd.uses, "done": rd.done, "meta": rd.meta,
                                "workers": [{"subtask": b.subtask, "status": b.status, "pruned": b.pruned,
                                             "start_reading": b.readings[0] if b.readings else None,
                                             "steps": [[s.kind, s.completion] for s in b.steps]} for b in rd.blocks]}
                               for rd in r.rounds],
                    "answer_text": r.answer_text}, ensure_ascii=False) + "\n")
    result["tool_stats"] = getattr(tools, "stats", {})
    if judge is not None:
        result["judge_stats"] = judge.stats
    (out / "per_question.json").write_text(json.dumps(per_q, ensure_ascii=False, indent=1))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
