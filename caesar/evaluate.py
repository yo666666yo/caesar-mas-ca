"""Evaluate a team on GAIA or BrowseComp. A team is two models:

    --planner-model   the model that writes the plan
    --worker-model    the model that plays the Workers and the Aggregator (default: the planner model)

The teams of the main table (scripts/run_eval.sh runs all of them):
    Qwen3-4B    planner Qwen3-4B              workers Qwen3-4B
    WideSeek    planner WideSeek-R1-4b        workers Qwen3-4B            where our training starts
    CAESAR      planner final_model/planner   workers final_model/worker  the same team after our training

    # GAIA validation, questions without attachments, live web search (Tavily), DeepSeek judge
    python -m caesar.evaluate --bench gaia --data <gaia metadata.parquet> \
        --planner-model <planner> --worker-model <Qwen3-4B-Instruct-2507> \
        --search tavily --cache <shared cache dir> --judge deepseek --out results/gaia_<name>

    # BrowseComp, 300 questions fixed by seed (rows saved in data/browsecomp_eval300_seed2027.json)
    python -m caesar.evaluate --bench browsecomp --data <browse_comp_test_set.csv> \
        --exclude-train <browsecomp-plus dir> --planner-model <planner> --worker-model <base> \
        --search tavily --cache <shared cache dir> --judge deepseek --out results/bc_<name>

Modes
    --mode decompose   the Planner's plan is executed (default)
    --mode control     no-decomposition control: the same number of Workers as the plan has lines, the same step
                       budget, each Worker sent after the original question. Accuracy(decompose) - accuracy(control)
                       is the decomposition gain reported in the paper.
    --prune-threshold  drop a subtask before execution when the Worker model's start reading is below the
                       threshold (needs a CAESAR-trained Worker model, whose readings are trained).

Keys are read from the environment (TAVILY_API_KEY, DEEPSEEK_API_KEY); they are never arguments.
Decoding is greedy; --samples n adds n sampled runs per question (avg@n, pass@n).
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
from .runtime import build_tools, derive_seed, mean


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


def prune(rollouts, worker, cfg, source, threshold):
    """Drop a line before execution when its start reading is below the threshold. The start reading sees the
    question, the whole plan and the line, and needs no search. The best line of a plan is always kept."""
    jobs, contexts = [], []
    for r in rollouts:
        for k, b in enumerate(r.blocks):
            jobs.append((r, k))
            contexts.append(T.start_read_context(r.question, r.lines, k, b.subtask, worker.chat, cfg, source))
    for (r, k), v in zip(jobs, worker.read(contexts)):
        r.blocks[k].readings = [float(v)]
    for r in rollouts:
        best = max(range(len(r.blocks)), key=lambda k: r.blocks[k].readings[0])
        for k, b in enumerate(r.blocks):
            b.pruned = k != best and b.readings[0] < threshold


def run(rows, n_per_question, greedy, planner, worker, tools, cfg, source, args, seed):
    import torch

    torch.manual_seed(seed)
    count = {"planner": 0, "worker": 0}

    def gen_planner(prompts, max_new, g=False):
        outs = planner.generate(prompts, args.planner_max_new or max_new, g)
        count["planner"] += planner.count_tokens(outs)
        return outs

    def gen_worker(prompts, max_new, g=False):
        outs = worker.generate(prompts, max_new, g)
        count["worker"] += worker.count_tokens(outs)
        return outs

    rollouts = [T.Rollout(r["qid"], r["question"], r["answer"]) for r in rows for _ in range(n_per_question)]
    for s in range(0, len(rollouts), args.batch):
        part = rollouts[s:s + args.batch]
        T.run_planner(part, gen_planner, planner.chat, cfg, source, greedy)
        if args.mode == "control":
            for r in part:
                r.meta["planned_lines"] = len(r.blocks)
                T.control_plan(r, len(r.blocks))
        if cfg.prune_threshold is not None:
            prune(part, worker, cfg, source, cfg.prune_threshold)
        T.run_workers([(r, k) for r in part for k in range(len(r.blocks))], gen_worker, worker.chat, tools, cfg,
                      source, greedy)
        T.run_aggregator(part, gen_worker, worker.chat, cfg, greedy)
        print("[eval] {} / {} rollouts".format(min(s + args.batch, len(rollouts)), len(rollouts)), flush=True)
    return rollouts, count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=["gaia", "browsecomp", "bcp", "jsonl"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--planner-model", required=True)
    ap.add_argument("--worker-model", default="", help="Workers and Aggregator (default: the planner model)")
    ap.add_argument("--planner-thinking", action="store_true", help="let the Planner think first (thinking checkpoints)")
    ap.add_argument("--planner-max-new", type=int, default=0, help="token budget of the Planner (raise it with thinking)")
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

    def load(path, thinking=False):
        return Policy(path, device=args.device, trainable=False, gen_tokens=cfg.gen_tokens,
                      readout_plus=cfg.readout_plus, readout_minus=cfg.readout_minus,
                      readout_scale=cfg.readout_scale, temperature=cfg.temperature, top_k=cfg.top_k,
                      enable_thinking=thinking)

    planner = load(args.planner_model, args.planner_thinking)
    worker_path = args.worker_model or args.planner_model
    worker = planner if (worker_path == args.planner_model and not args.planner_thinking) else load(worker_path)
    match = J.gaia_match if args.bench == "gaia" else J.rule_match

    result = {"bench": args.bench, "mode": args.mode, "planner_model": args.planner_model,
              "worker_model": worker_path, "n_questions": len(rows), "prune_threshold": cfg.prune_threshold,
              "judge": args.judge_model if judge else None, "config": cfg.to_dict()}
    per_q = {r["qid"]: {"gold": r["answer"], "level": r.get("level", "")} for r in rows}
    for mode, n in (("greedy", 1), ("sampled", args.samples)):
        if n == 0:
            continue
        t0 = time.time()
        rollouts, count = run(rows, n, mode == "greedy", planner, worker, tools, cfg, source, args,
                              derive_seed("eval", args.seed, mode))
        preds = [T.extract_answer(r.answer_text) for r in rollouts]
        rule = [float(match(p, r.gold)) for p, r in zip(preds, rollouts)]
        llm = None
        if judge is not None:
            grades = judge.grade([{"question": r.question, "response": p if p is not None else r.answer_text,
                                   "answer": r.gold} for p, r in zip(preds, rollouts)])
            llm = [float(bool(g)) for g in grades]
            result[mode + "_judge_unparsed"] = sum(g is None for g in grades)
        main_score = llm if llm is not None else rule
        result[mode + "_accuracy"] = mean(main_score)
        result[mode + "_accuracy_rule"] = mean(rule)
        if llm is not None:
            result[mode + "_accuracy_llm"] = mean(llm)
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
            "planner_tokens_per_question": count["planner"] / max(1, len(rollouts)),
            "worker_tokens_per_question": count["worker"] / max(1, len(rollouts)),
            "reports": {s: sum(b.status == s for b in executed)
                        for s in (E.VERIFIED, E.FABRICATED, E.UNSUPPORTED, E.EMPTY)},
            "seconds": round(time.time() - t0, 1)}
        for i, r in enumerate(rows):
            per_q[r["qid"]][mode] = main_score[i * n:(i + 1) * n]
            per_q[r["qid"]][mode + "_rule"] = rule[i * n:(i + 1) * n]
        with (out / "{}_{}.jsonl".format(args.bench, mode)).open("w") as f:
            for r, p in zip(rollouts, preds):
                f.write(json.dumps({
                    "qid": r.qid, "gold": r.gold, "answer": p, "plan": r.lines, "meta": r.meta,
                    "workers": [{"subtask": b.subtask, "status": b.status, "pruned": b.pruned,
                                 "start_reading": b.readings[0] if b.readings else None,
                                 "steps": [[s.kind, s.completion] for s in b.steps]} for b in r.blocks],
                    "answer_text": r.answer_text}, ensure_ascii=False) + "\n")
    result["tool_stats"] = getattr(tools, "stats", {})
    if judge is not None:
        result["judge_stats"] = judge.stats
    (out / "per_question.json").write_text(json.dumps(per_q, ensure_ascii=False, indent=1))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
