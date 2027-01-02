"""Evaluate a team on GAIA or BrowseComp. A team is three models:

    --planner-model      the model that writes the plans of both rounds
    --worker-model       the model of the Workers
    --aggregator-model   the frozen Aggregator, the same one for every team that is compared (Qwen3-4B-Instruct-2507)

The teams of the main table (scripts/run_eval.sh runs all of them, with the same protocol, prompts and limits):
    Qwen3-4B    planner Qwen3-4B              workers Qwen3-4B
    SearchSwarm planner SearchSwarm-30B-A3B   workers Qwen3-4B            where our training starts
    RoleMAS      planner final_model/planner   workers final_model/worker  the same team after our training

    # GAIA validation, questions without attachments, live web search and judge by DeepSeek
    python -m rolemas.evaluate --bench gaia --data <gaia metadata.parquet> \
        --planner-model <planner> --worker-model <workers> --aggregator-model <Qwen3-4B-Instruct-2507> \
        --search deepseek --cache <shared cache dir> --judge deepseek --out results/gaia_<name>

    # BrowseComp: the 300 questions whose rows are in data/browsecomp_eval300_seed2027.json; with --rest the other 966
    python -m rolemas.evaluate --bench browsecomp --data <browse_comp_test_set.csv> \
        --planner-model <planner> --worker-model <workers> --aggregator-model <Qwen3-4B-Instruct-2507> \
        --search deepseek --cache <shared cache dir> --judge deepseek --out results/bc_<name>

Modes
    --mode decompose   the Planner's plans are executed (default)
    --mode control     no-decomposition control: in each round as many Workers as the Planner's plan has lines, the same
                       step budget, each Worker sent after the original question; after DONE nobody is sent.
                       Accuracy(decompose) - accuracy(control) is the decomposition gain reported in the paper.
    --prune-threshold  drop a subtask before execution when the Worker model expects its report to be worth less than the
                       threshold on its own (needs a RoleMAS-trained Worker model, whose readings are trained).

The key is read from the environment (DEEPSEEK_API_KEY, with --search tavily also TAVILY_API_KEY); it is never an argument.
Decoding is greedy; --samples n adds n sampled runs per question (avg@n, pass@n). The team answers after every round; its answers
after rounds 1, 2, 4 and 8 are graded too, which shows what the accuracy would be with fewer rounds (accuracy_after_round).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

from . import data as D
from . import evidence as E
from . import judge as J
from . import team as T
from .config import ANSWERING, load_config
from .runtime import build_tools, derive_seed, mean, spread
from .tools import ServiceError


def load_bench(args):
    if args.bench == "gaia":
        return D.load_gaia(args.data, text_only=not args.all_gaia)
    if args.bench == "browsecomp":
        return D.load_browsecomp_part(args.data, args.subset, args.rest)
    return D.load_jsonl(args.data)


def prune(rollouts, t, worker, cfg, source, threshold, numbered=False):
    """Drop a line of round t before execution when the reading of T.alone_read is below the threshold: what the team score is
    expected to be from the report of this line alone. The reading sees the question and the line, and needs no search. (The
    readings of the Worker credit do not fit here: they count in what later rounds add.) The best line of a plan is always kept."""
    jobs, samples = [], []
    for r in rollouts:
        for k, b in enumerate(r.rounds[t].blocks):
            jobs.append(b)
            samples.append(T.start_sample(r, t, k, worker, cfg, source, numbered))
    for b, values in zip(jobs, worker.read(samples)):
        b.expected = values[0]
    for r in rollouts:
        blocks = r.rounds[t].blocks
        best = max(range(len(blocks)), key=lambda k: blocks[k].expected, default=None)
        for k, b in enumerate(blocks):
            b.pruned = k != best and b.expected < threshold


def claim(part: Path) -> bool:
    """With --share several programs work on the batches of one evaluation; whoever creates this file does the batch."""
    try:
        os.close(os.open(str(part.with_suffix(".claim")), os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def run(rows, n_per_question, greedy, team, tools, cfg, source, args, seed, parts, stats):
    """The trajectories of all questions, args.batch at a time. Every finished batch is saved in the directory `parts`, so that an
    evaluation that is started again goes on from there."""
    import torch

    torch.manual_seed(seed)
    roles = (team.planner, team.worker, team.aggregator)

    def on_plan(rollouts, t):
        if args.mode == "control":
            for r in rollouts:
                T.control_round(r.rounds[t])
        if cfg.prune_threshold is not None:
            prune(rollouts, t, team.worker.model, cfg, source, cfg.prune_threshold, args.numbered_web_v2)

    starts = [T.Rollout(r["qid"], r["question"], r["answer"]) for r in rows for _ in range(n_per_question)]
    rollouts = []
    for s in range(0, len(starts), args.batch):
        part, t0, before = parts / "{}_{:05d}.pkl".format("greedy" if greedy else "sampled", s), time.time(), requests(tools)
        if args.share and (part.exists() or not claim(part)):
            continue
        if part.exists():
            print("[eval] the next batch was finished before", flush=True)
            done, tokens, *more = pickle.loads(part.read_bytes())
            asked = more[0] if more else {}
            for role, n in zip(roles, tokens):
                role.tokens += n
        elif args.collect:
            sys.exit("{} is missing: a batch is not finished yet".format(part))
        else:
            tokens, asked = [role.tokens for role in roles], dict(getattr(tools, "stats", {}))
            families = T.run_team(starts[s:s + args.batch], team, tools, cfg, source, greedy, on_plan=on_plan)
            done = [r for family in families for r in family]
            tokens = [role.tokens - n for role, n in zip(roles, tokens)]
            asked = {name: n - asked.get(name, 0) for name, n in getattr(tools, "stats", {}).items()}
            part.with_suffix(".tmp").write_bytes(pickle.dumps((done, tokens, asked)))
            part.with_suffix(".tmp").replace(part)
        for name, n in asked.items():
            stats[name] = stats.get(name, 0) + n
        rollouts += done
        calls = [sum(b.tool_calls for b in r.blocks) for r in done]
        print("[eval] {} / {} questions done | {} | this batch: {:.1f} rounds and {:.0f} tool calls per question, {} new web requests, "
              "{:.0f} min".format(len(rollouts), len(starts), time.strftime("%F %T"), mean(len(r.rounds) for r in done),
                                  mean(calls), requests(tools) - before, (time.time() - t0) / 60), flush=True)
    return rollouts


def requests(tools) -> int:
    return sum(n for name, n in getattr(tools, "stats", {}).items() if name.endswith("_requests"))


def same_settings(parts: Path, settings) -> None:
    """The saved batches in `parts` must come from the same command. Of the configuration only what matters for answering is
    compared: an evaluation that was begun before a setting of the training was added or renamed goes on."""
    parts.mkdir(parents=True, exist_ok=True)
    f = parts / "settings.json"
    text = json.dumps(settings, sort_keys=True, indent=1)
    new = parts / "settings.{}".format(os.getpid())             # several programs may do this at the same time (--share)
    before = json.loads(f.read_text()) if f.exists() else json.loads(text)
    before["config"] = {k: before["config"].get(k) for k in settings["config"]}
    before.setdefault("numbered_web_v2", False)                 # begun before there was this option
    if before != json.loads(text):
        sys.exit("{} holds batches that were made with other settings. Delete this directory or choose another --out.".format(parts))
    new.write_text(text)
    new.replace(f)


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


def after_rounds(rollouts, final, match, judge, limit):
    """Accuracy if the team had to stop after round 1, 2, 4, ...: the answer it had by then. final: the verdicts at the end; an
    answer that did not change until the end keeps its verdict, and equal answers are graded once."""
    known = {(i, T.extract_answer(r.answer_text)): v for i, (r, v) in enumerate(zip(rollouts, final))}
    then = {}
    for m in sorted({m for m in (1, 2, 4, 8) if m < limit} | {limit}):
        then[m] = [r.answers[min(m, len(r.answers)) - 1] for r in rollouts]
        new = {}
        for i, text in enumerate(then[m]):
            if (i, T.extract_answer(text)) not in known:
                new[i, T.extract_answer(text)] = text
        rule, llm, _ = grade([rollouts[i] for i, _ in new], list(new.values()), match, judge)
        known.update(zip(new, llm if llm is not None else rule))
    return {m: [known[i, T.extract_answer(text)] for i, text in enumerate(texts)] for m, texts in then.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=["gaia", "browsecomp", "jsonl"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--planner-model", required=True)
    ap.add_argument("--worker-model", required=True)
    ap.add_argument("--aggregator-model", required=True, help="frozen; the same one for every team that is compared")
    ap.add_argument("--planner-thinking", action="store_true", help="let the Planner think first (thinking checkpoints)")
    ap.add_argument("--numbered-web-v2", action="store_true", help="the v2 protocol: plans can only be numbered lines or DONE, a team without "
                                                                   "new findings is asked whether to go on, Workers open hits by number")
    ap.add_argument("--planner-max-new", type=int, default=0, help="token budget of a plan (raise it with thinking)")
    ap.add_argument("--mode", default="decompose", choices=["decompose", "control"])
    ap.add_argument("--search", default="deepseek", choices=["deepseek", "tavily", "corpus"])
    ap.add_argument("--cache", default="", help="web search cache; share it between all systems that are compared")
    ap.add_argument("--max-requests", type=int, default=0, help="stop when the cache holds this many web requests (0: no limit)")
    ap.add_argument("--index", default="", help="with --search corpus: address of the search engine of the training")
    ap.add_argument("--judge", default="deepseek", choices=["deepseek", "none"])
    ap.add_argument("--judge-url", default=J.DEEPSEEK_URL)
    ap.add_argument("--judge-model", default=J.DEEPSEEK_MODEL)
    ap.add_argument("--judge-key-env", default=J.DEEPSEEK_KEY_ENV)
    ap.add_argument("--judge-workers", type=int, default=4, help="requests to the judge at the same time")
    ap.add_argument("--all-gaia", action="store_true", help="include questions with attached files (not readable)")
    ap.add_argument("--subset", default=os.path.join("data", "browsecomp_eval300_seed2027.json"), help="BrowseComp: file with the row "
                                                                                                       "numbers of the fixed questions")
    ap.add_argument("--rest", action="store_true", help="BrowseComp: all the other questions instead")
    ap.add_argument("--samples", type=int, default=0, help="extra sampled runs per question")
    ap.add_argument("--limit", type=int, default=0, help="smoke runs: only the first n questions")
    ap.add_argument("--batch", type=int, default=64, help="rollouts per pass (progress and memory)")
    ap.add_argument("--share", action="store_true", help="one of several programs, each on its own GPUs, that divide the batches of this "
                                                         "evaluation among them (scripts/run_eval.sh)")
    ap.add_argument("--collect", action="store_true", help="after --share: grade the finished batches; no GPU is used")
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--prune-threshold", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--planner-device", default="", help="a second GPU for a large Planner, e.g. cuda:1 (default: --device)")
    ap.add_argument("--take-turns", action="store_true",
                    help="a large Planner on one GPU: it waits in CPU memory while the others are working, and they while it writes")
    ap.add_argument("--planner-base", default="", help="where the released model is that a trained Planner belongs to (default: the "
                                                       "place it had in the training)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from .policy import Policy, Turns

    cfg = load_config(args.config or None, args.set)
    if args.prune_threshold is not None:
        cfg.prune_threshold = args.prune_threshold
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_bench(args)
    if args.limit:
        rows = rows[:args.limit]
    tools, source = build_tools(args.search, args.index, args.cache, args.max_requests, args.numbered_web_v2)
    if args.numbered_web_v2 and (args.samples or args.planner_thinking or args.planner_max_new or
                                not getattr(tools, 'numbered_web', False)):
        raise SystemExit("--numbered-web-v2 does not work with --search tavily, --samples, --planner-thinking and --planner-max-new")
    leak_filter = tools.leaks.version if hasattr(tools, "leaks") else ""       # which pages no team gets to see (leaks.py)
    judge = None
    if args.judge == "deepseek" and not args.share:
        judge = J.LLMJudge(args.judge_url, args.judge_model, args.judge_key_env, workers=args.judge_workers, saved=out / "judge_replies.jsonl")
        if not judge.replies:                           # else the grading has begun before, and goes on
            judge.check()
    parts = out / "parts"
    same_settings(parts, dict({k: getattr(args, k) for k in ("planner_model", "worker_model", "aggregator_model", "planner_thinking",
                                                             "planner_max_new", "mode", "search", "batch", "seed")},
                              numbered_web_v2=args.numbered_web_v2, leak_filter=leak_filter,
                              config={k: getattr(cfg, k) for k in ANSWERING}, questions=[r["qid"] for r in rows]))

    loaded = {}

    def load(path, planner=False):                      # roles that are played by the same checkpoint share one copy
        device, thinking = args.device, planner and args.planner_thinking
        if planner and args.planner_device:
            device = args.planner_device
        key = os.path.abspath(path), device, thinking
        if key not in loaded:
            large = planner and args.planner_model not in (args.worker_model, args.aggregator_model)
            loaded[key] = Policy(path, device=device, trainable=False, base=args.planner_base if planner else "",
                                 gen_tokens=cfg.planner_gen_tokens if large else cfg.gen_tokens, on_cpu=args.take_turns,
                                 readout_plus=cfg.readout_plus, readout_minus=cfg.readout_minus,
                                 readout_scale=cfg.readout_scale, temperature=cfg.temperature, top_k=cfg.top_k,
                                 enable_thinking=thinking)
        return loaded[key]

    planner = worker = aggregator = None
    if not args.collect:
        planner, worker, aggregator = load(args.planner_model, planner=True), load(args.worker_model), load(args.aggregator_model)
    if args.take_turns and not args.collect:
        Turns([planner], [worker, aggregator])

    def make_team():
        return T.Team(T.Role(planner, args.planner_max_new, structured=args.numbered_web_v2), T.Role(worker), T.Role(aggregator))

    asked = {}                                          # web requests, those of earlier and other programs included
    match = J.gaia_match if args.bench == "gaia" else J.rule_match
    result = {"bench": args.bench, "mode": args.mode, "planner_model": args.planner_model,
              "worker_model": args.worker_model, "aggregator_model": args.aggregator_model, "n_questions": len(rows),
              "prune_threshold": cfg.prune_threshold, "judge": args.judge_model if judge else None,
              "search": getattr(tools, "name", args.search), "leak_filter": leak_filter, "config": cfg.to_dict()}
    if args.numbered_web_v2:
        from .plan_format import PROTOCOL
        result["protocol"] = PROTOCOL
    per_q = {r["qid"]: {"gold": r["answer"], "level": r.get("level", "")} for r in rows}
    for mode, n in (("greedy", 1), ("sampled", args.samples)):
        if n == 0:
            continue
        t0 = time.time()
        team = make_team()
        rollouts = run(rows, n, mode == "greedy", team, tools, cfg, source, args, derive_seed("eval", args.seed, mode), parts, asked)
        if args.share:
            continue
        preds = [T.extract_answer(r.answer_text) for r in rollouts]
        rule, llm, unparsed = grade(rollouts, [r.answer_text for r in rollouts], match, judge)
        main_score = llm if llm is not None else rule
        result[mode + "_accuracy"] = mean(main_score)
        result[mode + "_accuracy_rule"] = mean(rule)
        if llm is not None:
            result[mode + "_accuracy_llm"] = mean(llm)
            result[mode + "_judge_unparsed"] = unparsed
        then = after_rounds(rollouts, main_score, match, judge, cfg.rounds)
        first_score = then[1]
        result[mode + "_accuracy_after_round"] = {str(m): mean(v) for m, v in then.items()}
        result[mode + "_rounds"] = dict(spread([len(r.rounds) for r in rollouts]),
                                        ended={why: sum(r.ended == why for r in rollouts) for why in ("done", "rounds", "length")},
                                        malformed=sum(r.malformed for r in rollouts),
                                        wrong_to_right=sum(a < b for a, b in zip(first_score, main_score)),
                                        right_to_wrong=sum(a > b for a, b in zip(first_score, main_score)))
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
                    "qid": r.qid, "gold": r.gold, "answer": p, "answers": [T.extract_answer(a) for a in r.answers], "ended": r.ended,
                    "planner": [m["content"] for m in r.log if m["role"] == "assistant"],
                    "plan_events": r.plan_events, "malformed": r.malformed,
                    "rounds": [{"plan": rd.lines, "uses": rd.uses, "meta": rd.meta,
                                "workers": [{"subtask": b.subtask, "status": b.status, "pruned": b.pruned,
                                             "web_events": b.web_events,
                                             "expected_alone": b.expected if cfg.prune_threshold is not None else None,
                                             "steps": [[s.kind, s.completion] for s in b.steps]} for b in rd.blocks]}
                               for rd in r.rounds],
                    "answer_text": r.answer_text}, ensure_ascii=False) + "\n")
    if args.share:
        print("[eval] no batch is left for this program", flush=True)
        return
    result["tool_stats"] = asked
    if judge is not None:
        result["judge_stats"] = judge.stats
    (out / "per_question.json").write_text(json.dumps(per_q, ensure_ascii=False, indent=1))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    shutil.rmtree(parts)
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    try:
        main()
    except ServiceError as exc:
        print("STOPPED: {}. What is finished is kept; the same command goes on from there.".format(exc), file=sys.stderr)
        sys.exit(75)
