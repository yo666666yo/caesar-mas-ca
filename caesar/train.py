"""One training run of CAESAR: full-parameter updates of one shared model that plays Planner, Workers and Aggregator.

    python -m caesar.train --model <Qwen3-4B-Instruct-2507> --out runs/caesar_s1 --seed 1 \
        --train-kind bcp --train-data <browsecomp-plus dir> --search bm25 --index <bm25 index> --offload

Per update: P questions; for each the Planner writes G plans and every plan is executed once (sampling). Then,
with forward passes only (caesar/credit.py): the team score of every plan, the leave-one-out contribution of every
report, the readings, the step-level Worker credit, and the Planner credit with luck correction and sibling swaps.
One clipped update on every Planner plan and every Worker step, plus the regression of the readings.

Resume: the full state (model, fp32 master weights, optimiser, beta history, drift check) is written every
`save_every` updates to <out>/state and a restart of the same command continues from it. A non-finite loss or
gradient skips that update; three in a row stop the run (stopped.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from . import credit as CR
from . import judge as J
from . import team as T
from .config import load_config
from .runtime import append_json, build_tools, derive_seed, load_rows, mean, question_ids


def make_groups(rows, ids, G):
    return [[T.Rollout(rows[i]["qid"], rows[i]["question"], rows[i]["answer"]) for _ in range(G)] for i in ids]


def dev_eval(policy, tools, rows, cfg, source, seed):
    """Greedy accuracy by the string rule on held-out questions: a monitoring readout, never a training signal."""
    import torch

    torch.manual_seed(derive_seed("dev", seed))
    rollouts = [T.Rollout(r["qid"], r["question"], r["answer"]) for r in rows]
    T.run_team(rollouts, policy.generate, policy.chat, tools, cfg, source, greedy=True)
    hits = [float(J.rule_match(T.extract_answer(r.answer_text), r.gold)) for r in rollouts]
    return {"accuracy_rule": mean(hits), "n": len(rows), "lines_mean": mean(len(r.blocks) for r in rollouts),
            "tool_calls_mean": mean(b.tool_calls for r in rollouts for b in r.blocks),
            "by_qid": {r.qid: h for r, h in zip(rollouts, hits)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="base model directory or hub id (Qwen3-4B-Instruct-2507)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-kind", default="bcp", choices=["bcp", "jsonl"])
    ap.add_argument("--train-data", required=True, help="BrowseComp-Plus directory, or a JSONL of question / answer")
    ap.add_argument("--dev-data", default="", help="JSONL of held-out questions (bcp: the test split is used)")
    ap.add_argument("--search", default="bm25", choices=["bm25", "tavily"])
    ap.add_argument("--index", default="", help="BM25 index directory (python -m caesar.tools build ...)")
    ap.add_argument("--cache", default="", help="web search cache directory (with --search tavily)")
    ap.add_argument("--config", default="", help="JSON file overriding the defaults (configs/default.json)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one setting")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--offload", action="store_true", help="keep fp32 master weights and AdamW state on the CPU")
    ap.add_argument("--train-limit", type=int, default=0, help="smoke runs: use only the first n training questions")
    ap.add_argument("--no-dev", action="store_true")
    args = ap.parse_args()

    import torch

    from .policy import Policy

    cfg = load_config(args.config or None, args.set)
    if args.seed is not None:
        cfg.seed = args.seed
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists() or (out / "stopped.json").exists():
        print("run already finished:", out)
        return

    train_rows = load_rows(args.train_kind, args.train_data, "train")
    dev_rows = []
    if not args.no_dev:
        if args.dev_data:
            dev_rows = load_rows("jsonl", args.dev_data)
        elif args.train_kind == "bcp":
            dev_rows = load_rows("bcp", args.train_data, "test")
    assert not ({r["qid"] for r in train_rows} & {r["qid"] for r in dev_rows}), "train / dev questions overlap"
    if args.train_limit:
        train_rows = train_rows[:args.train_limit]
    dev_rows = dev_rows[:cfg.dev_questions]
    tools, source = build_tools(args.search, args.index, args.cache)
    policy = Policy(args.model, lr=cfg.lr, seed=cfg.seed, device=args.device, offload=args.offload,
                    weight_decay=cfg.weight_decay, train_tokens=cfg.train_tokens, gen_tokens=cfg.gen_tokens,
                    readout_plus=cfg.readout_plus, readout_minus=cfg.readout_minus,
                    readout_scale=cfg.readout_scale, temperature=cfg.temperature, top_k=cfg.top_k)
    state = CR.CreditState(cfg)
    gen_count = {"tokens": 0}

    def generate(prompts, max_new, greedy=False):
        outs = policy.generate(prompts, max_new, greedy)
        gen_count["tokens"] += policy.count_tokens(outs)
        return outs

    state_dir = out / "state"
    start, skipped_in_row = 0, 0
    if (state_dir / "state.json").exists():
        saved = json.loads((state_dir / "state.json").read_text())
        policy.load(str(state_dir / "model"))
        state.load_state(saved["credit"])
        start, skipped_in_row = saved["updates"], saved.get("skipped_in_row", 0)
        for name in ("log.jsonl", "dev.jsonl", "samples.jsonl"):   # rows after the saved state are redone
            f = out / name
            if f.exists():
                keep = [l for l in f.read_text().splitlines() if l.strip()
                        and (json.loads(l)["update"] < start or (name == "dev.jsonl" and json.loads(l)["update"] == start))]
                f.write_text("".join(l + "\n" for l in keep))
        print("resumed at update", start, flush=True)
    else:
        for name in ("log.jsonl", "dev.jsonl", "samples.jsonl"):
            (out / name).unlink(missing_ok=True)
        (out / "config.json").write_text(json.dumps({"config": cfg.to_dict(), "args": vars(args)}, indent=1))

    def save_state(u):
        tmp = out / "state.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        policy.save(str(tmp / "model"), with_master=True)
        (tmp / "state.json").write_text(json.dumps({"updates": u, "credit": state.state(),
                                                    "skipped_in_row": skipped_in_row}))
        shutil.rmtree(state_dir, ignore_errors=True)
        tmp.rename(state_dir)

    def run_dev(u):
        if not dev_rows:
            return
        t = time.time()
        rec = dev_eval(policy, tools, dev_rows, cfg, source, cfg.seed)
        rec.update(update=u, seconds=round(time.time() - t, 1))
        append_json(out / "dev.jsonl", rec)
        print("[dev] u={} accuracy_rule={:.3f} (n={})".format(u, rec["accuracy_rule"], rec["n"]), flush=True)

    if start == 0:
        run_dev(0)
    P, G = cfg.questions_per_update, cfg.plans_per_question
    for u in range(start, cfg.updates):
        t0 = time.time()
        torch.manual_seed(derive_seed("rollout", cfg.seed, u))
        ids = question_ids(len(train_rows), cfg.seed, u, P)
        groups = make_groups(train_rows, ids, G)
        rollouts = [r for group in groups for r in group]
        gen_count["tokens"] = 0
        T.run_team(rollouts, generate, policy.chat, tools, cfg, source)
        t_gen = time.time() - t0
        t1 = time.time()
        policy_samples, value_samples, info = CR.assign_credit(groups, policy, cfg, state, u, source)
        t_credit = time.time() - t1
        t2 = time.time()
        try:
            upd = policy.update([(s.prompt, s.tokens, s.advantage) for s in policy_samples],
                                [(v.context, v.target) for v in value_samples], clip_eps=cfg.clip_eps,
                                epochs=cfg.ppo_epochs, value_coef=cfg.value_coef, max_grad_norm=cfg.max_grad_norm,
                                max_seq_tokens=cfg.max_seq_tokens)
            skipped_in_row = 0
        except FloatingPointError as exc:
            upd = {"skipped": repr(exc)}
            skipped_in_row += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hits = [float(J.rule_match(T.extract_answer(r.answer_text), r.gold)) for r in rollouts]
        rec = {"update": u, "seed": cfg.seed, "qids": [train_rows[i]["qid"] for i in ids],
               "accuracy_rule_sampled": mean(hits),
               "questions_with_a_correct_plan": sum(1 for p in range(P) if max(hits[p * G:(p + 1) * G]) > 0),
               "credit": info, "update_info": upd, "gen_tokens": gen_count["tokens"],
               "tool_calls_mean": mean(b.tool_calls for r in rollouts for b in r.blocks),
               "sec_generate": round(t_gen, 1), "sec_credit": round(t_credit, 1),
               "sec_update": round(time.time() - t2, 1), "sec_total": round(time.time() - t0, 1),
               "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if torch.cuda.is_available() else 0}
        append_json(out / "log.jsonl", rec)
        print("[u{}] S={:.3f} acc={:.3f} beta={:.2f} swaps={:.2f} gen={:.0f}s credit={:.0f}s total={:.0f}s".format(
            u, info["score_mean"], rec["accuracy_rule_sampled"], info["beta"], info["swap"]["accept_rate"],
            t_gen, t_credit, rec["sec_total"]), flush=True)
        if u == 0 or (u + 1) % 5 == 0:
            r = rollouts[0]
            append_json(out / "samples.jsonl", {
                "update": u, "qid": r.qid, "gold": r.gold, "plan": r.lines, "score": r.score,
                "answer": r.answer_text,
                "workers": [{"subtask": b.subtask, "status": b.status, "contribution": b.contribution,
                             "readings": b.readings, "advantages": b.advantages,
                             "steps": [[s.kind, s.completion, s.completion.stopped] for s in b.steps]} for b in r.blocks]})
        if skipped_in_row >= 3:
            (out / "stopped.json").write_text(json.dumps({"update": u, "reason": "three non-finite updates in a row"}))
            run_dev(u + 1)
            return
        if cfg.dev_every and (u + 1) % cfg.dev_every == 0 and u + 1 < cfg.updates:
            run_dev(u + 1)
        if cfg.save_every and (u + 1) % cfg.save_every == 0 and u + 1 < cfg.updates:
            save_state(u + 1)
    run_dev(cfg.updates)
    policy.save(str(out / "final_model"))
    (out / "credit_state.json").write_text(json.dumps(state.state()))
    (out / "done.json").write_text(json.dumps({"updates": cfg.updates, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    shutil.rmtree(state_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
