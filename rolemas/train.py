"""One training run of RoleMAS: updates of the Planner and of the Workers, all parameters of both; the Aggregator is frozen.

    python -m rolemas.train --planner-model <SearchSwarm-30B-A3B> --worker-model <Qwen3-4B-Instruct-2507> \
        --out runs/rolemas_s1 --seed 1 --offload --take-turns \
        --train-data <openresearcher dir>/train.jsonl --dev-data <openresearcher dir>/monitor.jsonl --index 127.0.0.1:8765

The Workers search a fixed corpus of 15 million web documents. The search engine is a program of its own (rolemas/corpus.py), which
scripts/run_train.sh starts and stops; --index is its address.

Three models. The Planner continues from SearchSwarm-30B-A3B and the Workers from Qwen3-4B-Instruct-2507; both are trained. The
Aggregator is a second copy of Qwen3-4B-Instruct-2507 (--aggregator-model, default: where the Workers start from) that is
never updated. So the team before training is exactly the SearchSwarm-30B-A3B row of the main table, and every team of the table
is answered and scored by the same Aggregator. Planner samples update the Planner model; Worker samples and the regression
of the readings update the Worker model.

Many GPUs: start it with torchrun, one process per GPU (scripts/run_train.sh does). The work is dealt out to all of them (crew.py),
and both models are trained with all their parameters, which are spread over the GPUs (shards.py). The rest of this text is about
one or two GPUs, where the Planner is trained with LoRA instead.

One GPU with 80 GB is enough with --take-turns: either the Planner is on it or the Workers and the Aggregator are. With a second
one, --planner-device cuda:1 saves the moving.

The team works as in the evaluation with the v2 protocol (rolemas/team.py): the Planner can only write numbered lines or DONE, which
limits the tokens it draws (rolemas/plan_format.py); it is asked whether to go on when the team finds nothing new; the Workers open
hits by number. Only the search is another one.

Per update: P questions; for each the team starts G times and works for up to cfg.rounds rounds, until the Planner writes DONE;
on its way every trajectory may be split in two (sampling, rolemas/team.py). Then, with forward passes only
(rolemas/credit.py): the team scores after every round, what every report is worth to the team, the scores of the reports on their
own, the readings, the step-level Worker credit, and the credit of every decision of the Planner. One clipped update on every
reply of the Planner and every Worker step, plus the regression of the readings. After the first update the run prints how many
rounds the team worked, how many steps the Workers took, how long the conversations are, and how long the rest will take.

Output: <out>/final_model/planner and <out>/final_model/worker, two models. (With one or two GPUs the first one holds only the LoRA
matrices and the place of the released model they belong to.) The Aggregator is not saved: it is the released model.

Resume: the full state (both models, fp32 master weights, optimisers, beta history, drift check) is written every
`save_every` updates to <out>/state and a restart of the same command continues from it. It refuses to do so when the run was begun
with other questions, with other settings, with another protocol or by an earlier version of this code with other settings: the readings
would have learned something else.
A non-finite loss or gradient skips the update of that model; three updates in a row with a failure stop the run (stopped.json).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from random import Random

from . import credit as CR
from . import judge as J
from . import team as T
from .config import MAY_CHANGE, load_config
from .data import load_jsonl
from .plan_format import PROTOCOL
from .runtime import append_json, build_tools, derive_seed, mean, question_ids


def starts(rows, n=1):
    return [T.Rollout(r["qid"], r["question"], r["answer"]) for r in rows for _ in range(n)]


def hits(rollouts, answers):
    return [float(J.rule_match(T.extract_answer(a), r.gold)) for r, a in zip(rollouts, answers)]


def dev_eval(team, tools, rows, cfg, source, seed):
    """Greedy accuracy by the string rule on held-out questions: a monitoring readout, never a training signal."""
    import torch

    torch.manual_seed(derive_seed("dev", seed))
    rollouts = [r for family in T.run_team(starts(rows), team, tools, cfg, source, greedy=True) for r in family]
    final = hits(rollouts, [r.answer_text for r in rollouts])
    return {"accuracy_rule": mean(final), "accuracy_rule_first_round": mean(hits(rollouts, [r.answers[0] for r in rollouts])),
            "n": len(rows), "workers_mean": mean(len(r.blocks) for r in rollouts), "rounds_mean": mean(len(r.rounds) for r in rollouts),
            "tool_calls_mean": mean(b.tool_calls for r in rollouts for b in r.blocks),
            "by_qid": {r.qid: h for r, h in zip(rollouts, final)}}


def update_models(models, samples, cfg):
    """One clipped update per trained model, on the samples of its own role. models: {"planner": ..., "worker": ...}. A model
    whose loss or gradient is not finite reports {"failed": reason} instead of its statistics."""
    out = {}
    for name, model in models.items():
        try:
            out[name] = model.update([s for s in samples if s.role == name], clip_eps=cfg.clip_eps, epochs=cfg.ppo_epochs,
                                     value_coef=cfg.value_coef, max_grad_norm=cfg.max_grad_norm,
                                     max_seq_tokens=cfg.max_plan_tokens if name == "planner" else cfg.max_seq_tokens)
        except FloatingPointError as exc:
            out[name] = {"failed": repr(exc)}
    return out


def save_models(models, path, with_master=False):
    """<path>/planner and <path>/worker."""
    for name, model in models.items():
        model.save(str(Path(path) / name), with_master=with_master)


def sample_record(r):
    return {"qid": r.qid, "gold": r.gold, "answers": r.answers, "scores": r.scores, "ended": r.ended, "split": r.split,
            "replies": [str(reply) for _, reply, _ in r.decided], "reviews": [t for t, (chat, _, _) in enumerate(r.decided) if chat.review],
            "rounds": [{"plan": rd.lines, "uses": rd.uses, "meta": rd.meta,
                        "workers": [{"subtask": b.subtask, "status": b.status, "forced": b.forced, "contribution": b.contribution,
                                     "alone": b.alone, "expected": b.expected, "readings": b.readings, "advantages": b.advantages,
                                     "steps": [[s.kind, s.completion, s.completion.stopped] for s in b.steps]}
                                    for b in rd.blocks]} for rd in r.rounds]}


def describe_update(info, rec, left):
    """Printed after the first update: how long the team and its Workers really work, and what the rest of the run will take."""
    steps, tokens, forced, n = info["steps"], info["tokens"], info["forced"], max(1, rec["workers_run"])
    rounds, ended, reviews = info["rounds"], info["ended"], info["reviews"]
    print("  {:.1f} rounds on average (90% within {}, longest {}); ended by DONE {}, by the round limit {}, by the length of the Planner's "
          "conversation {}".format(rounds["mean"], rounds["p90"], rounds["max"], ended["done"], ended["rounds"], ended["length"]))
    print("  asked {} times whether to go on without new findings, {} times the answer was DONE".format(reviews["asked"], reviews["done"]))
    print("  {} Workers: {:.1f} steps on average (90% within {}, longest {}); conversations of {:.0f} tokens on average (90% within "
          "{}, longest {}); {} of them trained".format(rec["workers_run"], steps.get("mean", 0), steps.get("p90"), steps.get("max"),
                                                       tokens.get("mean", 0), tokens.get("p90"), tokens.get("max"), info["workers_trained"]))
    print("  told to hand in: {:.0%} at the call limit, {:.0%} at the length limit; {} replies cut at the token limit".format(
        forced["calls"] / n, forced["length"] / n, info["worker_steps_cut"]))
    print("  generation {:.0f} s, credit {:.0f} s, update {:.0f} s, at most {} GB; about {:.0f} h for the {} updates that are left"
          .format(rec["sec_generate"], rec["sec_credit"], rec["sec_update"], rec["max_mem_gb"], left * rec["sec_total"] / 3600, left),
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planner-model", required=True, help="where the Planner starts from (SearchSwarm-30B-A3B)")
    ap.add_argument("--worker-model", required=True, help="where the Workers start from (Qwen3-4B-Instruct-2507)")
    ap.add_argument("--aggregator-model", default="", help="the frozen Aggregator (default: the --worker-model checkpoint)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-data", required=True, help="JSONL with qid, question and answer")
    ap.add_argument("--dev-data", default="", help="the same with questions that are not trained on: only looked at now and then")
    ap.add_argument("--search", default="corpus", choices=["corpus", "deepseek"])
    ap.add_argument("--index", default="", help="address of the offline search engine (python -m rolemas.corpus serve ...)")
    ap.add_argument("--cache", default="", help="web search cache directory (when the web is searched)")
    ap.add_argument("--config", default="", help="JSON file overriding the defaults (configs/default.json)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one setting")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--offload", action="store_true", help="keep fp32 master weights and AdamW state of the Workers on the CPU")
    ap.add_argument("--planner-device", default="", help="a second GPU for the Planner, e.g. cuda:1 (default: --device)")
    ap.add_argument("--take-turns", action="store_true",
                    help="one GPU: the Planner waits in CPU memory while the others are working, and they while it writes or is trained")
    ap.add_argument("--train-limit", type=int, default=0, help="smoke runs: use only the first n training questions")
    ap.add_argument("--no-dev", action="store_true")
    args = ap.parse_args()
    args.aggregator_model = args.aggregator_model or args.worker_model

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")     # the cache changes its size all the time
    import torch

    from .crew import Crew, Member
    from .policy import Policy, Turns

    crew = Crew(args.device) if int(os.environ.get("WORLD_SIZE", 1)) > 1 else None
    if crew:
        args.device, args.planner_device, args.take_turns = crew.device, "", False
    first = crew is None or crew.first          # the process that writes the files and prints
    everybody_waits = crew.wait if crew else lambda: None
    cfg = load_config(args.config or None, args.set)
    if args.seed is not None:
        cfg.seed = args.seed
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists() or (out / "stopped.json").exists():
        print("run already finished:", out)
        return
    state_dir = out / "state"
    begun = (state_dir / "state.json").exists()

    if crew:
        cfg.lora_rank = 0                       # many GPUs: all parameters of the Planner, too
    train_rows = load_jsonl(args.train_data)
    questions = "{} questions, {:x}".format(len(train_rows), derive_seed(*(r["qid"] + r["question"] for r in train_rows)))
    if begun:
        record = json.loads((out / "config.json").read_text())
        before = dict(record["config"], training_data=record.get("training_data"), protocol=record.get("protocol"))
        now = dict(cfg.to_dict(), training_data=questions, protocol=PROTOCOL)
        other = sorted(k for k in before.keys() | now.keys() if k not in MAY_CHANGE and before.get(k) != now.get(k))
        if other:
            sys.exit("{} was begun with other settings or by an earlier version of the code ({}) and cannot be continued. Delete this "
                     "directory or choose another --out (NAME for scripts/run_train.sh).".format(out, ", ".join(other)) if first else 1)

    dev_rows = load_jsonl(args.dev_data) if args.dev_data and not args.no_dev else []
    assert not ({r["qid"] for r in train_rows} & {r["qid"] for r in dev_rows}), "train / dev questions overlap"
    if args.train_limit:
        train_rows = train_rows[:args.train_limit]
    dev_rows = dev_rows[:cfg.dev_questions]
    tools, source = build_tools(args.search, args.index, args.cache, numbered=True)

    def load_policy(path, **how):
        # thinking stays off for every model, in training and in the evaluation of every team
        return Policy(path, seed=cfg.seed, offload=args.offload, weight_decay=cfg.weight_decay, train_tokens=cfg.train_tokens,
                      readout_plus=cfg.readout_plus, readout_minus=cfg.readout_minus, on_cpu=args.take_turns,
                      readout_scale=cfg.readout_scale, temperature=cfg.temperature, top_k=cfg.top_k, crew=crew,
                      **dict(dict(lr=cfg.lr, device=args.device, gen_tokens=cfg.gen_tokens), **how))

    if crew:                                    # many GPUs: all parameters of both models, each process keeps a part (shards.py)
        models = {name: Member(load_policy(path, lr=lr, gen_tokens=tokens, holder=crew.rank in crew.holds[name]), crew, name)
                  for name, path, lr, tokens in (("planner", args.planner_model, cfg.lr, cfg.planner_gen_tokens),
                                                 ("worker", args.worker_model, cfg.lr, cfg.gen_tokens))}
        aggregator = Member(load_policy(args.aggregator_model, trainable=False, holder=crew.rank in crew.holds["aggregator"]),
                            crew, "aggregator")
        print("[{}] ready: process {} of {}".format(crew.device, crew.rank, crew.size), flush=True)
    lora = dict(lr=cfg.planner_lr, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha) if cfg.lora_rank else {}
    if not crew:
        models = {"planner": load_policy(args.planner_model, device=args.planner_device or args.device,
                                         gen_tokens=cfg.planner_gen_tokens, **lora),
                  "worker": load_policy(args.worker_model)}
        aggregator = load_policy(args.aggregator_model, trainable=False)
    if args.take_turns:
        Turns([models["planner"]], [models["worker"], aggregator])
    team = T.Team(T.Role(models["planner"], structured=True), T.Role(models["worker"]), T.Role(aggregator))
    state = CR.CreditState(cfg)

    start, skipped_in_row = 0, 0
    if begun:
        saved = json.loads((state_dir / "state.json").read_text())
        for name, model in models.items():
            model.load(str(state_dir / "models" / name))
        state.load_state(saved["credit"])
        start, skipped_in_row = saved["updates"], saved.get("skipped_in_row", 0)
        for name in ("log.jsonl", "dev.jsonl", "samples.jsonl") if first else ():   # rows after the saved state are redone
            f = out / name
            if f.exists():
                keep = [l for l in f.read_text().splitlines() if l.strip()
                        and (json.loads(l)["update"] < start or (name == "dev.jsonl" and json.loads(l)["update"] == start))]
                f.write_text("".join(l + "\n" for l in keep))
        everybody_waits()
        if first:
            print("resumed at update", start, flush=True)
    elif first:
        for name in ("log.jsonl", "dev.jsonl", "samples.jsonl"):
            (out / name).unlink(missing_ok=True)
        (out / "config.json").write_text(json.dumps({"config": cfg.to_dict(), "training_data": questions, "protocol": PROTOCOL,
                                                     "args": vars(args)}, indent=1))

    if first:
        for name in ("state.old", "state.tmp"):
            shutil.rmtree(out / name, ignore_errors=True)

    def save_state(u):
        tmp = out / "state.tmp"
        if first:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
        everybody_waits()
        save_models(models, tmp / "models", with_master=True)
        everybody_waits()
        if not first:
            return everybody_waits()
        (tmp / "state.json").write_text(json.dumps({"updates": u, "credit": state.state(),
                                                    "skipped_in_row": skipped_in_row}))
        old = out / "state.old"                 # a killed run always finds a complete state: deleting the last one takes a while
        if state_dir.exists():
            state_dir.rename(old)
        tmp.rename(state_dir)
        shutil.rmtree(old, ignore_errors=True)
        everybody_waits()

    def run_dev(u):
        if not dev_rows:
            return
        t = time.time()
        rec = dev_eval(team, tools, dev_rows, cfg, source, cfg.seed)
        rec.update(update=u, seconds=round(time.time() - t, 1))
        if not first:
            return
        append_json(out / "dev.jsonl", rec)
        print("[dev] u={} accuracy_rule={:.3f} (n={})".format(u, rec["accuracy_rule"], rec["n"]), flush=True)

    if start == 0:
        run_dev(0)
    P, G = cfg.questions_per_update, cfg.plans_per_question
    for u in range(start, cfg.updates):
        t0 = time.time()
        torch.manual_seed(derive_seed("rollout", cfg.seed, u, *([crew.rank] if crew else [])))
        ids = question_ids(len(train_rows), cfg.seed, u, P)
        for role in (team.planner, team.worker, team.aggregator):
            role.tokens = 0
        families = T.run_team(starts([train_rows[i] for i in ids], G), team, tools, cfg, source,
                              rng=Random(derive_seed("split", cfg.seed, u)))
        groups = [families[p * G:(p + 1) * G] for p in range(P)]
        rollouts = [r for family in families for r in family]
        t_gen = time.time() - t0
        t1 = time.time()
        samples, info = CR.assign_credit(groups, models["worker"], aggregator, cfg, state, u,
                                         rng=Random(derive_seed("workers", cfg.seed, u)))
        if crew:
            crew.check_same([info["score_mean"], info["worker_scale"], info["planner_scale"], len(samples)])
        t_credit = time.time() - t1
        t2 = time.time()
        upd = update_models(models, samples, cfg)
        skipped_in_row = skipped_in_row + 1 if any("failed" in v for v in upd.values()) else 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        final = {id(r): hit for r, hit in zip(rollouts, hits(rollouts, [r.answer_text for r in rollouts]))}
        workers = [ln.block for ln in CR.executed_lines(groups)]
        rec = {"update": u, "seed": cfg.seed, "qids": [train_rows[i]["qid"] for i in ids],
               "accuracy_rule_sampled": mean(final.values()),
               "accuracy_rule_first_round": mean(hits(rollouts, [r.answers[0] for r in rollouts])),
               "questions_with_a_correct_answer": sum(any(final[id(r)] > 0 for family in group for r in family) for group in groups),
               "credit": info, "update_info": upd, "workers_run": len(workers),
               "gen_tokens": {name: getattr(team, name).tokens for name in ("planner", "worker", "aggregator")},
               "tool_calls_mean": mean(b.tool_calls for b in workers),
               "sec_generate": round(t_gen, 1), "sec_credit": round(t_credit, 1),
               "sec_update": round(time.time() - t2, 1), "sec_total": round(time.time() - t0, 1),
               "max_mem_gb": round(max([torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())] or [0]) / 2 ** 30, 1)}
        if first:
            append_json(out / "log.jsonl", rec)
            print("[u{}] S={:.3f} (first round {:.3f}) acc={:.3f} beta={:.2f} rounds={:.1f} gen={:.0f}s credit={:.0f}s total={:.0f}s".format(
                u, info["score_mean"], info["first_score_mean"], rec["accuracy_rule_sampled"], info["beta"],
                info["rounds"]["mean"], t_gen, t_credit, rec["sec_total"]), flush=True)
        if first and u == start:
            describe_update(info, rec, cfg.updates - u - 1)
        if first and (u == 0 or (u + 1) % 5 == 0):
            for b, r in enumerate(families[0]):                 # one trajectory, or the two halves of a split one
                append_json(out / "samples.jsonl", dict(update=u, branch=b, **sample_record(r)))
        if skipped_in_row >= 3:
            run_dev(u + 1)
            if first:
                (out / "stopped.json").write_text(json.dumps({"update": u, "reason": "three non-finite updates in a row",
                                                              "last": upd}))
            return
        if cfg.dev_every and (u + 1) % cfg.dev_every == 0 and u + 1 < cfg.updates:
            run_dev(u + 1)
        if cfg.save_every and (u + 1) % cfg.save_every == 0 and u + 1 < cfg.updates:
            save_state(u + 1)
    run_dev(cfg.updates)
    save_models(models, out / "final_model")
    everybody_waits()
    if not first:
        return
    (out / "credit_state.json").write_text(json.dumps(state.state()))
    (out / "done.json").write_text(json.dumps({"updates": cfg.updates, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    shutil.rmtree(state_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
