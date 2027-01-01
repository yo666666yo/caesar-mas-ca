"""One Primus job with a mandatory out-of-set pilot and four decompose evaluations."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from broker import Broker
from gateway import Gateway, GatewayError, credentials, SERVERS, MODEL, tag
from snapshots import Journal
import resume

HERE = Path(os.environ["RM_HOME"])
STORE = Path(os.environ["RM_STORE"])
PRIVATE = HERE / "private"
GPU = int(os.environ["RM_NGPU"])
STAGE = Path(os.environ["ROLEMAS_LOCAL_DIR"])
COMMIT = "c63a836b7df3e5364acac50ea5de79d764979f85"
STOP = threading.Event()


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def prepare():
    for attempt in range(3):
        rc = subprocess.call(["bash", str(HERE / "prepare.sh")])
        if rc == 0:
            return
        print("PREPARE-ERROR", attempt + 1, rc, flush=True)
        if attempt < 2:
            time.sleep(12)
    raise RuntimeError("Preparation failed")


def preflight(client):
    for i in range(4):
        try:
            for name, method in SERVERS.items():
                if method not in [d["name"] for d in client.list_tools(name)]:
                    raise GatewayError(498, "WrongTool")
            models, _ = client.request("/compatible-mode/v1/models")
            if MODEL not in {r["id"] for r in models["data"]}:
                raise GatewayError(498, "MissingJudgeModel")
            print("BAILIAN-CONFIRMED", *SERVERS, MODEL, flush=True)
            return
        except Exception as exc:
            print("PREFLIGHT", str(exc) if isinstance(exc, GatewayError) else type(exc).__name__, flush=True)
            if i == 3 or (isinstance(exc, GatewayError) and exc.status in (401,402,403,498)):
                raise SystemExit(75)
            time.sleep(3 * (2 ** i))


def progress():
    results = PRIVATE / "results"
    msg = []
    for name in ("gaia_qwen3", "gaia_swarm", "browsecomp_qwen3", "browsecomp_swarm"):
        folder = results / (name + "_decompose")
        if not folder.is_dir():
            continue
        total = 127 if name.startswith("gaia") else 300
        b = 8 if GPU > (1 if name.endswith("qwen3") else 2) else 64
        n = sum(min(b, total - int(f.stem.split("_")[-1])) for f in (folder / "parts").glob("greedy_*.pkl"))
        try:
            data = json.loads((folder / "result.json").read_text())
            pct = round(data["greedy_accuracy"] * 100, 2)
            msg.append(f"{name}={total}/{total}@{pct}%")
        except (OSError, ValueError, KeyError):
            msg.append(f"{name}={n}/{total}")
    if msg:
        return " ".join(msg)
    try:
        phase = json.loads((PRIVATE / "pilot.json").read_text())["phase"]
        return "pilot=" + tag(phase)
    except (OSError,ValueError,KeyError):
        return "preflight"


def safe_tail():
    for path in sorted((PRIVATE / "results").glob("*.out")) + list(PRIVATE.glob("pilot.log")):
        with path.open("rb") as f:
            f.seek(max(path.stat().st_size - 3500, 0))
            lines = f.read().decode(errors="replace").splitlines()
        for line in lines[-12:]:
            if re.search(r"^(?:\[eval\]|STOPPED:|.*[Ee]rror:|Traceback|.*out of memory|.*Exception:)", line):
                if re.search(r"(?i)sk-[\w-]{6,}|secret|key=|authorization|https?://|token=|password|signature=", line):
                    continue
                print(path.name, line[:250], flush=True)


def monitor(journal, broker, proc):
    last_cache = last_print = 0
    last_report = ""
    fails = 0
    while True:
        rc = proc.poll()
        if STOP.is_set() and rc is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                rc = proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait()
        now = time.monotonic()
        current = broker.save()
        report = progress()
        if now - last_print > 90 or report != last_report or rc is not None:
            last_print, last_report = now, report
            status = f"{stamp()} {report} seg={journal.number} " + json.dumps(current, separators=(",", ":"))
            print("PROGRESS", status, flush=True)
            with (PRIVATE / "events.log").open("a") as f:
                print(status, file=f)
            try:
                (STORE / "progress.txt").write_text(status + "\n")
            except OSError:
                print("PROGRESS-WRITE-FAILED", flush=True)
        try:
            all_files = now - last_cache >= 150 or rc is not None
            if all_files or report != getattr(monitor, "saved", None) or rc is not None:
                journal.save(all_files)
                if all_files:
                    last_cache = now
                monitor.saved = report
                fails = 0
        except OSError as e:
            fails += 1
            print("SNAPSHOT-RETRY", type(e).__name__, fails, flush=True)
            if fails >= 6:
                raise
            time.sleep(6)
            continue
        if rc is not None:
            return rc
        STOP.wait(12)


def main():
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    # Start the asset checks while the one-use recipient is waiting for its envelope.
    with ThreadPoolExecutor(1) as pool:
        ready = pool.submit(prepare)
        client = Gateway(*credentials(STORE / "inbox", wait_s=2700, ready=ready))
        preflight(client)
        journal = Journal.for_job(PRIVATE, STORE, client.key, HERE / "recovery.pub")
        journal.restore()
        ready.result()
    metadata = {"commit": COMMIT, "provider": "Alibaba Cloud Model Studio Beijing",
                "search": "EnhancedSearch/search_pro", "fetch": "WebFetch/web_fetch",
                "judge": MODEL, "web_request_limit": 0, "cache":"bailian_enhanced_v2", "protocol":"numbered-web-v2",
                "git_tree": (HERE/"source.tree").read_text().strip(), "cache_initial":"empty, shared only among four formal groups",
                "gpu_count": GPU, "hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".sh", ".tree", ".patch")}}
    source = PRIVATE / "provenance.json"
    if journal.number or source.exists():
        raise RuntimeError("Expected fresh store")
    resume.recover_share(HERE, STORE, PRIVATE, client.key, metadata)
    resume.test_search(client)
    source.write_text(json.dumps(metadata, indent=2))
    journal.save()
    os.environ["RM_SOCKET"] = str(HERE / "service.sock")
    os.environ["RM_JUDGE"] = "https://" + client.host + "/compatible-mode/v1"
    signal.signal(signal.SIGTERM, lambda *a: STOP.set())
    signal.signal(signal.SIGINT, lambda *a: STOP.set())
    with Broker(os.environ["RM_SOCKET"], client, PRIVATE / "usage.json") as broker:
        broker.start()
        with (PRIVATE / "events.log").open("a") as f:
            print(stamp(), "START", file=f)
        proc = subprocess.Popen(["bash", str(HERE / "evaluate.sh")], start_new_session=True)
        try:
            rc = monitor(journal, broker, proc)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            broker.shutdown()
        safe_tail()
        if not rc:
            resume.unchanged(PRIVATE, metadata)
        total = broker.save()
        print("TOTALS", json.dumps(total), flush=True)
        if (PRIVATE / "pilot.json").is_file():
            pilot = json.loads((PRIVATE / "pilot.json").read_text())
            if pilot.get("passed"):
                early = pilot["usage"]
                later = {k: v - early.get(k, 0) for k,v in total.items()}
                if any(x<0 for x in later.values()):
                    raise ValueError("Usage counter regression")
                (PRIVATE / "pilot_usage.json").write_text(json.dumps(early,sort_keys=True))
                (PRIVATE / "formal_usage.json").write_text(json.dumps(later,sort_keys=True))
                print("FORMAL-TOTALS",json.dumps(later),flush=True)
        print("STATUS", rc, stamp(), progress(), flush=True)
        with (PRIVATE / "events.log").open("a") as f:
            print(stamp(), "EXIT", rc, file=f)
        journal.save()
        journal.final(success=not rc)
        if not rc:
            print("ROLEMAS-COMPLETE", stamp(), "854", flush=True)
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
