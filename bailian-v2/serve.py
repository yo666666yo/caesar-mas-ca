"""The services behind the v2 evaluations, on any machine: web search, pages and grading of Alibaba Cloud Model Studio (Bailian).

    python bailian-v2/serve.py --dir <directory>

In the original run this was a part of job.py, which needs the machine it ran on: a shared disk, sealed credentials, encrypted snapshots.
This program keeps only what an evaluation needs, and uses the same gateway.py and broker.py. It is the only one that has the key: the
evaluations talk to it through a socket in --dir (bridge.py) and get no credentials.

scripts/run_eval.sh starts and stops it. One for several programs that are started by hand:

    python bailian-v2/serve.py --dir /tmp/bailian > bailian.log 2>&1 &        # wait until the file /tmp/bailian/judge is there
    export RM_SOCKET=/tmp/bailian/service.sock RM_JUDGE=$(cat /tmp/bailian/judge) DEEPSEEK_API_KEY=local-broker
    python bailian-v2/bridge.py -m rolemas.evaluate ... --search deepseek --judge deepseek        # the bridge replaces both services

The key and the workspace id (ws-...) are read from the files BAILIAN_KEY_FILE and BAILIAN_WORKSPACE_FILE, by default
~/.rolemas/bailian_key and ~/.rolemas/bailian_workspace, both with mode 600. The key is never printed, logged or put into argv.
Exit status 75: the service refuses, which another attempt does not change.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from broker import Broker
from gateway import MODEL, SERVERS, Gateway, GatewayError

REFUSED = 75
IDLE = 1800             # seconds without a request after which nobody seems to be left, when the program that started this one is gone


def stop(why):
    print("STOPPED:", why, file=sys.stderr, flush=True)
    raise SystemExit(REFUSED)


def read(variable, name):
    path = Path(os.environ.get(variable) or Path.home() / ".rolemas" / name)
    try:
        value = path.read_text().strip()
    except OSError as exc:
        stop("{} cannot be read ({}); {} names another file".format(path, type(exc).__name__, variable))
    return value or stop("{} is empty".format(path))


def check(client):
    """The key is accepted, and the two tools and the judge can be used with it."""
    for wait in (3, 6, 12, 0):
        try:
            for server, tool in SERVERS.items():
                if tool not in [t["name"] for t in client.list_tools(server)]:
                    raise GatewayError(498, "no_tool_" + tool)
            models, _ = client.request("/compatible-mode/v1/models")
            if MODEL not in {m["id"] for m in models["data"]}:
                raise GatewayError(498, "no_model_" + MODEL)
            return
        except Exception as exc:  # noqa: BLE001 - the names of errors only, never their text
            why = str(exc) if isinstance(exc, GatewayError) else type(exc).__name__
            if not wait or (isinstance(exc, GatewayError) and exc.status in (401, 402, 403, 498)):
                stop("Model Studio cannot be used: " + why)
            time.sleep(wait)


def running(path):
    """Another one is already there."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(str(path))
        return True
    except OSError:
        return False


class Service(Broker):
    used = time.monotonic()

    def call(self, op, data):
        self.used = time.monotonic()
        return super().call(op, data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="for the socket; the path must be short (about 90 characters)")
    ap.add_argument("--usage", default="", help="file with the number of requests; counting goes on from there (default: in --dir)")
    ap.add_argument("--follow", action="store_true", help="stop by itself when the program that started this one is gone and no request has "
                                                          "come for half an hour")
    args = ap.parse_args()
    os.umask(0o077)
    folder, parent = Path(args.dir), os.getppid()
    folder.mkdir(parents=True, exist_ok=True)
    path, judge = folder / "service.sock", folder / "judge"
    if running(path):
        stop("another one is running in {}".format(folder))
    path.unlink(missing_ok=True)
    judge.unlink(missing_ok=True)
    try:
        client = Gateway(read("BAILIAN_WORKSPACE_FILE", "bailian_workspace"), read("BAILIAN_KEY_FILE", "bailian_key"))
    except ValueError:
        stop("the workspace id must look like ws-... (lower case letters and digits)")
    check(client)
    ended = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: ended.set())
    with Service(path, client, args.usage or folder / "usage.json") as broker:
        broker.start()
        judge.write_text("https://" + client.host + "/compatible-mode/v1")
        print("ready", flush=True)
        # An evaluation must never outlive this program: it would take every page for one that cannot be read.
        while not ended.wait(10) and not (args.follow and os.getppid() != parent and time.monotonic() - broker.used > IDLE):
            broker.save()
        broker.shutdown()
        print("usage", json.dumps(broker.save(), sort_keys=True), flush=True)
    path.unlink(missing_ok=True)
    judge.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
