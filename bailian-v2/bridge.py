"""Run the pinned evaluator, translating only its two external service interfaces."""
import io
import json
import os
import runpy
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request

from gateway import MODEL


def request(op, data):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(700)
        client.connect(os.environ["RM_SOCKET"])
        client.sendall(json.dumps([op, data]).encode() + b"\n")
        with client.makefile("rb") as stream:
            reply = json.loads(stream.readline())
    if reply[0] != 200:
        raise urllib.error.HTTPError("bailian/" + op, reply[0], reply[1], {}, None)
    return reply[1]


def evaluate():
    from rolemas import tools

    base = os.environ["RM_JUDGE"]
    if not base.startswith("https://ws-") or not base.endswith(".cn-beijing.maas.aliyuncs.com/compatible-mode/v1"):
        raise SystemExit("Bad Model Studio host")
    # The original script checks an environment variable even when there is no
    # external access by a worker. Use an inert label. Only the parent can sign.
    if os.environ.get("DEEPSEEK_API_KEY") != "local-broker":
        raise SystemExit("Unexpected credentials in worker")

    from enhanced_web import Enhanced
    Enhanced.request = staticmethod(request)

    def judge_only(req, *args, **kwargs):
        if not isinstance(req, urllib.request.Request) or req.full_url != base + "/chat/completions":
            raise SystemExit("Blocked unexpected request")
        payload = json.loads(req.data)
        if payload["model"] != MODEL:
            raise SystemExit("Unexpected judge model")
        try:
            return io.BytesIO(json.dumps(request("judge", payload)).encode())
        except urllib.error.HTTPError as e:
            if e.code in (498, 499):
                raise urllib.error.HTTPError("bailian/judge", 403, "invalid response", {}, None) from None
            raise

    tools.DeepSeekTools = Enhanced
    urllib.request.urlopen = judge_only
    sys.argv.extend(["--numbered-web-v2", "--judge-url", base, "--judge-model", MODEL])
    runpy.run_module("rolemas.evaluate", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    if sys.argv[1:3] == ["-m", "rolemas.evaluate"]:
        del sys.argv[:2]
        evaluate()
    elif sys.argv[1:2] == ["scripts/collect_results.py"]:
        del sys.argv[0]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        raise SystemExit("Only run_baselines.sh is supported")
