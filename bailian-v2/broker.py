"""Local job service. Worker processes receive no credentials or raw provider errors."""
import collections
import json
import re
import socketserver
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from gateway import GatewayError, MODEL, tag
from fetch_status import classify, transport, digest, failure


def unpack(item):
    blocks = item.get("content", [])
    if not isinstance(blocks, list) or not blocks or "text" not in blocks[0]:
        raise GatewayError(498, "NoContent")
    try:
        data = json.loads(blocks[0]["text"])
    except (ValueError, TypeError):
        raise GatewayError(498, "UnknownFormat") from None
    if not isinstance(data, dict):
        raise GatewayError(498, "NotObject")
    return data


def hits(item, on_unusable=None):
    data = unpack(item)
    rows = data.get("pages")
    if not isinstance(rows, list):
        raise GatewayError(498, "NoPagesField")
    found = []
    for page in rows:
        if not isinstance(page, dict):
            continue
        url = page.get("url", "")
        body = page.get("content") or ""
        snippet = page.get("snippet") or ""
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        if not isinstance(body, str) or not isinstance(snippet, str) or not (body or snippet):
            continue
        found.append(dict(url=url, title=page.get("title") or "", summary=snippet, content=body))
    if rows and not found and on_unusable is not None:
        # A valid pages array can contain only entries without a supported
        # URL or usable text. No evidence can be shown for this query.
        # Keep malformed envelopes, missing pages and authorization errors fatal.
        on_unusable()
    return found


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            op, data = json.loads(self.rfile.readline(4 << 20))
            reply = self.server.call(op, data)
        except Exception as e:
            print("BROKER-IO", tag(type(e).__name__), flush=True)
            reply = (503, "broker")
        try:
            self.wfile.write(json.dumps(reply, ensure_ascii=False).encode() + b"\n")
        except OSError:
            pass


class Broker(socketserver.ThreadingUnixStreamServer):
    request_queue_size = 128
    daemon_threads = True

    def __init__(self, path, client, log):
        super().__init__(str(path), Handler)
        self.client = client
        self.log = Path(log)
        self.totals = collections.Counter()
        if self.log.exists():
            self.totals.update(json.loads(self.log.read_text()))
        self.lock = threading.Lock()
        self.stop_reason = None
        self.next_try = collections.defaultdict(float)
        self.delay = {"search": 0.20, "fetch": 0.20, "judge": 0.15}
        self.slots = {k: threading.BoundedSemaphore(12 if k == "judge" else 10) for k in self.delay}

    def start(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def save(self):
        with self.lock:
            summary = dict(self.totals)
        temp = self.log.with_suffix(".tmp")
        temp.write_text(json.dumps(summary, sort_keys=True))
        temp.replace(self.log)
        return summary

    def request(self, op, data):
        if op == "search" and isinstance(data, str):
            if not 1 <= len(data) <= 500:
                raise GatewayError(400, "InputLength")
            def count_unusable():
                with self.lock:
                    self.totals["search_unusable_pages"] += 1
            return hits(self.client.invoke("EnhancedSearch", {"query": data}), count_unusable)
        if op == "fetch" and isinstance(data, str):
            url = urlsplit(data)
            if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or len(data) > 2000:
                raise GatewayError(400, "InvalidUrl")
            try:
                return classify(self.client.invoke("WebFetch", {"url": data}))
            except GatewayError as error:
                status = error.status
                if status==404:
                    raise GatewayError(499,"BadFetchRoute") from None
                if status==200 and re.search("Throttl|RateLimit|TooManyRequests",error.code,re.I):
                    return failure("rate_limited",http=200,transient=True,rid=digest(error.request_id))
                return transport(status,error.code,digest(error.request_id))
            except (OSError, TimeoutError, ConnectionError):
                return transport(0,"network")
        if op == "judge" and data.get("model") == MODEL:
            doc, _ = self.client.request("/compatible-mode/v1/chat/completions", data, timeout=600)
            if doc.get("model") != MODEL or not doc.get("choices"):
                raise GatewayError(498, "UnexpectedJudge")
            with self.lock:
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    self.totals[k] += int(doc.get("usage", {}).get(k) or 0)
            return {"choices": [{"message": {"content": doc["choices"][0]["message"]["content"]}}]}
        raise GatewayError(499, "UnsupportedOperation")

    def call(self, op, data):
        if op=="usage" and data is None:
            with self.lock:
                return 200, dict(self.totals)
        if op not in self.slots:
            return 499, "UnsupportedOperation"
        with self.slots[op]:
            while True:
                with self.lock:
                    if self.stop_reason:
                        return self.stop_reason
                    wait = self.next_try[op] - time.monotonic()
                    if wait <= 0:
                        self.next_try[op] = time.monotonic() + self.delay[op]
                        self.totals[op + "_attempts"] += 1
                        break
                time.sleep(min(wait, 2))
            try:
                value = self.request(op, data)
                with self.lock:
                    if op=="fetch":
                        key = "fetch_ok" if value["body"] else "fetch_failed_" + value["outcome"]
                        self.totals[key] += 1
                        self.totals["fetch_api_http_" + str(value["http"] or "unknown")] += 1
                        if value["tool_error"]:
                            self.totals["fetch_is_error"] += 1
                        if value["status"]:
                            self.totals["fetch_target_" + str(value["status"])] += 1
                        if value["outcome"]=="rate_limited":
                            self.next_try[op] = max(self.next_try[op], time.monotonic()+2.0)
                            self.delay[op] = min(1.5, self.delay[op]*1.2)
                    else:
                        self.totals[op + "_ok"] += 1
                    if op == "search" and not value:
                        self.totals["search_empty"] += 1
                return 200, value
            except GatewayError as e:
                status, reason = e.status, e.code
                if status == 200:
                    # Internal bridge error. No HTTP 502 was observed.
                    status = 497
                if status == 404:
                    status = 499
            except Exception as e:
                status, reason = 503, tag(type(e).__name__)
            with self.lock:
                if re.search("Throttl|RateLimit|TooManyRequests", reason, re.I):
                    status = 429
                if status == 429:
                    self.next_try[op] = max(self.next_try[op], time.monotonic() + 2)
                    self.delay[op] = min(1.5, self.delay[op] * 1.2)
                if status in (401, 402, 403, 498, 499):
                    self.stop_reason = (status if op != "judge" or status < 498 else 403, reason)
                name = op + "_error_" + str(status)
                self.totals[name] += 1
                if self.totals[name] <= 5 or self.totals[name] % 50 == 0:
                    print("SERVICE", op, status, tag(reason), self.totals[name], flush=True)
                return self.stop_reason or (status, reason)
