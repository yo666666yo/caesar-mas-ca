"""Worker-facing EnhancedSearch and WebFetch. HTTP requests go through the private broker."""
from __future__ import annotations

import fcntl
import json
import re
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit, urlunsplit, unquote

from rolemas import tools
from fetch_status import digest, failure, TRANSIENT


def canonical(url):
    # Fragments are local to the document. Keep path case, escaping and query.
    u = urlsplit(url)
    if (u.scheme not in ("http","https") or not u.hostname or u.username is not None or u.password is not None
            or any(ord(c)<33 for c in url) or len(url)>2000):
        raise ValueError("Unusable result address")
    return urlunsplit((u.scheme,u.netloc.lower(),u.path or "/",u.query,""))


def lookup_query(url):
    u = urlsplit(url)
    tail = " ".join(re.findall(r"[\w]+", unquote(u.path).replace("_"," ")))[:185]
    return ("site:"+u.hostname+" "+tail).strip()[:500]


class Enhanced(tools.DeepSeekTools):
    name, key_env = "bailian_enhanced_v2", "DEEPSEEK_API_KEY"
    numbered_web = True
    canonical_url = staticmethod(canonical)
    URL = ""
    refuses = {401:"access rejected",402:"insufficient balance",403:"permission denied",
               498:"unexpected tool response",499:"wrong API route"}
    request = None

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._lock = threading.Lock()
        self._locks = self.cache.parent / (self.cache.name+".locks")
        self._locks.mkdir(parents=True,exist_ok=True,mode=0o700)

    def count(self,k):
        with self._lock:
            self.stats[k] = self.stats.get(k,0)+1

    def _hits(self,query,count):
        rows = self.request("search",query[:500])
        result = []
        for row in rows:
            try:
                url = canonical(row["url"])
            except (ValueError,KeyError,TypeError):
                continue
            item = dict(row,url=url)
            result.append(item)
            excerpt = tools.plain_text(item.get("summary"))
            if excerpt and tools.shorten(excerpt)!=excerpt:
                # Keep the unclipped provider excerpt, but never label a snippet as page text.
                f = self._file("excerpt",[url],".snippet")
                if not f.exists():
                    self._write(f,excerpt)
        if rows and not result:
            self._stop("EnhancedSearch returned only invalid addresses")
        return result[:count]

    def _ask(self,kind,arg):
        if kind!="search":
            raise ValueError("Use the status-aware open path")
        return super()._ask(kind,arg)

    def _try_fetch(self,url):
        self._check_limit()
        self.count("open_requests")
        try:
            return self.request("fetch",url)
        except urllib.error.HTTPError as exc:
            if exc.code in self.refuses:
                self._stop(self.refuses[exc.code])
            return failure("http_error",http=exc.code,transient=exc.code in TRANSIENT)
        except (OSError,TimeoutError):
            return failure("network_error",transient=True)

    def _fallback(self,url):
        # A longer excerpt from the very same result can be used without a second search.
        full = self._file("excerpt",[url],".snippet")
        if full.exists():
            return "excerpt",json.loads(full.read_text()),"expanded_snippet"
        self.count("lookup_calls")
        query = lookup_query(url)
        # In contrast to a host-only lookup, require the entire path and query to match.
        # Use the same search cache, auth checks, and search backoff as a normal search.
        matches = self._answer("search",[query,7])
        for item in matches:
            found = item["docid"]
            if urlsplit(found)[1:] != urlsplit(url)[1:]:
                continue
            page = self._file("open",[found],".page")
            if page.exists():
                return "search_page",json.loads(page.read_text()),"same_url"
            extra = self._file("excerpt",[found],".snippet")
            text = json.loads(extra.read_text()) if extra.exists() else item.get("text","")
            if text.strip():
                return "excerpt",text,"same_url"
        return "unavailable","","no_same_url"

    def _get(self,url):
        page = self._file("open",[url],".page")
        record = self._file("fetch-v2",[url])
        previous = False
        if page.exists():
            self.count("cache_hits")
            return json.loads(page.read_text()),dict(outcome="search_page",cache=True,attempts=[],doc=digest(url))
        if record.exists():
            saved = json.loads(record.read_text())
            if not saved["expires"] or time.time()<saved["expires"]:
                self.count("cache_hits")
                return saved["text"],dict(saved["meta"],cache=True,attempts=[])
            previous = True
        attempts = []
        response = self._try_fetch(url)
        for attempt in (1,2):
            if attempt==2:
                self.count("open_retries")
                time.sleep(2.0 if response["outcome"]=="rate_limited" else 1.0)
                response = self._try_fetch(url)
            attempts.append(dict(attempt=attempt, **{k:response[k] for k in ("http","status","tool_error","outcome","rid","retryable")}))
            if not response["retryable"]:
                break
        text = tools.plain_text(response["body"])
        outcome, route = "page","web_fetch"
        if not text:
            self.count("fetch_exhausted")
            outcome,text,route = self._fallback(url)
        if not text:
            self.count("failures")
        self.count("open_"+outcome)
        meta = dict(outcome=outcome,cache=False,attempts=attempts,doc=digest(url),route=route,
                    retried_expired=previous)
        # Freeze a permanent negative result for this run. A transient outage may recover.
        expires = time.time()+120 if response["retryable"] and outcome not in ("page","search_page") else 0
        self._write(record,dict(text=text,meta=meta,expires=expires))
        return text, meta

    def _read(self,url):
        # All GPU workers share the cache. Collapse concurrent misses for the same URL.
        with (self._locks/digest(url)[:3]).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return self._get(url)

    def open_logged(self,ids,words):
        ids = [canonical(x) for x in ids]
        unique = list(dict.fromkeys(ids))
        with ThreadPoolExecutor(self.workers) as pool:
            found = dict(zip(unique,pool.map(self._read,unique)))
        out,seen = [],set()
        for url in ids:
            text, event = found[url]
            event = dict(event,merged=url in seen)
            if url in seen:
                event["attempts"] = []
                self.count("merged_open")
            out.append((" ".join(text.split()[:words]) if text else None,event))
            seen.add(url)
        return out

    def open(self,ids,words):
        return [p for p,_ in self.open_logged(ids,words)]
