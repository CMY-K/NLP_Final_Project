"""Minimal DeepSeek API runner: threads, resume-from-cache, retries, budget + peak guards.

The API key is read from the DEEPSEEK_API_KEY environment variable and is never
written to disk.
"""
import datetime as dt
import glob
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from textutil import parse_json

API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"  # alias; resolved version is logged via system_fingerprint
# USD per 1M tokens at peak; off-peak is 50% (api-docs.deepseek.com/quick_start/pricing, checked 2026-12-11)
PRICE = {"hit": 0.006, "miss": 0.30, "out": 1.20}
CNY_PER_USD = 7.3
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "raw")


def is_peak(t: dt.datetime) -> bool:
    """Peak: 01:00-04:00 and 06:00-10:00 UTC, Monday-Friday."""
    if t.weekday() >= 5:
        return False
    h = t.hour + t.minute / 60
    return (1 <= h < 4) or (6 <= h < 10)


def cost_usd(usage: dict, t: dt.datetime) -> float:
    hit = usage.get("prompt_cache_hit_tokens", 0) or 0
    miss = usage.get("prompt_cache_miss_tokens", (usage.get("prompt_tokens", 0) or 0) - hit) or 0
    out = usage.get("completion_tokens", 0) or 0
    f = 1.0 if is_peak(t) else 0.5
    return f * (hit * PRICE["hit"] + miss * PRICE["miss"] + out * PRICE["out"]) / 1e6


def load_outputs(path):
    res = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:  # partial line while another process is writing
                        continue
                    res[r["id"]] = r
    return res


def total_spent_usd():
    s = 0.0
    for p in glob.glob(os.path.join(RAW_DIR, "*.jsonl")):
        for r in load_outputs(p).values():
            s += r.get("cost_usd", 0.0) or 0.0
    return s


class Runner:
    def __init__(self, stage, budget_usd, workers=32, allow_peak=False, timeout=600):
        self.key = os.environ.get("DEEPSEEK_API_KEY")
        if not self.key:
            raise SystemExit("Set DEEPSEEK_API_KEY in the environment.")
        os.makedirs(RAW_DIR, exist_ok=True)
        self.path = os.path.join(RAW_DIR, f"{stage}.jsonl")
        self.done = load_outputs(self.path)
        self.spent = total_spent_usd()
        self.budget = budget_usd
        self.workers = workers
        self.allow_peak = allow_peak
        self.timeout = timeout
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.session = requests.Session()

    def _body(self, spec):
        b = {"model": MODEL, "messages": spec["messages"], "max_tokens": spec.get("max_tokens", 4000),
             "reasoning_effort": spec.get("effort", "low")}
        if spec.get("json_mode"):
            b["response_format"] = {"type": "json_object"}
        if spec.get("temperature") is not None:
            b["temperature"] = spec["temperature"]
        return b

    def _call(self, spec):
        body = self._body(spec)
        delay = 2.0
        last_err = None
        wasted = 0.0  # cost of discarded invalid-JSON attempts, added to the final record
        for attempt in range(1, 8):
            if self.stop.is_set():
                return None
            now = dt.datetime.now(dt.timezone.utc)
            if is_peak(now) and not self.allow_peak:
                self.stop.set()
                print(f"[guard] peak hours started at {now:%H:%M} UTC; stopping (resume later).", flush=True)
                return None
            t0 = time.time()
            try:
                r = self.session.post(API_URL, json=body, timeout=self.timeout,
                                      headers={"Authorization": f"Bearer {self.key}"})
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}"
                    raise RuntimeError(last_err)
                if r.status_code != 200:
                    return {"id": spec["id"], "error": f"HTTP {r.status_code}: {r.text[:300]}"}
                j = r.json()
            except Exception as e:  # network error / retryable status
                last_err = str(e)[:200]
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
                continue
            ch = j["choices"][0]
            msg = ch.get("message", {})
            content = msg.get("content")
            usage = j.get("usage", {})
            c = cost_usd(usage, now)
            rec = {"id": spec["id"], "content": content, "reasoning_content": msg.get("reasoning_content"),
                   "finish_reason": ch.get("finish_reason"), "usage": usage, "cost_usd": c + wasted,
                   "peak": is_peak(now), "model": j.get("model"), "fingerprint": j.get("system_fingerprint"),
                   "created": j.get("created"), "latency_s": round(time.time() - t0, 2), "attempts": attempt}
            # JSON mode can return blank/invalid content; retry those (their cost is still counted)
            if spec.get("json_mode") and parse_json(content) is None and attempt < 4:
                wasted += c
                last_err = "invalid json"
                continue
            return rec
        return {"id": spec["id"], "error": f"failed after retries: {last_err}", "cost_usd": wasted}

    def run(self, specs, limit=None):
        todo = [s for s in specs if s["id"] not in self.done or "error" in self.done[s["id"]]]
        if limit:
            todo = todo[:limit]
        print(f"[run] {len(todo)} to do ({len(specs) - len(todo)} cached); spent so far "
              f"${self.spent:.3f} (~¥{self.spent * CNY_PER_USD:.1f}); budget ${self.budget:.2f}", flush=True)
        if not todo:
            return
        n_ok = n_err = 0
        t_start = time.time()
        with open(self.path, "a", encoding="utf-8") as f, ThreadPoolExecutor(self.workers) as ex:
            futs = {}
            it = iter(todo)

            def submit_next():
                if self.stop.is_set():
                    return False
                with self.lock:
                    if self.spent >= self.budget:
                        if not self.stop.is_set():
                            print(f"[guard] budget reached (${self.spent:.3f}); stopping.", flush=True)
                        self.stop.set()
                        return False
                try:
                    s = next(it)
                except StopIteration:
                    return False
                futs[ex.submit(self._call, s)] = s
                return True

            for _ in range(self.workers * 2):
                if not submit_next():
                    break
            while futs:
                done_one = next(as_completed(list(futs)))
                futs.pop(done_one)
                rec = done_one.result()
                if rec is not None:
                    with self.lock:
                        self.spent += rec.get("cost_usd", 0.0) or 0.0
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                    if "error" in rec:
                        n_err += 1
                    else:
                        n_ok += 1
                    if (n_ok + n_err) % 100 == 0:
                        el = time.time() - t_start
                        print(f"[run] {n_ok + n_err}/{len(todo)} done ({n_err} errors), {el / 60:.1f} min, "
                              f"spent ${self.spent:.3f} (~¥{self.spent * CNY_PER_USD:.1f})", flush=True)
                submit_next()
        print(f"[run] finished: {n_ok} ok, {n_err} errors; total spent ${self.spent:.3f} "
              f"(~¥{self.spent * CNY_PER_USD:.1f})", flush=True)
