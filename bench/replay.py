#!/usr/bin/env python3
"""Replay captured chat-completion requests against the VLM server at a fixed concurrency.

Usage: python replay.py <capture.jsonl> <pages_in_capture> [--concurrency N] [--url URL]
                        [--max-pixels N]   (optional: downscale images before sending)
Prints requests/s, prompt and completion tokens/s, and equivalent pages/s.
"""
import argparse
import asyncio
import base64
import io
import json
import time

import aiohttp


def maybe_downscale(body, max_pixels):
    if not max_pixels:
        return body
    from PIL import Image
    for m in body.get("messages", []):
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image_url":
                continue
            url = part["image_url"]["url"]
            head, b64 = url.split(",", 1)
            img = Image.open(io.BytesIO(base64.b64decode(b64)))
            w, h = img.size
            if w * h > max_pixels:
                s = (max_pixels / (w * h)) ** 0.5
                img = img.resize((max(28, int(w * s)), max(28, int(h * s))))
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                part["image_url"]["url"] = head + "," + base64.b64encode(buf.getvalue()).decode()
    return body


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("pages", type=int)
    ap.add_argument("--concurrency", type=int, default=1024)
    ap.add_argument("--url", default="http://127.0.0.1:8118/v1/chat/completions",
                    help="comma-separated list; requests are spread round-robin")
    ap.add_argument("--max-pixels", type=int, default=0)
    a = ap.parse_args()
    bodies = [maybe_downscale(json.loads(l), a.max_pixels) for l in open(a.capture)]
    sem = asyncio.Semaphore(a.concurrency)
    stats = {"ok": 0, "err": 0, "prompt": 0, "completion": 0}
    urls = a.url.split(",")
    errs = []

    async def one(sess, i, body):
        async with sem:
            try:
                async with sess.post(urls[i % len(urls)], json=body) as r:
                    j = await r.json()
                    if r.status == 200:
                        stats["ok"] += 1
                        u = j.get("usage", {})
                        stats["prompt"] += u.get("prompt_tokens", 0)
                        stats["completion"] += u.get("completion_tokens", 0)
                    else:
                        stats["err"] += 1
                        errs.append(f"HTTP {r.status}: {str(j)[:200]}")
            except Exception as e:
                stats["err"] += 1
                errs.append(f"{e.__class__.__name__}: {str(e)[:200]}")

    conn = aiohttp.TCPConnector(limit=a.concurrency)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=1800)) as sess:
        t0 = time.time()
        await asyncio.gather(*(one(sess, i, b) for i, b in enumerate(bodies)))
        dt = time.time() - t0
    n = len(bodies)
    print(json.dumps({
        "requests": n, "ok": stats["ok"], "errors": stats["err"], "seconds": round(dt, 1),
        "requests_per_s": round(n / dt, 1),
        "prompt_tok_per_s": round(stats["prompt"] / dt), "completion_tok_per_s": round(stats["completion"] / dt),
        "prompt_tok_per_req": round(stats["prompt"] / max(stats["ok"], 1)),
        "completion_tok_per_req": round(stats["completion"] / max(stats["ok"], 1)),
        "pages_per_s": round(a.pages / dt, 2), "concurrency": a.concurrency, "max_pixels": a.max_pixels,
        "servers": len(urls), "first_errors": sorted(set(errs))[:3],
    }))


if __name__ == "__main__":
    asyncio.run(main())
