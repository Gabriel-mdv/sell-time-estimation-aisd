"""Latency benchmark for the advisor API (standard library only).

Measures client-side round-trip latency (what a phone experiences: network + server)
and the server-side processing time reported in the X-Process-Time-Ms header.

Examples:
    python scripts/benchmark_endpoint.py http://127.0.0.1:8000 --label local
    python scripts/benchmark_endpoint.py https://<your-endpoint> --label cloud --monthly-cost 0 --plan "HF Spaces CPU basic"

Writes reports/latency_<label>.json and reports/latency_<label>.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def call(base: str, method: str, path: str, body: dict | None = None, timeout: float = 120) -> tuple[float, int, float | None, dict | None]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method,
                                 headers={"Content-Type": "application/json", "User-Agent": "latency-benchmark/1.0"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read() or b"null")
            ms = (time.perf_counter() - t0) * 1000
            server = r.headers.get("X-Process-Time-Ms")
            return ms, r.status, float(server) if server else None, payload
    except urllib.error.HTTPError as e:
        return (time.perf_counter() - t0) * 1000, e.code, None, None
    except Exception:
        return (time.perf_counter() - t0) * 1000, 0, None, None


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarise(name: str, results: list[tuple[float, int, float | None, dict | None]], wall_s: float) -> dict:
    ok = [r for r in results if 200 <= r[1] < 300]
    lat = [r[0] for r in ok]
    server = [r[2] for r in ok if r[2] is not None]
    return {
        "endpoint": name, "requests": len(results), "errors": len(results) - len(ok),
        "error_rate_pct": round(100 * (len(results) - len(ok)) / max(len(results), 1), 2),
        "p50_ms": round(pct(lat, .50), 1), "p95_ms": round(pct(lat, .95), 1), "p99_ms": round(pct(lat, .99), 1),
        "max_ms": round(max(lat), 1) if lat else None, "mean_ms": round(statistics.mean(lat), 1) if lat else None,
        "server_p50_ms": round(pct(server, .50), 2) if server else None,
        "throughput_rps": round(len(results) / wall_s, 1) if wall_s else None,
    }


def run(base: str, n: int, concurrency: int) -> dict:
    t0 = time.perf_counter()
    first = call(base, "GET", "/api/health", timeout=180)  # includes any cold start / wake-up
    cold = {"first_request_ms": round(first[0], 1), "status": first[1],
            "server_startup_seconds": (first[3] or {}).get("startup_seconds"),
            "model_source": (first[3] or {}).get("model_source")}

    meta = call(base, "GET", "/api/meta")[3]
    if not meta:
        raise SystemExit(f"Cannot read /api/meta from {base}")
    crop = meta["crops"][0]
    market = crop["markets"][0]["id"]
    advice_body = {"crop": crop["name"], "market_id": market, "quantity_kg": 100}
    hist_path = f"/api/history?crop={urllib.parse.quote(crop['name'])}&market_id={urllib.parse.quote(market)}"

    targets = {
        "GET /api/health": lambda: call(base, "GET", "/api/health"),
        "GET /api/meta": lambda: call(base, "GET", "/api/meta"),
        "GET /api/history": lambda: call(base, "GET", hist_path),
        "POST /api/advice": lambda: call(base, "POST", "/api/advice", advice_body),
    }
    rows = []
    for name, fn in targets.items():
        fn()  # warm-up
        s = time.perf_counter()
        res = [fn() for _ in range(n)]
        rows.append(summarise(name, res, time.perf_counter() - s))

    s = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        res = list(pool.map(lambda _: targets["POST /api/advice"](), range(n)))
    rows.append(summarise(f"POST /api/advice (concurrency {concurrency})", res, time.perf_counter() - s))

    # Schema checks: invalid input must be rejected, unknown market must 404.
    checks = {
        "negative_quantity_rejected_422": call(base, "POST", "/api/advice", {**advice_body, "quantity_kg": -1})[1] == 422,
        "unknown_field_rejected_422": call(base, "POST", "/api/advice", {**advice_body, "qty": 5})[1] == 422,
        "unknown_market_404": call(base, "POST", "/api/advice", {**advice_body, "market_id": "Nowhere"})[1] == 404,
    }
    return {"cold_start": cold, "endpoints": rows, "schema_checks": checks,
            "total_seconds": round(time.perf_counter() - t0, 1)}


def to_markdown(r: dict) -> str:
    lines = [f"# Latency benchmark: {r['label']}", "",
             f"- Endpoint: `{r['base_url']}`", f"- Measured: {r['measured_at']} from the benchmark client",
             f"- Requests per endpoint: {r['n']} sequential (after 1 warm-up), plus {r['n']} at concurrency {r['concurrency']}"]
    if r.get("plan"):
        lines.append(f"- Hosting plan: {r['plan']}")
    if r.get("monthly_cost_usd") is not None:
        lines.append(f"- Hosting cost: ${r['monthly_cost_usd']:.2f}/month")
    c = r["cold_start"]
    lines += [f"- First request (includes any wake-up): {c['first_request_ms']:.0f} ms; server start-up "
              f"{c['server_startup_seconds']} s; model loaded from `{c['model_source']}`", "",
              "| Endpoint | n | errors | p50 ms | p95 ms | p99 ms | max ms | server p50 ms | req/s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in r["endpoints"]:
        lines.append(f"| {e['endpoint']} | {e['requests']} | {e['errors']} | {e['p50_ms']} | {e['p95_ms']} | {e['p99_ms']} | "
                     f"{e['max_ms']} | {e['server_p50_ms']} | {e['throughput_rps']} |")
    lines += ["", "Schema checks: " + ", ".join(f"{k} = {'PASS' if v else 'FAIL'}" for k, v in r["schema_checks"].items()), ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base_url")
    p.add_argument("--label", default="local")
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--monthly-cost", type=float, default=None, help="Hosting cost in USD/month, recorded in the report")
    p.add_argument("--plan", default=None, help="Hosting plan description, recorded in the report")
    a = p.parse_args()

    result = {"label": a.label, "base_url": a.base_url, "n": a.n, "concurrency": a.concurrency, "plan": a.plan,
              "monthly_cost_usd": a.monthly_cost,
              "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **run(a.base_url, a.n, a.concurrency)}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / f"latency_{a.label}.json").write_text(json.dumps(result, indent=2))
    md = to_markdown(result)
    (out / f"latency_{a.label}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
