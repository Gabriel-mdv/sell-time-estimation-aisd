# Latency benchmark: docker_local

- Endpoint: `http://127.0.0.1:7860`
- Measured: 2026-11-29T16:27:12+00:00 from the benchmark client
- Requests per endpoint: 100 sequential (after 1 warm-up), plus 100 at concurrency 5
- Hosting plan: Local Docker (Python 3.12-slim)
- Hosting cost: $0.00/month
- First request (includes any wake-up): 102 ms; server start-up 0.07 s; model loaded from `artifact`

| Endpoint | n | errors | p50 ms | p95 ms | p99 ms | max ms | server p50 ms | req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GET /api/health | 100 | 0 | 6.9 | 30.9 | 32.0 | 32.1 | 1.29 | 69.4 |
| GET /api/meta | 100 | 0 | 11.2 | 30.5 | 32.0 | 32.5 | 3.34 | 67.9 |
| GET /api/history | 100 | 0 | 13.1 | 32.3 | 36.1 | 38.2 | 5.91 | 62.9 |
| POST /api/advice | 100 | 0 | 20.3 | 42.9 | 43.8 | 48.4 | 12.66 | 40.3 |
| POST /api/advice (concurrency 5) | 100 | 0 | 128.3 | 184.5 | 217.2 | 220.2 | 99.53 | 38.7 |

Schema checks: negative_quantity_rejected_422 = PASS, unknown_field_rejected_422 = PASS, unknown_market_404 = PASS
