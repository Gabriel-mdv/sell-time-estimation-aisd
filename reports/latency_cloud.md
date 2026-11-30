# Latency benchmark: cloud

- Endpoint: `https://multicrop-advisor-api.onrender.com`
- Measured: 2026-11-30T10:10:55+00:00 from the benchmark client
- Requests per endpoint: 30 sequential (after 1 warm-up), plus 30 at concurrency 5
- Hosting plan: Render free (0.1 CPU, 512 MB) + keep-alive
- Hosting cost: $0.00/month
- First request (includes any wake-up): 778 ms; server start-up 0.39 s; model loaded from `artifact`

| Endpoint | n | errors | p50 ms | p95 ms | p99 ms | max ms | server p50 ms | req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GET /api/health | 30 | 0 | 599.1 | 849.0 | 999.2 | 1010.2 | 1.04 | 1.6 |
| GET /api/meta | 30 | 0 | 606.8 | 755.1 | 912.3 | 963.4 | 2.33 | 1.6 |
| GET /api/history | 30 | 0 | 609.4 | 886.1 | 1009.4 | 1013.3 | 4.45 | 1.5 |
| POST /api/advice | 30 | 0 | 602.7 | 806.8 | 818.2 | 820.9 | 9.47 | 1.6 |
| POST /api/advice (concurrency 5) | 30 | 0 | 595.4 | 1213.3 | 1322.2 | 1366.6 | 9.97 | 6.3 |

Schema checks: negative_quantity_rejected_422 = PASS, unknown_field_rejected_422 = PASS, unknown_market_404 = PASS
