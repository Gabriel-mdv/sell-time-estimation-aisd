# Latency benchmark: cloud

- Endpoint: `https://multicrop-advisor-api.onrender.com`
- Measured: 2026-12-04T02:04:48+00:00 from the benchmark client
- Requests per endpoint: 50 sequential (after 1 warm-up), plus 50 at concurrency 5
- Hosting plan: Render free (0.1 CPU, 512 MB) + keep-alive
- Hosting cost: $0.00/month
- First request (includes any wake-up): 831 ms; server start-up 0.3 s; model loaded from `artifact`

| Endpoint | n | errors | p50 ms | p95 ms | p99 ms | max ms | server p50 ms | req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GET /api/health | 50 | 0 | 714.7 | 823.5 | 848.6 | 852.9 | 0.97 | 1.4 |
| GET /api/meta | 50 | 0 | 715.0 | 785.0 | 835.5 | 851.3 | 2.2 | 1.4 |
| GET /api/history | 50 | 0 | 727.7 | 843.7 | 906.6 | 920.4 | 3.52 | 1.4 |
| POST /api/advice | 50 | 0 | 718.5 | 840.7 | 1093.3 | 1257.8 | 8.79 | 1.3 |
| POST /api/advice (concurrency 5) | 50 | 0 | 693.4 | 944.6 | 11629.5 | 21809.1 | 12.75 | 2.1 |

Schema checks: negative_quantity_rejected_422 = PASS, unknown_field_rejected_422 = PASS, unknown_market_404 = PASS
