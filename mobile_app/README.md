# Sell-Timing Advisor: mobile app

A mobile app for the Multi-Crop Sell-Timing Advisor. A farmer picks a crop and a market, enters the quantity (and, optionally, the price offered today). The app then answers **"sell now or wait 1–3 days?"** with:

- a recommendation and the total RWF for each option, after storage loss and cost;
- the **break-even price** each wait option must reach, and how often prices actually rose that much in the past;
- a 90-day price chart with the forecasts and a calibrated 80 % range.

```
┌──────────────────────┐   HTTPS/JSON   ┌───────────────────────────────┐
│ Expo / React Native  │ ─────────────▶ │ FastAPI backend               │
│ Android · iOS · Web  │                │ reuses src/transformers.py and│
│ mobile_app/mobile    │ ◀───────────── │ src/modeling.py + data/raw    │
└──────────────────────┘                └───────────────────────────────┘
```

The backend rebuilds the dataset with the same leakage-safe Phase 2 code. Every forecast comes from the **Phase 3 selected model**: HistGB with absolute loss, predicting the change from today's price, on the 8 features kept by the Phase 3d shortcut screen and the Phase 3e availability audit. The persistence benchmark ("the price stays the same") can be chosen in Settings for comparison (`model="baseline"` in the API; each option also returns `baseline_forecast`). The range around each forecast is a split-conformal 80 % prediction interval per crop and horizon, calibrated on the selected model's out-of-sample errors and widened right after a reported price move (Phase 3b and 3c notebooks). Calibrated on the validation period, it contained the real price in about 80 % of test cases after a move and 90 % otherwise; the API recalibrates it on all post-training data at each build and reports the evidence in `/api/health`. Each advice response also carries a `warnings` list (no price entered, stale price, price far from the last report, price outside history, thin market history, recent move, volatile market), with thresholds measured in the Phase 3c and 3e notebooks. Accuracy figures assume the farmer enters today's price: reports reach the feed 1-3 days late, and forecasts from the newest published report were about 78 RWF/kg off on test instead of 42. An entered price is turned into features with the same code as training (`asof_feature_row`). Storage assumptions match the notebook (tomato 2 %/day and 3 RWF/kg/day; carrot 0.5 %/day and 1 RWF/kg/day), and users can override them.

**Crop condition (optional, API 1.7):** the farmer can pick the drawn picture that looks most like the crop (five stages per crop: tomatoes from green to very ripe, carrots from crisp to soft spots) and enter the storage temperature and humidity if known. Each scales the daily loss rate: stage x0.5 to x2.5 for tomatoes and x0.6 to x4 for carrots; decay doubling per 10 °C above 20 °C (no credit below 10 °C for tomatoes, which also triggers a `CHILLING_RISK` warning); drier air than 70 % raising losses, twice as strongly for carrots. A farmer-entered loss rate already reflects their storage, so then only the picture stage applies. **These multipliers are post-harvest rules of thumb, not measurements from this project's data** (`backend/condition.py`); with nothing entered the advice is unchanged. The response lists each factor in `assumptions.loss_rate_factors`.

## Run it locally

**1. Backend** (from the repository root, using the project virtual environment):

```bash
pip install -r mobile_app/backend/requirements.txt
python -m uvicorn mobile_app.backend.main:app --host 0.0.0.0 --port 8000
```

Without a saved model, start-up takes about 20 s while the model is fitted. To start in seconds, run `python -m mobile_app.backend.build_artifact` once first; the server reuses the artifact as long as the raw data and scikit-learn version are unchanged. The Docker image does this automatically. Interactive API docs are at http://localhost:8000/docs. To run the tests, use `pip install -r mobile_app/backend/requirements-dev.txt`, then `python -m pytest mobile_app/backend -q`.

**2. App**:

```bash
cd mobile_app/mobile
npm install
cp .env.example .env      # set EXPO_PUBLIC_API_URL
npx expo start            # then press w (web), a (Android emulator), or scan the QR code with Expo Go
```

On a physical phone, `localhost` refers to the phone itself. Set `EXPO_PUBLIC_API_URL` (or the address on the app's Settings screen) to your laptop's LAN IP, for example `http://192.168.1.20:8000`, with both devices on the same Wi-Fi.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness check and the date of the newest data |
| GET | `/api/meta` | Crops, markets, latest prices, default storage assumptions and crop-condition stages |
| GET | `/api/history?crop=&market_id=&days=` | Observed prices for one market |
| POST | `/api/advice` | `{crop, market_id, quantity_kg, price_today?, daily_loss_rate?, daily_cost_per_kg?, model, ripeness?, storage_temp_c?, storage_humidity_pct?}` returns the recommendation and options |

## Deploy

### Step 1: Backend on Render (free tier plus keep-alive)

1. Sign in at render.com with GitHub, then choose **New → Blueprint** and select `Gabriel-mdv/sell-time-estimation-aisd`. Render reads `render.yaml` at the repository root and builds `mobile_app/backend/Dockerfile`. The model is fitted during the build, which takes about 5 minutes the first time.
2. Check `https://multicrop-advisor-api.onrender.com/api/health`. If Render gave the service a different URL, set it as the repository variable `API_URL` (GitHub → Settings → Secrets and variables → Actions → Variables).
3. `.github/workflows/keepalive.yml` pings `/api/health` every 5 minutes, so the free instance never reaches Render's 15-minute idle sleep. For guaranteed uptime during grading, switch the service to **Starter** ($7/month) in Render's dashboard.
4. Record latency and cost for the audit:
   ```bash
   python scripts/benchmark_endpoint.py https://multicrop-advisor-api.onrender.com --label cloud --plan "Render free (0.1 CPU, 512 MB) + keep-alive" --monthly-cost 0
   ```

The container uses about 145 MB of RAM under load, so it fits within the free tier's 512 MB.

Alternatives that use the same Dockerfile: **Hugging Face Spaces** (`python scripts/build_hf_space.py` builds the bundle; Docker Spaces now require HF PRO at $9/month), **Railway**, **Google Cloud Run** and **Fly.io**.

### Step 2: Point the app at the backend

Put the backend URL in `mobile_app/mobile/eas.json` (`EXPO_PUBLIC_API_URL` in the `preview` and `production` profiles) and in `.env` for web builds.

### Step 3: Ship the app

| Target | How | Cost |
| --- | --- | --- |
| **Android APK** (best for demos and testers) | `npx eas-cli@latest login`, then `npx eas-cli@latest build -p android --profile preview`. Share the download link or QR code; testers install the APK directly. | Free (Expo account) |
| **Google Play Store** | `npx eas-cli@latest build -p android --profile production` (AAB), then `npx eas-cli@latest submit -p android` | $25 one-time developer fee |
| **Apple App Store / TestFlight** | `npx eas-cli@latest build -p ios --profile production`, then `npx eas-cli@latest submit -p ios` | $99/year Apple Developer Program |
| **Web app** (works in any phone browser) | `npm run build:web`, then deploy the `dist/` folder to Netlify, Vercel, Cloudflare Pages or a Render Static Site | Free |
| **Quick look** | `npx expo start` and scan the QR code with **Expo Go** | Free |

## Project layout

```
mobile_app/
  backend/      FastAPI app (main.py), advisor service (advisor.py), tests, Dockerfile
  mobile/       Expo app: src/app (screens), src/components, src/lib (API client, settings)
render.yaml     Render deployment blueprint (repository root)
```
