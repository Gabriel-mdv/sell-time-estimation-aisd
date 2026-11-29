# Sell-Timing Advisor: mobile app

A mobile app for the Multi-Crop Sell-Timing Advisor. A farmer picks a crop and a market, enters the quantity (and, optionally, the price offered today). The app then answers **"sell now or wait 1–3 days?"** with:

- a recommendation and the total RWF for each option, after storage loss and cost;
- the **break-even price** each wait option must reach, and how often prices actually rose that much in the past;
- a 90-day price chart with the forecasts and their typical-error band.

```
┌──────────────────────┐   HTTPS/JSON   ┌───────────────────────────────┐
│ Expo / React Native  │ ─────────────▶ │ FastAPI backend               │
│ Android · iOS · Web  │                │ reuses src/transformers.py and│
│ mobile_app/mobile    │ ◀───────────── │ src/modeling.py + data/raw    │
└──────────────────────┘                └───────────────────────────────┘
```

The backend rebuilds the dataset with the same leakage-safe Phase 2 code. It uses the **Phase 3 selected model (persistence)** by default; the best learned model (HistGB, absolute loss, predicting the change) is available as a second opinion in Settings. The uncertainty band is the persistence MAE on the untouched Phase 3 test period for each crop and horizon. Storage assumptions match the notebook (tomato 2 %/day and 3 RWF/kg/day; carrot 0.5 %/day and 1 RWF/kg/day), and users can override them.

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
| GET | `/api/meta` | Crops, markets, latest prices and default storage assumptions |
| GET | `/api/history?crop=&market_id=&days=` | Observed prices for one market |
| POST | `/api/advice` | `{crop, market_id, quantity_kg, price_today?, daily_loss_rate?, daily_cost_per_kg?, model}` returns the recommendation and options |

## Deploy

### Step 1: Backend on Hugging Face Spaces (free, recommended)

Free CPU Spaces (2 vCPU, 16 GB RAM) sleep only after about 48 hours without traffic, so a demo does not hit cold-start timeouts.

1. Create a free account at huggingface.co, then go to **New Space**: name it `multicrop-advisor-api`, choose the **Docker** SDK and the **Blank** template, with **CPU basic** hardware.
2. Build the Space bundle (Dockerfile and Space config at its root, plus only the files the API needs):
   ```bash
   python scripts/build_hf_space.py
   ```
3. Push the bundle to the Space. Use an HF access token with *write* scope as the password when git asks:
   ```bash
   git clone https://huggingface.co/spaces/<HF_USERNAME>/multicrop-advisor-api hf-space
   cp -r build/hf_space/. hf-space/
   cd hf-space && git add -A && git commit -m "Deploy advisor API" && git push
   ```
4. The Space builds the image (about 3 minutes; the model is fitted during the build). Then check `https://<HF_USERNAME>-multicrop-advisor-api.hf.space/api/health`.
5. Record latency and cost for the audit:
   ```bash
   python scripts/benchmark_endpoint.py https://<HF_USERNAME>-multicrop-advisor-api.hf.space --label cloud --plan "HF Spaces CPU basic (free)" --monthly-cost 0
   ```

Alternatives that use the same Dockerfile: **Render** (`render.yaml` is included; the free tier sleeps after 15 minutes idle, Starter costs $7/month), **Railway**, **Google Cloud Run** and **Fly.io**.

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
