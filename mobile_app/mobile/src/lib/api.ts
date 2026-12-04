// Typed client for the FastAPI backend in mobile_app/backend.

export type Market = {
  id: string;
  location: string;
  region: string;
  latest_price: number;
  latest_date: string;
  observations: number;
};

/** One reference picture in the crop-condition picker (servers before API 1.7 send none). */
export type ConditionStage = { key: string; label: string; hint: string; multiplier: number };

export type Crop = {
  name: string;
  markets: Market[];
  default_daily_loss_rate: number;
  default_daily_cost_per_kg: number;
  condition_stages?: ConditionStage[];
};

export type LossFactor = { factor: 'condition' | 'temperature' | 'humidity'; value: string; multiplier: number };

export type Meta = {
  data_through: string;
  crops: Crop[];
  horizons: number[];
  selected_model: string;
  baseline_model?: string;
  learned_model: string;
  source: string;
};

export type PricePoint = { date: string; price: number };

export type Option = {
  horizon: number;
  label: string;
  forecast_price: number;
  forecast_low?: number;
  forecast_high?: number;
  interval_level?: number;
  selected_forecast?: number;
  forecast_source?: 'model' | 'farmer';
  baseline_forecast?: number;
  learned_forecast?: number;
  net_per_kg: number;
  total_rwf: number;
  gain_vs_now_rwf: number;
  breakeven_price?: number;
  chance_wait_pays_pct?: number;
  history_cases?: number;
};

export type Advice = {
  crop: string;
  market_id: string;
  location: string;
  region: string;
  quantity_kg: number;
  price_today: number;
  price_source: 'entered' | 'latest_observed';
  observed_price: number;
  observed_date: string;
  observation_age_days: number;
  data_through: string;
  recommendation: 'SELL_NOW' | 'WAIT';
  best_horizon: number;
  headline: string;
  reason: string;
  options: Option[];
  assumptions: {
    daily_loss_rate: number;
    daily_cost_per_kg: number;
    base_daily_loss_rate?: number;
    loss_rate_source?: 'entered' | 'default';
    loss_rate_factors?: LossFactor[];
  };
  model_used: string;
  warnings?: { code: string; message: string }[];
  expected_price_used?: boolean;
};

export type AdviceRequest = {
  crop: string;
  market_id: string;
  quantity_kg: number;
  price_today?: number;
  daily_loss_rate?: number;
  daily_cost_per_kg?: number;
  model: 'selected' | 'baseline' | 'learned';
  ripeness?: string;
  storage_temp_c?: number;
  storage_humidity_pct?: number;
  expected_price?: number;
  expected_in_days?: number;
};

// Free hosting tiers sleep when idle; the first request can take ~1 minute.
const TIMEOUT_MS = 90_000;

async function request<T>(base: string, path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(`${base.replace(/\/+$/, '')}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const body = await res.json();
        if (typeof body.detail === 'string') detail = body.detail;
      } catch {}
      throw new Error(detail);
    }
    return (await res.json()) as T;
  } catch (e) {
    if (e instanceof Error && e.name === 'AbortError') {
      throw new Error('The server took too long to answer. Check the server address in Settings and try again.');
    }
    if (e instanceof TypeError) {
      throw new Error(`Cannot reach the server at ${base}. Check your connection or the address in Settings.`);
    }
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  meta: (base: string) => request<Meta>(base, '/api/meta'),
  history: (base: string, crop: string, marketId: string, days = 90) =>
    request<{ points: PricePoint[] }>(
      base,
      `/api/history?crop=${encodeURIComponent(crop)}&market_id=${encodeURIComponent(marketId)}&days=${days}`,
    ),
  advice: (base: string, body: AdviceRequest) =>
    request<Advice>(base, '/api/advice', { method: 'POST', body: JSON.stringify(body) }),
};
