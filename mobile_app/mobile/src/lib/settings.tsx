import AsyncStorage from '@react-native-async-storage/async-storage';
import { createContext, ReactNode, useContext, useEffect, useMemo, useState } from 'react';

export const DEFAULT_API_URL = process.env.EXPO_PUBLIC_API_URL ?? 'http://localhost:8000';

/** Per-crop storage overrides; undefined means "use the server's default assumption". */
export type StorageOverride = { lossPct?: number; costPerKg?: number };

export type Settings = {
  apiUrl: string;
  model: 'selected' | 'baseline' | 'learned'; // 'learned' = older name for 'selected'
  storage: Record<string, StorageOverride>;
  lastCrop?: string;
  lastMarket?: string;
  lastQuantity?: string;
};

const DEFAULTS: Settings = { apiUrl: DEFAULT_API_URL, model: 'selected', storage: {} };
const KEY = 'sell-advisor-settings-v1';

type Ctx = { settings: Settings; ready: boolean; update: (patch: Partial<Settings>) => void; reset: () => void };
const SettingsContext = createContext<Ctx | null>(null);

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    AsyncStorage.getItem(KEY)
      .then((raw) => raw && setSettings({ ...DEFAULTS, ...JSON.parse(raw) }))
      .catch(() => {})
      .finally(() => setReady(true));
  }, []);

  const value = useMemo<Ctx>(
    () => ({
      settings,
      ready,
      update: (patch) =>
        setSettings((prev) => {
          const next = { ...prev, ...patch };
          AsyncStorage.setItem(KEY, JSON.stringify(next)).catch(() => {});
          return next;
        }),
      reset: () => {
        setSettings(DEFAULTS);
        AsyncStorage.removeItem(KEY).catch(() => {});
      },
    }),
    [settings, ready],
  );
  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings() {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error('useSettings must be used inside SettingsProvider');
  return ctx;
}
