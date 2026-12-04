import { useEffect, useState } from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';

import { Button, Card, Chip, Field, Notice, SectionTitle } from '@/components/ui';
import { api, Crop } from '@/lib/api';
import { DEFAULT_API_URL, useSettings } from '@/lib/settings';
import { colors } from '@/lib/theme';

const toNum = (s: string) => (s.trim() === '' || !Number.isFinite(Number(s)) ? undefined : Number(s));

export default function SettingsScreen() {
  const { settings, update, reset } = useSettings();
  const [url, setUrl] = useState(settings.apiUrl);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);
  const [testing, setTesting] = useState(false);
  const [crops, setCrops] = useState<Crop[]>([]);

  useEffect(() => {
    api.meta(settings.apiUrl).then((m) => setCrops(m.crops)).catch(() => setCrops([]));
  }, [settings.apiUrl]);

  async function saveUrl() {
    const clean = url.trim().replace(/\/+$/, '');
    setTesting(true);
    setStatus(null);
    try {
      const m = await api.meta(clean);
      update({ apiUrl: clean });
      setStatus({ ok: true, text: `Connected. ${m.crops.length} crops, data through ${m.data_through}.` });
    } catch (e) {
      setStatus({ ok: false, text: (e as Error).message });
    } finally {
      setTesting(false);
    }
  }

  function setStorage(crop: string, key: 'lossPct' | 'costPerKg', value: string) {
    const current = settings.storage[crop] ?? {};
    update({ storage: { ...settings.storage, [crop]: { ...current, [key]: toNum(value) } } });
  }

  return (
    <ScrollView contentContainerStyle={styles.page} keyboardShouldPersistTaps="handled" contentInsetAdjustmentBehavior="automatic">
      <Card>
        <SectionTitle hint="Address of the advisor API (the FastAPI backend)">Server</SectionTitle>
        <Field label="Server address" value={url} onChangeText={setUrl} autoCapitalize="none" autoCorrect={false} keyboardType="url" />
        <View style={{ height: 10 }} />
        <Button title="Test & save" onPress={saveUrl} loading={testing} />
        {status && (
          <View style={{ marginTop: 12 }}>
            <Notice tone={status.ok ? 'info' : 'error'}>{status.text}</Notice>
          </View>
        )}
        <Text style={styles.muted}>Built-in default: {DEFAULT_API_URL}</Text>
      </Card>

      <Card>
        <SectionTitle hint="Which forecast drives the recommendation">Forecast model</SectionTitle>
        <View style={styles.wrap}>
          <Chip label="Trained model" sub="Gradient boosting (default)" active={settings.model !== 'baseline'} onPress={() => update({ model: 'selected' })} />
          <Chip label="Baseline" sub="Price stays the same" active={settings.model === 'baseline'} onPress={() => update({ model: 'baseline' })} />
        </View>
        <Text style={styles.muted}>
          The trained gradient-boosting model is the default (test MAE ≈ 42 RWF/kg). The baseline ("the price stays the same", ≈ 41 RWF/kg) is the benchmark it was tested against; the two are statistically tied.
        </Text>
      </Card>

      <Card>
        <SectionTitle hint="Leave empty to use the project's default assumptions">Storage on your farm</SectionTitle>
        {crops.length === 0 && <Text style={styles.muted}>Connect to the server to edit per-crop storage values.</Text>}
        {crops.map((c) => {
          const o = settings.storage[c.name] ?? {};
          return (
            <View key={c.name} style={{ marginBottom: 14 }}>
              <Text style={styles.crop}>{c.name}</Text>
              <View style={{ flexDirection: 'row', gap: 12 }}>
                <Field
                  label="Loss per day"
                  suffix="%"
                  keyboardType="numeric"
                  placeholder={(c.default_daily_loss_rate * 100).toFixed(1)}
                  defaultValue={o.lossPct?.toString() ?? ''}
                  onChangeText={(v) => setStorage(c.name, 'lossPct', v)}
                />
                <Field
                  label="Cost per day"
                  suffix="RWF/kg"
                  keyboardType="numeric"
                  placeholder={String(c.default_daily_cost_per_kg)}
                  defaultValue={o.costPerKg?.toString() ?? ''}
                  onChangeText={(v) => setStorage(c.name, 'costPerKg', v)}
                />
              </View>
            </View>
          );
        })}
      </Card>

      <Button
        title="Reset all settings"
        onPress={() => {
          reset();
          setUrl(DEFAULT_API_URL);
          setStatus(null);
        }}
      />
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  page: { padding: 16, paddingBottom: 40, maxWidth: 720, width: '100%', alignSelf: 'center' },
  wrap: { flexDirection: 'row', flexWrap: 'wrap' },
  muted: { fontSize: 12, color: colors.muted, marginTop: 8, lineHeight: 17 },
  crop: { fontSize: 14, fontWeight: '700', color: colors.ink, marginBottom: 6 },
});
