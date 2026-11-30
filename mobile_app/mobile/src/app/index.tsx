import { useCallback, useEffect, useMemo, useState } from 'react';
import { KeyboardAvoidingView, Platform, RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';

import { DecisionCard, OptionsTable, ProvenanceNote, WarningsCard } from '@/components/AdviceResult';
import { PriceChart } from '@/components/PriceChart';
import { Button, Card, Chip, Field, Notice, SectionTitle } from '@/components/ui';
import { Advice, api, Meta, PricePoint } from '@/lib/api';
import { useSettings } from '@/lib/settings';
import { colors, formatDate, perKg } from '@/lib/theme';

const parseNum = (s: string) => {
  const n = Number(s.replace(/,/g, '').trim());
  return s.trim() !== '' && Number.isFinite(n) ? n : undefined;
};

export default function AdvisorScreen() {
  const { settings, ready, update } = useSettings();
  const [meta, setMeta] = useState<Meta | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [loadingMeta, setLoadingMeta] = useState(false);

  const [crop, setCrop] = useState<string | undefined>(settings.lastCrop);
  const [marketId, setMarketId] = useState<string | undefined>(settings.lastMarket);
  const [search, setSearch] = useState('');
  const [quantity, setQuantity] = useState(settings.lastQuantity ?? '100');
  const [priceToday, setPriceToday] = useState('');

  const [history, setHistory] = useState<PricePoint[]>([]);
  const [advice, setAdvice] = useState<Advice | null>(null);
  const [adviceError, setAdviceError] = useState<string | null>(null);
  const [loadingAdvice, setLoadingAdvice] = useState(false);

  const loadMeta = useCallback(async () => {
    setLoadingMeta(true);
    setMetaError(null);
    try {
      const m = await api.meta(settings.apiUrl);
      setMeta(m);
      setCrop((c) => (c && m.crops.some((x) => x.name === c) ? c : m.crops[0]?.name));
    } catch (e) {
      setMetaError((e as Error).message);
    } finally {
      setLoadingMeta(false);
    }
  }, [settings.apiUrl]);

  useEffect(() => {
    if (ready) loadMeta();
  }, [ready, loadMeta]);

  // Restore the last selection once persisted settings have loaded.
  useEffect(() => {
    if (!ready) return;
    if (settings.lastCrop) setCrop((c) => c ?? settings.lastCrop);
    if (settings.lastMarket) setMarketId((m) => m ?? settings.lastMarket);
    if (settings.lastQuantity) setQuantity(settings.lastQuantity);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready]);

  const cropInfo = meta?.crops.find((c) => c.name === crop);
  const markets = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (cropInfo?.markets ?? []).filter((m) => !q || `${m.location} ${m.region}`.toLowerCase().includes(q));
  }, [cropInfo, search]);
  const market = cropInfo?.markets.find((m) => m.id === marketId);

  // Reset market if it does not exist for the chosen crop.
  useEffect(() => {
    if (cropInfo && marketId && !cropInfo.markets.some((m) => m.id === marketId)) setMarketId(undefined);
  }, [cropInfo, marketId]);

  useEffect(() => {
    setAdvice(null);
    setHistory([]);
    if (!crop || !market) return;
    api.history(settings.apiUrl, crop, market.id).then((r) => setHistory(r.points)).catch(() => setHistory([]));
  }, [crop, market, settings.apiUrl]);

  const qty = parseNum(quantity);
  const price = parseNum(priceToday);
  const qtyInvalid = qty === undefined || qty <= 0;
  const priceInvalid = priceToday.trim() !== '' && (price === undefined || price <= 0);

  async function getAdvice() {
    if (!crop || !market || qtyInvalid || priceInvalid) return;
    setLoadingAdvice(true);
    setAdviceError(null);
    const override = settings.storage[crop] ?? {};
    try {
      const a = await api.advice(settings.apiUrl, {
        crop,
        market_id: market.id,
        quantity_kg: qty!,
        price_today: price,
        daily_loss_rate: override.lossPct !== undefined ? override.lossPct / 100 : undefined,
        daily_cost_per_kg: override.costPerKg,
        model: settings.model,
      });
      setAdvice(a);
      update({ lastCrop: crop, lastMarket: market.id, lastQuantity: quantity });
    } catch (e) {
      setAdviceError((e as Error).message);
    } finally {
      setLoadingAdvice(false);
    }
  }

  return (
    <KeyboardAvoidingView style={{ flex: 1 }} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
      <ScrollView
        contentContainerStyle={styles.page}
        keyboardShouldPersistTaps="handled"
        contentInsetAdjustmentBehavior="automatic"
        refreshControl={<RefreshControl refreshing={loadingMeta} onRefresh={loadMeta} />}
      >
        <Text style={styles.intro}>Should you sell your harvest today, or store it and sell in 1–3 days?</Text>

        {metaError && (
          <Notice tone="error">
            {metaError}
            {'\n'}Pull down to retry.
          </Notice>
        )}
        {loadingMeta && !meta && <Notice>Connecting to the advisor server… The first request can take up to a minute while it wakes up.</Notice>}

        {meta && (
          <>
            <Card>
              <SectionTitle>1. Crop</SectionTitle>
              <View style={styles.wrap}>
                {meta.crops.map((c) => (
                  <Chip key={c.name} label={c.name} active={c.name === crop} onPress={() => setCrop(c.name)} />
                ))}
              </View>
            </Card>

            <Card>
              <SectionTitle hint={`${cropInfo?.markets.length ?? 0} markets · most recently reported first`}>2. Market</SectionTitle>
              <Field label="Search" placeholder="Market or district" value={search} onChangeText={setSearch} autoCorrect={false} />
              <View style={[styles.wrap, { marginTop: 10 }]}>
                {markets.map((m) => (
                  <Chip
                    key={m.id}
                    label={m.location}
                    sub={`${m.region} · ${Math.round(m.latest_price)}`}
                    active={m.id === marketId}
                    onPress={() => setMarketId(m.id)}
                  />
                ))}
                {markets.length === 0 && <Text style={styles.muted}>No market matches “{search}”.</Text>}
              </View>
              {market && (
                <Text style={styles.muted}>
                  Last report: {perKg(market.latest_price)} on {formatDate(market.latest_date)} · {market.observations} observations
                </Text>
              )}
            </Card>

            <Card>
              <SectionTitle>3. Your harvest</SectionTitle>
              <View style={{ flexDirection: 'row', gap: 12 }}>
                <Field label="Quantity" suffix="kg" keyboardType="numeric" value={quantity} onChangeText={setQuantity} />
                <Field
                  label="Price offered today"
                  suffix="RWF/kg"
                  keyboardType="numeric"
                  placeholder={market ? String(Math.round(market.latest_price)) : 'optional'}
                  value={priceToday}
                  onChangeText={setPriceToday}
                />
              </View>
              {qtyInvalid && <Text style={styles.error}>Enter a quantity above 0.</Text>}
              {priceInvalid && <Text style={styles.error}>Enter a valid price, or leave it empty to use the last report.</Text>}
              <Text style={[styles.muted, { marginBottom: 10 }]}>Leave the price empty to use the last reported market price.</Text>
              <Button
                title={market ? 'Get advice' : 'Choose a market first'}
                onPress={getAdvice}
                loading={loadingAdvice}
                disabled={!market || qtyInvalid || priceInvalid}
              />
            </Card>

            {adviceError && <Notice tone="error">{adviceError}</Notice>}

            {advice && (
              <>
                <DecisionCard advice={advice} />
                <WarningsCard advice={advice} />
                <OptionsTable advice={advice} />
              </>
            )}

            {market && history.length > 0 && (
              <Card>
                <SectionTitle hint="Last 90 days at this market">Price trend</SectionTitle>
                <PriceChart points={history} options={advice?.options} priceToday={advice?.price_today} />
              </Card>
            )}

            {advice && <ProvenanceNote advice={advice} />}
            <Text style={styles.footer}>
              {meta.source}. Data through {formatDate(meta.data_through)}.
            </Text>
          </>
        )}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  page: { padding: 16, paddingBottom: 40, maxWidth: 720, width: '100%', alignSelf: 'center' },
  intro: { fontSize: 15, color: colors.muted, marginBottom: 14, lineHeight: 21 },
  wrap: { flexDirection: 'row', flexWrap: 'wrap' },
  muted: { fontSize: 12, color: colors.muted, marginTop: 6 },
  error: { fontSize: 12, color: colors.danger, marginTop: 6 },
  footer: { fontSize: 11, color: colors.muted, textAlign: 'center', marginTop: 4 },
});
