import { StyleSheet, Text, View } from 'react-native';

import type { Advice } from '@/lib/api';
import { colors, formatDate, perKg, rwf, signed } from '@/lib/theme';
import { Card } from './ui';

export function DecisionCard({ advice }: { advice: Advice }) {
  const wait = advice.recommendation === 'WAIT';
  const best = advice.options.find((o) => o.horizon === advice.best_horizon) ?? advice.options[0];
  return (
    <View style={[styles.decision, { backgroundColor: wait ? colors.wait : colors.sell }]} accessibilityRole="summary">
      <Text style={styles.decisionKicker}>RECOMMENDATION</Text>
      <Text style={styles.decisionHeadline}>{advice.headline}</Text>
      <Text style={styles.decisionTotal}>
        {rwf(best.total_rwf)} for {advice.quantity_kg.toLocaleString('en-US')} kg
      </Text>
      <Text style={styles.decisionReason}>{advice.reason}</Text>
    </View>
  );
}

export function OptionsTable({ advice }: { advice: Advice }) {
  return (
    <Card>
      <Text style={styles.cardTitle}>Compare your options</Text>
      <Text style={styles.cardHint}>
        Net value after {(advice.assumptions.daily_loss_rate * 100).toFixed(1)}% loss and{' '}
        {advice.assumptions.daily_cost_per_kg} RWF/kg storage cost per day.
      </Text>
      <LossBreakdown advice={advice} />
      {advice.options.map((o) => {
        const isBest = o.horizon === advice.best_horizon;
        return (
          <View key={o.horizon} style={[styles.row, isBest && styles.rowBest]}>
            <View style={{ flex: 1 }}>
              <Text style={styles.rowLabel}>
                {o.label}
                {isBest ? '  ✓' : ''}
              </Text>
              {o.horizon === 0 ? (
                <Text style={styles.rowSub}>at {perKg(o.forecast_price)}</Text>
              ) : (
                <>
                  {o.forecast_source === 'farmer' ? (
                    <Text style={styles.rowSub}>
                      Your expected price {perKg(o.forecast_price)} (model forecast {perKg(o.selected_forecast ?? o.baseline_forecast ?? 0)})
                    </Text>
                  ) : (
                    <Text style={styles.rowSub}>
                      Forecast {perKg(o.forecast_price)} (80% range {Math.round(o.forecast_low ?? 0)}–{Math.round(o.forecast_high ?? 0)})
                    </Text>
                  )}
                  <Text style={styles.rowSub}>
                    Pays only above {perKg(o.breakeven_price ?? 0)} · happened{' '}
                    {o.chance_wait_pays_pct !== undefined && Number.isFinite(o.chance_wait_pays_pct)
                      ? `${Math.round(o.chance_wait_pays_pct)}%`
                      : 'n/a'}{' '}
                    of the time
                  </Text>
                </>
              )}
            </View>
            <View style={{ alignItems: 'flex-end' }}>
              <Text style={styles.rowTotal}>{rwf(o.total_rwf)}</Text>
              {o.horizon > 0 && (
                <Text style={[styles.rowGain, { color: o.gain_vs_now_rwf >= 0 ? colors.sell : colors.danger }]}>
                  {signed(o.gain_vs_now_rwf)}
                </Text>
              )}
            </View>
          </View>
        );
      })}
    </Card>
  );
}

const FACTOR_NAME = { condition: 'Crop looks', temperature: 'Storage at', humidity: 'Humidity' } as const;

/** How the crop condition changed the daily loss (only shown when the farmer described it). */
function LossBreakdown({ advice }: { advice: Advice }) {
  const a = advice.assumptions;
  const factors = a.loss_rate_factors ?? [];
  if (!factors.length || a.base_daily_loss_rate === undefined) return null;
  const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
  return (
    <View style={styles.breakdown}>
      <Text style={styles.breakdownLine}>
        {a.loss_rate_source === 'entered' ? 'Your loss rate' : 'Typical loss'}: {pct(a.base_daily_loss_rate)} per day
      </Text>
      {factors.map((f) => (
        <Text key={f.factor} style={styles.breakdownLine}>
          {FACTOR_NAME[f.factor]} “{f.value}”: ×{f.multiplier.toFixed(2)}
        </Text>
      ))}
      <Text style={[styles.breakdownLine, { fontWeight: '700' }]}>Used for your crop: {pct(a.daily_loss_rate)} per day</Text>
      <Text style={styles.breakdownNote}>Rules of thumb, not measurements.</Text>
    </View>
  );
}

/** Conditions under which testing showed the advice to be less reliable (from the API's guardrails). */
export function WarningsCard({ advice }: { advice: Advice }) {
  if (!advice.warnings?.length) return null;
  return (
    <View style={styles.warnings} accessibilityRole="alert">
      <Text style={styles.warningsTitle}>Check before you rely on this</Text>
      {advice.warnings.map((w) => (
        <Text key={w.code} style={styles.warningItem}>
          • {w.message}
        </Text>
      ))}
    </View>
  );
}

export function ProvenanceNote({ advice }: { advice: Advice }) {
  const stale = advice.observation_age_days > 7;
  return (
    <Text style={[styles.provenance, stale && { color: colors.danger }]}>
      {advice.price_source === 'entered'
        ? `Using the price you entered (${perKg(advice.price_today)}). Last market report: ${perKg(advice.observed_price)} on ${formatDate(advice.observed_date)}.`
        : `Using the last reported market price from ${formatDate(advice.observed_date)}.`}
      {stale ? ` This market's last report is ${advice.observation_age_days} days older than the newest data — enter today's price for better advice.` : ''}
      {`\nModel: ${advice.model_used}.`}
    </Text>
  );
}

const styles = StyleSheet.create({
  decision: { borderRadius: 16, padding: 18, marginBottom: 14 },
  decisionKicker: { color: '#ffffffb3', fontSize: 11, fontWeight: '700', letterSpacing: 1.2 },
  decisionHeadline: { color: '#fff', fontSize: 30, fontWeight: '800', marginTop: 4 },
  decisionTotal: { color: '#fff', fontSize: 16, fontWeight: '600', marginTop: 2 },
  decisionReason: { color: '#ffffffe6', fontSize: 14, lineHeight: 20, marginTop: 10 },
  cardTitle: { fontSize: 15, fontWeight: '700', color: colors.ink },
  cardHint: { fontSize: 12, color: colors.muted, marginTop: 2, marginBottom: 8 },
  breakdown: { backgroundColor: colors.bg, borderRadius: 10, padding: 10, marginBottom: 10 },
  breakdownLine: { fontSize: 12, color: colors.ink, lineHeight: 18 },
  breakdownNote: { fontSize: 11, color: colors.muted, marginTop: 2 },
  row: { flexDirection: 'row', paddingVertical: 11, borderTopWidth: 1, borderColor: colors.line, gap: 10 },
  rowBest: { backgroundColor: colors.brandSoft, marginHorizontal: -16, paddingHorizontal: 16 },
  rowLabel: { fontSize: 15, fontWeight: '700', color: colors.ink },
  rowSub: { fontSize: 12, color: colors.muted, marginTop: 2 },
  rowTotal: { fontSize: 15, fontWeight: '700', color: colors.ink },
  rowGain: { fontSize: 12, fontWeight: '600', marginTop: 2 },
  warnings: { backgroundColor: colors.waitSoft, borderRadius: 12, padding: 14, marginBottom: 14, borderLeftWidth: 4, borderLeftColor: colors.wait },
  warningsTitle: { fontSize: 14, fontWeight: '700', color: colors.ink, marginBottom: 4 },
  warningItem: { fontSize: 13, color: colors.ink, lineHeight: 19, marginTop: 4 },
  provenance: { fontSize: 12, color: colors.muted, lineHeight: 18, marginBottom: 14 },
});
