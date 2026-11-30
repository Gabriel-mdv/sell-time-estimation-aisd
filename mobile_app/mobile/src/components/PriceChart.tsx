import { useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Svg, { Circle, Line, Path, Rect, Text as SvgText } from 'react-native-svg';

import type { Option, PricePoint } from '@/lib/api';
import { colors } from '@/lib/theme';

const H = 190;
const PAD = { top: 14, right: 12, bottom: 22, left: 44 };
const DAY = 86_400_000;

/** Recent observed prices, then the 1–3 day forecasts with their calibrated 80% range. */
export function PriceChart({ points, options, priceToday }: { points: PricePoint[]; options?: Option[]; priceToday?: number }) {
  const [width, setWidth] = useState(0);
  const forecasts = (options ?? []).filter((o) => o.horizon > 0);

  if (points.length < 2) {
    return <Text style={styles.empty}>Not enough recent observations to draw a chart for this market.</Text>;
  }

  const t = points.map((p) => new Date(`${p.date}T00:00:00`).getTime());
  const last = t[t.length - 1];
  const tMin = t[0];
  const tMax = last + (forecasts.length ? 3 * DAY : 0);
  const values = [
    ...points.map((p) => p.price),
    ...forecasts.flatMap((o) => [o.forecast_low ?? o.forecast_price, o.forecast_high ?? o.forecast_price, o.breakeven_price ?? o.forecast_price]),
  ];
  let vMin = Math.min(...values);
  let vMax = Math.max(...values);
  const pad = Math.max((vMax - vMin) * 0.08, 10);
  vMin -= pad;
  vMax += pad;

  const iw = Math.max(width - PAD.left - PAD.right, 1);
  const ih = H - PAD.top - PAD.bottom;
  const x = (ms: number) => PAD.left + ((ms - tMin) / Math.max(tMax - tMin, 1)) * iw;
  const y = (v: number) => PAD.top + (1 - (v - vMin) / (vMax - vMin)) * ih;

  const line = points.map((p, i) => `${i ? 'L' : 'M'}${x(t[i]).toFixed(1)},${y(p.price).toFixed(1)}`).join(' ');
  const ticks = [vMin + pad, (vMin + vMax) / 2, vMax - pad];
  const be1 = forecasts[0]?.breakeven_price;

  return (
    <View onLayout={(e) => setWidth(e.nativeEvent.layout.width)}>
      {width > 0 && (
        <Svg width={width} height={H} accessibilityLabel="Price history chart">
          {ticks.map((v) => (
            <Line key={v} x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} stroke={colors.line} strokeWidth={1} />
          ))}
          {ticks.map((v) => (
            <SvgText key={`l${v}`} x={PAD.left - 6} y={y(v) + 4} fontSize={10} fill={colors.muted} textAnchor="end">
              {Math.round(v)}
            </SvgText>
          ))}
          {forecasts.length > 0 && (
            <Rect x={x(last)} y={PAD.top} width={x(tMax) - x(last)} height={ih} fill={colors.brandSoft} opacity={0.6} />
          )}
          {be1 !== undefined && (
            <Line x1={PAD.left} x2={width - PAD.right} y1={y(be1)} y2={y(be1)} stroke={colors.wait} strokeWidth={1.5} strokeDasharray="5,4" />
          )}
          <Path d={line} stroke={colors.ink} strokeWidth={2} fill="none" />
          {forecasts.map((o) => {
            const fx = x(last + o.horizon * DAY);
            return (
              <Line key={`b${o.horizon}`} x1={fx} x2={fx} y1={y(o.forecast_high ?? o.forecast_price)} y2={y(o.forecast_low ?? o.forecast_price)}
                stroke={colors.brand} strokeWidth={6} strokeLinecap="round" opacity={0.3} />
            );
          })}
          {forecasts.map((o) => (
            <Circle key={`f${o.horizon}`} cx={x(last + o.horizon * DAY)} cy={y(o.forecast_price)} r={4} fill={colors.brand} />
          ))}
          {priceToday !== undefined && <Circle cx={x(last)} cy={y(priceToday)} r={4.5} fill="#fff" stroke={colors.ink} strokeWidth={2} />}
          <SvgText x={PAD.left} y={H - 6} fontSize={10} fill={colors.muted}>{points[0].date}</SvgText>
          <SvgText x={x(last)} y={H - 6} fontSize={10} fill={colors.muted} textAnchor="middle">{points[points.length - 1].date}</SvgText>
        </Svg>
      )}
      {forecasts.length > 0 && (
        <View style={styles.legend}>
          <Legend color={colors.ink} label="Observed price" />
          <Legend color={colors.brand} label="Forecast with 80% range" />
          {be1 !== undefined && <Legend color={colors.wait} label="Break-even (1 day)" dashed />}
        </View>
      )}
    </View>
  );
}

function Legend({ color, label, dashed }: { color: string; label: string; dashed?: boolean }) {
  return (
    <View style={styles.legendItem}>
      <View style={{ width: 14, height: 0, borderTopWidth: 2, borderColor: color, borderStyle: dashed ? 'dashed' : 'solid', marginRight: 6 }} />
      <Text style={styles.legendText}>{label}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  empty: { color: colors.muted, fontSize: 13, paddingVertical: 12 },
  legend: { flexDirection: 'row', flexWrap: 'wrap', marginTop: 6 },
  legendItem: { flexDirection: 'row', alignItems: 'center', marginRight: 14, marginTop: 4 },
  legendText: { fontSize: 12, color: colors.muted },
});
