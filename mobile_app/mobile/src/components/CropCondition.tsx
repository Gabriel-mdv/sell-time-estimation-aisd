import { Pressable, StyleSheet, Text, View } from 'react-native';
import Svg, { Defs, Ellipse, G, Line, LinearGradient, Path, Stop } from 'react-native-svg';

import type { ConditionStage } from '@/lib/api';
import { colors } from '@/lib/theme';
import { Field } from './ui';

/**
 * Drawn reference pictures for each condition stage (index 0-4, slowest to fastest decay).
 * Drawings rather than photos: no licensing, they work offline, and each stage differs in one
 * clear visual cue. Real photos can replace them later by swapping this component.
 */
const TOMATO: { stops: [string, number][]; spots?: boolean; split?: boolean; squash?: number }[] = [
  { stops: [['#86BC4F', 0], ['#5E9A36', 1]] },
  { stops: [['#86BC4F', 0], ['#9DB84A', 0.45], ['#F08A45', 1]] },
  { stops: [['#C9B44A', 0], ['#E9844A', 0.45], ['#E2553A', 1]] },
  { stops: [['#EE4B32', 0], ['#C62F22', 1]] },
  { stops: [['#A8221B', 0], ['#7A1511', 1]], spots: true, split: true, squash: 0.86 },
];

function TomatoArt({ stage }: { stage: number }) {
  const t = TOMATO[stage];
  const ry = 25 * (t.squash ?? 1);
  return (
    <Svg width={64} height={64} viewBox="0 0 64 64">
      <Defs>
        <LinearGradient id={`tom${stage}`} x1="0" y1="0" x2="0" y2="1">
          {t.stops.map(([c, o]) => (
            <Stop key={o} offset={o} stopColor={c} />
          ))}
        </LinearGradient>
      </Defs>
      <Ellipse cx={32} cy={64 - 6 - ry} rx={27} ry={ry} fill={`url(#tom${stage})`} />
      <Ellipse cx={22} cy={64 - 6 - ry * 1.45} rx={6} ry={3.5} fill="#FFFFFF" opacity={0.28} />
      {t.spots && (
        <G fill="#3E0B08" opacity={0.55}>
          <Ellipse cx={41} cy={44} rx={4} ry={3} />
          <Ellipse cx={24} cy={49} rx={3} ry={2.2} />
        </G>
      )}
      {t.split && <Path d="M30 30 q4 6 1 12 q-2 4 1 8" stroke="#F4C7A1" strokeWidth={2} fill="none" />}
      <Path d="M32 15 l-9 -3 l6 5 l-8 3 l9 0 l2 6 l2 -6 l9 0 l-8 -3 l6 -5 z" fill="#3E7D2C" />
      <Line x1={32} y1={14} x2={33} y2={7} stroke="#3E7D2C" strokeWidth={2.5} strokeLinecap="round" />
    </Svg>
  );
}

const CARROT: { body: string; leaf: string; bend: number; droop: number; wrinkles?: boolean; spots?: boolean }[] = [
  { body: '#F27F1B', leaf: '#3E9A3A', bend: 0, droop: 0 },
  { body: '#EE7A1E', leaf: '#7A9A3A', bend: 0, droop: 3 },
  { body: '#E07425', leaf: '#9A9446', bend: 6, droop: 5, wrinkles: false },
  { body: '#C9722F', leaf: '#9C8A4E', bend: 13, droop: 7, wrinkles: true },
  { body: '#A9662E', leaf: '#7D6B45', bend: 16, droop: 8, wrinkles: true, spots: true },
];

function CarrotArt({ stage }: { stage: number }) {
  const c = CARROT[stage];
  const tipX = 32 + c.bend;
  const body = `M24 16 Q22 34 ${tipX - 1} 60 Q${tipX + 1} 61 ${tipX + 1} 59 Q42 34 40 16 Z`;
  return (
    <Svg width={64} height={64} viewBox="0 0 64 64">
      <G stroke={c.leaf} strokeWidth={3} strokeLinecap="round" fill="none">
        <Path d={`M30 16 Q${24 - c.droop} ${8 + c.droop / 2} ${18 - c.droop} ${3 + c.droop}`} />
        <Path d={`M32 16 Q32 8 ${32 + c.droop / 3} ${2 + c.droop}`} />
        <Path d={`M34 16 Q${40 + c.droop} ${8 + c.droop / 2} ${46 + c.droop} ${3 + c.droop}`} />
      </G>
      <Path d={body} fill={c.body} />
      <G stroke="#00000033" strokeWidth={1.4} strokeLinecap="round">
        <Line x1={27} y1={26} x2={31} y2={26} />
        <Line x1={33} y1={34} x2={37} y2={34} />
        <Line x1={29} y1={43} x2={32} y2={43} />
        {c.wrinkles && (
          <>
            <Line x1={26} y1={30} x2={37} y2={31} />
            <Line x1={28} y1={39} x2={37} y2={40} />
            <Line x1={29} y1={48} x2={35} y2={49} />
          </>
        )}
      </G>
      {c.spots && (
        <G fill="#3B2412" opacity={0.6}>
          <Ellipse cx={30} cy={30} rx={2.6} ry={2} />
          <Ellipse cx={34} cy={45} rx={2} ry={1.6} />
          <Line x1={26} y1={36} x2={21} y2={38} stroke="#E8C9A0" strokeWidth={1} />
          <Line x1={38} y1={41} x2={43} y2={43} stroke="#E8C9A0" strokeWidth={1} />
        </G>
      )}
    </Svg>
  );
}

export function StageArt({ crop, stage }: { crop: string; stage: number }) {
  return crop === 'Carrot' ? <CarrotArt stage={stage} /> : <TomatoArt stage={stage} />;
}

type Props = {
  crop: string;
  stages: ConditionStage[];
  ripeness?: string;
  onRipeness: (key: string | undefined) => void;
  temp: string;
  onTemp: (v: string) => void;
  humidity: string;
  onHumidity: (v: string) => void;
  tempInvalid: boolean;
  humidityInvalid: boolean;
};

/** "Which picture looks most like your crop?" plus optional storage temperature and humidity. */
export function CropConditionPicker(p: Props) {
  const tomato = p.crop === 'Tomato';
  return (
    <View>
      <Text style={styles.question}>
        {tomato ? 'Which picture looks most like your tomatoes?' : 'Which picture looks most like your carrots?'}
      </Text>
      <View style={styles.grid}>
        {p.stages.map((s, i) => {
          const active = p.ripeness === s.key;
          return (
            <Pressable
              key={s.key}
              onPress={() => p.onRipeness(active ? undefined : s.key)}
              accessibilityRole="radio"
              accessibilityState={{ selected: active }}
              accessibilityLabel={`${s.label}: ${s.hint}`}
              style={({ pressed }) => [styles.stage, active && styles.stageActive, pressed && { opacity: 0.75 }]}
            >
              <StageArt crop={p.crop} stage={i} />
              <Text style={[styles.stageLabel, active && { color: colors.brand }]} numberOfLines={2}>
                {s.label}
              </Text>
              <Text style={styles.stageHint} numberOfLines={3}>
                {s.hint}
              </Text>
            </Pressable>
          );
        })}
        <Pressable
          onPress={() => p.onRipeness(undefined)}
          accessibilityRole="radio"
          accessibilityState={{ selected: p.ripeness === undefined }}
          style={({ pressed }) => [styles.stage, styles.unsure, p.ripeness === undefined && styles.stageActive, pressed && { opacity: 0.75 }]}
        >
          <Text style={styles.unsureMark}>?</Text>
          <Text style={[styles.stageLabel, p.ripeness === undefined && { color: colors.brand }]}>Not sure</Text>
          <Text style={styles.stageHint}>Use a typical rate</Text>
        </Pressable>
      </View>

      <Text style={[styles.question, { marginTop: 14 }]}>Storage conditions (if you know them)</Text>
      <View style={{ flexDirection: 'row', gap: 12 }}>
        <Field label="Temperature" suffix="°C" keyboardType="numeric" placeholder="optional" value={p.temp} onChangeText={p.onTemp} />
        <Field label="Humidity" suffix="%" keyboardType="numeric" placeholder="optional" value={p.humidity} onChangeText={p.onHumidity} />
      </View>
      {p.tempInvalid && <Text style={styles.error}>Enter a temperature between −5 and 50 °C, or leave it empty.</Text>}
      {p.humidityInvalid && <Text style={styles.error}>Enter a humidity between 0 and 100 %, or leave it empty.</Text>}
      <Text style={styles.muted}>
        All optional. Riper crops, warm rooms and dry air spoil faster, so the app raises the daily loss. These are rules of thumb,
        not measurements; leave them empty and the advice still works.
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  question: { fontSize: 13, color: colors.muted, fontWeight: '600', marginBottom: 8 },
  grid: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  stage: {
    width: 104,
    alignItems: 'center',
    paddingVertical: 8,
    paddingHorizontal: 6,
    borderRadius: 12,
    borderWidth: 1.5,
    borderColor: colors.line,
    backgroundColor: '#fff',
  },
  stageActive: { borderColor: colors.brand, backgroundColor: colors.brandSoft },
  stageLabel: { fontSize: 13, fontWeight: '700', color: colors.ink, marginTop: 4, textAlign: 'center' },
  stageHint: { fontSize: 11, color: colors.muted, marginTop: 2, textAlign: 'center', lineHeight: 14 },
  unsure: { justifyContent: 'center' },
  unsureMark: { fontSize: 34, fontWeight: '800', color: colors.muted, height: 64, lineHeight: 64 },
  muted: { fontSize: 12, color: colors.muted, marginTop: 8, lineHeight: 17 },
  error: { fontSize: 12, color: colors.danger, marginTop: 6 },
});
