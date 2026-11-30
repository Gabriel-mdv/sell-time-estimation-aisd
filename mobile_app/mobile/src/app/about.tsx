import { ScrollView, StyleSheet, Text } from 'react-native';

import { Card } from '@/components/ui';
import { colors } from '@/lib/theme';

const SECTIONS: [string, string][] = [
  [
    'What the app does',
    'It compares selling your harvest today with storing it and selling in 1, 2 or 3 days. Storing can earn a higher price, but some of the crop spoils and storage costs money. The app nets those against the expected price.',
  ],
  [
    'Where the prices come from',
    'Farmgate prices in RWF/kg reported by Esoko Rwanda (via TangaBid) for tomatoes and carrots across Rwandan markets. Records are validated and de-duplicated, and conflicting reports are set aside.',
  ],
  [
    'How the forecast is chosen',
    'Ten models were tested on later periods than they learned from. None beat the simple rule "the price in a few days equals today\'s price" (persistence), so that rule is the default. A typical forecast is about 40 RWF/kg off (≈6%). The range shown around each forecast is a calibrated 80% range, widened right after a price move: in testing on later months it contained the real price about 80% of the time after a move and 90% otherwise.',
  ],
  [
    'Break-even price',
    'Waiting h days only pays if the future price is above (today\'s price + cost × h) ÷ (1 − daily loss × h). The app shows that price and how often prices actually rose that much in the past.',
  ],
  [
    'When to be careful',
    'Testing found the advice is least accurate at Nyabugogo (Kigali wholesale), right after a price jump, in unusually unstable weeks and during the March–May long rains. Sudden market-wide price swings of 30–40% happen and cannot be predicted from past prices. The app shows a warning box in these situations.',
  ],
  [
    'Limits',
    'Forecasts cover 1–3 days only. The accuracy above assumes you enter the price you are offered today. Market reports reach the app 1–3 days late, and forecasts made from the last report were about 78 RWF/kg off instead of 40. A price older than 7 days is unreliable (prices move about 12% a week), and a 10% mistake in the price you enter doubles the forecast error. On this data the app finds no reliable reason to wait, so its main value is avoiding the losses of waiting blindly. Storage loss and cost are planning assumptions, not measurements: set your own in Settings. About 21 months of data with a gap in Aug–Oct 2025. Advice is decision support, not a guarantee.',
  ],
];

export default function AboutScreen() {
  return (
    <ScrollView contentContainerStyle={styles.page} contentInsetAdjustmentBehavior="automatic">
      {SECTIONS.map(([title, body]) => (
        <Card key={title}>
          <Text style={styles.title}>{title}</Text>
          <Text style={styles.body}>{body}</Text>
        </Card>
      ))}
      <Text style={styles.footer}>Multi-Crop Sell-Timing Advisor for Rwanda · 04-652 AI System Design</Text>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  page: { padding: 16, paddingBottom: 40, maxWidth: 720, width: '100%', alignSelf: 'center' },
  title: { fontSize: 15, fontWeight: '700', color: colors.ink, marginBottom: 6 },
  body: { fontSize: 14, color: colors.muted, lineHeight: 21 },
  footer: { fontSize: 11, color: colors.muted, textAlign: 'center' },
});
