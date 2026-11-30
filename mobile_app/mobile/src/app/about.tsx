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
    'Ten models were tested on later periods than they learned from. None beat the simple rule "the price in a few days equals today\'s price" (persistence), so that rule is the default. A typical forecast is about 40 RWF/kg off (≈6%). The range shown around each forecast is a calibrated 80% range: in testing on later months it contained the real price 81% of the time.',
  ],
  [
    'Break-even price',
    'Waiting h days only pays if the future price is above (today\'s price + cost × h) ÷ (1 − daily loss × h). The app shows that price and how often prices actually rose that much in the past.',
  ],
  [
    'Limits',
    'Storage loss and cost are planning assumptions, not measurements — set your own in Settings. About 21 months of data with a gap in Aug–Oct 2025. Advice is decision support, not a guarantee.',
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
