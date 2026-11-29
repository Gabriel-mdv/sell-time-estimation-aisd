import { Link, Stack } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { Pressable, Text } from 'react-native';

import { SettingsProvider } from '@/lib/settings';
import { colors } from '@/lib/theme';

function HeaderLink({ href, label }: { href: '/settings' | '/about'; label: string }) {
  return (
    <Link href={href} asChild>
      <Pressable hitSlop={10} style={{ paddingHorizontal: 8 }}>
        <Text style={{ color: '#fff', fontWeight: '600', fontSize: 15 }}>{label}</Text>
      </Pressable>
    </Link>
  );
}

export default function RootLayout() {
  return (
    <SettingsProvider>
      <StatusBar style="light" />
      <Stack
        screenOptions={{
          headerStyle: { backgroundColor: colors.brand },
          headerTintColor: '#fff',
          headerTitleStyle: { fontWeight: '700' },
          contentStyle: { backgroundColor: colors.bg },
        }}
      >
        <Stack.Screen
          name="index"
          options={{
            title: 'Sell-Timing Advisor',
            headerRight: () => (
              <>
                <HeaderLink href="/about" label="About" />
                <HeaderLink href="/settings" label="Settings" />
              </>
            ),
          }}
        />
        <Stack.Screen name="settings" options={{ title: 'Settings' }} />
        <Stack.Screen name="about" options={{ title: 'How it works' }} />
      </Stack>
    </SettingsProvider>
  );
}
