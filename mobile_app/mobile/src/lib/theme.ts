export const colors = {
  bg: '#F5F7F4',
  card: '#FFFFFF',
  ink: '#18231C',
  muted: '#5E6B62',
  line: '#E1E6E0',
  brand: '#1F6B45',
  brandSoft: '#E8F3EC',
  sell: '#1F6B45',
  wait: '#B5651D',
  waitSoft: '#FBF0E4',
  danger: '#B3261E',
  dangerSoft: '#FCEAE8',
};

export const rwf = (n: number) => `${Math.round(n).toLocaleString('en-US')} RWF`;
export const perKg = (n: number) => `${Math.round(n).toLocaleString('en-US')} RWF/kg`;
export const signed = (n: number) => `${n >= 0 ? '+' : '−'}${Math.abs(Math.round(n)).toLocaleString('en-US')} RWF`;

export function formatDate(iso: string) {
  const d = new Date(`${iso}T00:00:00`);
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
}
