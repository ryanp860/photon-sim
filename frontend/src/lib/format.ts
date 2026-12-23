const num = (v: number, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : '—')

export const fmt = {
  num,
  pct: (v: number, digits = 1) => `${num(v * 100, digits)}%`,
  eng: (v: number, digits = 1) =>
    new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: digits }).format(v),
  ms: (v: number) => `${num(v)} ms`,
  ns: (v: number) => `${num(v)} ns`,
  mw: (v: number) => (v >= 1000 ? `${num(v / 1000)} W` : `${num(v)} mW`),
}

export const chartTheme = {
  primary: '#38bdf8',
  secondary: '#34d399',
  tertiary: '#e879f9',
  accent: '#fbbf24',
  grid: '#27272f',
  axis: '#52525b',
  axisLabel: '#a1a1aa',
}

export const tooltipStyle = {
  background: '#12121a',
  border: '1px solid #27272f',
  borderRadius: 6,
  fontSize: 12,
}
