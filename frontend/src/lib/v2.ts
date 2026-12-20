export const RISK_LABEL: Record<string, string> = {
  low: 'Low risk',
  medium: 'Medium risk',
  high: 'High risk',
}

export const RISK_TONE: Record<string, 'success' | 'warning' | 'danger'> = {
  low: 'success',
  medium: 'warning',
  high: 'danger',
}

export const RISK_COLOR: Record<string, string> = {
  low: '#059073',
  medium: '#d97706',
  high: '#be123c',
}

export const MODEL_COLORS: Record<string, string> = {
  xgboost: '#3b82f6',
  ebm: '#12b18b',
  default: '#7c3aed',
}

export function modelColor(id: string) {
  return MODEL_COLORS[id] ?? MODEL_COLORS.default
}

export function titleCase(value: string) {
  return value
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase())
}

export function formatSigned(value: number | null | undefined, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)}`
}
