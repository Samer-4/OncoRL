// The single entry point for research numbers in the deck. Every value comes from research.json, which
// scripts/build-data.mjs generates from the frozen research tables (with SHA-256 of each source). Components format
// values here; they never hard-code a research number.
import raw from './research.json'

export const R = raw as any

export const S22 = R.s22
export const S21 = R.s21
export const TRAIN = R.training
export const DEMO = R.demo
export const METHOD = R.method

/** 3.9485 -> "3.95" */
export const days = (x: number, d = 2) => x.toFixed(d)
/** 0.5694 -> "57%". Rounds half up (0.0755 -> "7.6%" at d = 1), robust to binary floating point. */
export const pct = (x: number, d = 0) => `${(Math.round(100 * x * 10 ** d + 1e-9) / 10 ** d).toFixed(d)}%`
/** 0.25062 -> "0.25" */
export const score = (x: number, d = 2) => (x < 0 && Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d).replace(/^-/, '−')
export const signed = (x: number, d = 3) => {
  const zero = Number(Math.abs(x).toFixed(d)) === 0
  return (zero ? '' : x > 0 ? '+' : '−') + Math.abs(x).toFixed(d)
}
export const int = (x: number) => Math.round(x).toLocaleString('en-US')

// Derived numbers used in the headline and the speaker notes (verified by scripts/verify-data.mjs).
export const HEAD = {
  dsnReduction: pct(S22.derived.dsn_reduction_blx_vs_rule), // "53%"
  blxDsn: days(S22.arms.BLX.dsn), // "3.95"
  ruleDsn: days(S22.arms.RULE.dsn), // "8.35"
  blxTc: score(S22.arms.BLX.tc), // "0.25"
  ruleTc: score(S22.arms.RULE.tc), // "0.36"
  sensBlx: pct(S22.subgroups.sensitive.arms.BLX.viol), // "14%"
  sensRule: pct(S22.subgroups.sensitive.arms.RULE.viol), // "57%"
  sensN: S22.subgroups.sensitive.n, // 425
  sensRel: pct(S22.derived.viol_reduction_sensitive_rel), // "75%"
  violBlx: pct(S22.arms.BLX.viol, 2), // "7.55%"
  violRule: pct(S22.arms.RULE.viol, 2), // "30.25%"
  violRel: pct(S22.derived.viol_reduction_all_rel), // "75%" (every over-budget case is susceptible, so it equals sensRel)
  blxTc3: score(S22.arms.BLX.tc, 3), // "0.251"
  ruleTc3: score(S22.arms.RULE.tc, 3), // "0.364"
}

/** a contrast row of the S22 table by id, e.g. 'BLX-RULE' */
export const contrast = (id: string) => S22.contrasts.find((c: any) => c.id === id)

export const ARM_ORDER_22 = ['RULE', 'TD3c', 'TD3n', 'BTD3', 'LXn', 'BLX'] as const
