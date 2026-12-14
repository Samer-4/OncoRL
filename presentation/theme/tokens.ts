// Design tokens shared by every component. Colours mirror styles/main.css.
// Red marks our methods, tumours and toxicity; blue marks healthy neutrophils; gold marks the drug; greys are context.
// Chart identity is never colour alone: every series also has a marker shape and a direct label.
export const C = {
  red: '#C9112E',
  redDark: '#A30C25',
  redLight: '#FBE7EA',
  gold: '#A4804A',
  goldLight: '#F3ECE1',
  ink: '#1D1D1F',
  ink2: '#5F5F66',
  gray: '#8C9196',
  grayLight: '#EAEAEC',
  grid: '#F0F0F2',
  blue: '#3B74AE',
  blueLight: '#E4EEF8',
  blueLine: '#9DBBDA',
  skin: '#F1F2F4',
  skinLine: '#C5C9CF',
  white: '#FFFFFF',
} as const

// one tick per main slide in the footer; the gap after tick 10 marks the hand-off between the two presenters
export const SECTIONS = ['Project', 'Focus', 'Problem', 'Why RL', 'Simulator', 'Population', 'POMDP', 'Journey', 'TD3', 'Bayes',
  'Features', 'Lex', 'Architecture', 'Example', 'Method', 'Ablation', 'Results', 'External', 'Limits', 'Demo'] as const
export const HANDOFF_AT = 10 // slides 1-10: Samer; 11-20: Akash

export type Marker = 'circle' | 'square' | 'diamond' | 'triangle' | 'triangleDown'

/** SVG path for a marker centred on (0, 0) with "radius" r. */
export function markerPath(m: Marker, r = 8): string {
  switch (m) {
    case 'square':
      return `M${-r * 0.86},${-r * 0.86}h${r * 1.72}v${r * 1.72}h${-r * 1.72}Z`
    case 'diamond':
      return `M0,${-r * 1.18}L${r * 1.05},0L0,${r * 1.18}L${-r * 1.05},0Z`
    case 'triangle':
      return `M0,${-r * 1.12}L${r * 1.05},${r * 0.74}L${-r * 1.05},${r * 0.74}Z`
    case 'triangleDown':
      return `M0,${r * 1.12}L${r * 1.05},${-r * 0.74}L${-r * 1.05},${-r * 0.74}Z`
    default:
      return `M${r},0A${r},${r} 0 1,1 ${-r},0A${r},${r} 0 1,1 ${r},0Z`
  }
}
