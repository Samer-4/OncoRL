<script setup lang="ts">
// Backup 13: all 23 entries of the research timeline (S0 to S22), condensed from the one-line verdicts in
// docs/research/index.md; the study reports are the authority. scripts/verify-data.mjs checks that every quoted number
// appears in the index.
const ROWS = [
  ['S0', 'v1 TD3 benchmark (DTRGym)', 'TD3 did not reliably beat a tumor-feedback heuristic; frequent zero-dose collapse'],
  ['S1', 'Docetaxel simulator and cohorts', 'published PK/PD models; numerical verification, not clinical validation'],
  ['S2', 'Reward design (no agent)', 'constrained formulation E[DSN] ≤ κ recommended'],
  ['S3', 'RL pilot (2 seeds)', 'MATD3 did not outperform TD3; "not a result"'],
  ['S4', 'κ = 10: TD3 vs four MATD3 variants', 'every MATD3 variant below TD3 in tumor control'],
  ['S5', 'Treatment-history features', 'no detectable benefit'],
  ['S6', 'MATD3 diagnostics', 'agents under-dose tolerant patients; critics undervalue higher doses'],
  ['S7', 'Sequential coordinated MATD3', 'recovers the deficit; no demonstrable difference from TD3'],
  ['S8', 'n-step (n = 3) targets', 'no critic-accuracy gain; 2 of 5 coordinated seeds collapsed'],
  ['S9', 'Engineering and math audit', 'critics rank dose changes at chance'],
  ['S10', 'Action-boundary fix', 'zero gradients removed; no reliability or tumor-control gain'],
  ['S11', 'Offline critic benchmark', 'inconclusive (critics at chance)'],
  ['S12', 'Difference-supervised critic', 'GO by registered criteria; gain is a dose-lean correction'],
  ['S13', 'Critic root cause', 'NO-GO: the critic memorizes its training patients'],
  ['S14', 'Structured dose-effect critic', 'TD3 improved vs original TD3 (+0.067), not vs the rule'],
  ['S15', 'Hugging Face showcase', 'educational display; not evidence'],
  ['S16', 'ANC-first formulations', 'lexicographic TD3 above the rule on clean observations (+0.121), not robust to noise'],
  ['S17', 'Lexicographic multi-agent', 'MATD3 below LexTD3 (−0.035); noise-trained LexTD3 restores robustness: foundation'],
  ['S18', 'Architecture screening (7 algorithms)', 'SAC, MASAC, TD3 promising; MADDPG unpromising; no superiority'],
  ['S19', 'Full-scale SAC and MASAC', 'both below noise-trained LexTD3 (−0.058, −0.056)'],
  ['S20', 'Root-cause investigation', 'headroom is patient-level toxicity information; published rule frontier too weak'],
  ['S21', 'External literature benchmark', 'post hoc: above recurrent TD3, TD3 and optimal control; not vs rule or MCTS'],
  ['S22', 'Bayesian LexTD3 (final)', 'vs LexTD3 +0.014 adj, not established; toxicity comparable'],
]
const half = Math.ceil(ROWS.length / 2)
const COLS = [ROWS.slice(0, half), ROWS.slice(half)]
</script>

<template>
  <div class="bk">
    <div v-for="(col, c) in COLS" :key="c" class="col">
      <div v-for="r in col" :key="r[0]" class="row" :class="{ fin: r[0] === 'S22', lex: ['S16', 'S17'].includes(r[0]) }">
        <span class="id">{{ r[0] }}</span>
        <span class="t"><b>{{ r[1] }}</b> {{ r[2] }}</span>
      </div>
    </div>
    <div class="foot">Matched-toxicity differences (adj) are in tumor-control units. From S9 on, a difference is called only if both the hierarchical bootstrap and the seed-level interval exclude zero. Several earlier calls were later revised (docs/research/errata.md).</div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; display: grid; grid-template-columns: 1fr 1fr; gap: 0 30px; align-content: start; }
.row { display: grid; grid-template-columns: 40px 1fr; gap: 8px; border-bottom: 1px solid var(--grid); padding: 3.5px 0; }
.id { font-size: 13px; font-weight: 700; color: var(--ink2); }
.t { font-size: 13px; line-height: 1.3; color: var(--ink2); }
.t b { color: var(--ink); }
.lex .id, .lex .t b { color: var(--red-dark); }
.fin .id, .fin .t b { color: var(--red); }
.foot { grid-column: 1 / -1; font-size: 13px; line-height: 1.35; color: var(--ink2); margin-top: 8px; border-left: 4px solid var(--gray-light); padding-left: 10px; }
</style>
