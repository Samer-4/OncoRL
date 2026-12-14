<script setup lang="ts">
// Backup 12: the S21 external benchmark in detail (held-out cohort 11, medium noise), from data/research.json s21.
import { METHOD, S21, days, pct, score, signed } from '../../data'

const ORDER = ['LXn', 'RULE', 'TD3', 'RTD3', 'OC_N', 'OC_NN', 'MCTS_T', 'MCTS_G']
const SRC: Record<string, string> = {
  LXn: 'ours, frozen (S17)', RULE: 'tuned ANC titration', TD3: 'repository baseline',
  RTD3: 'Kiram et al. 2026, adapted', OC_N: 'Eastman et al. 2021, adapted', OC_NN: 'Eastman et al. 2021, adapted',
  MCTS_T: 'Maier et al. 2021, adapted objective', MCTS_G: 'Maier et al. 2021, published objective',
}
const m = (id: string) => S21.matched_toxicity.find((x: any) => x.comparator === id)
const M = METHOD.s21
</script>

<template>
  <div class="bk">
    <table>
      <thead><tr><th>Method</th><th>Source</th><th>Patients</th><th>Tumor control [95% CI]</th><th>Severe days [95% CI]</th><th>P(DSN &gt; 10)</th><th>LexTD3 − method, matched toxicity</th></tr></thead>
      <tbody>
        <tr v-for="id in ORDER" :key="id" :class="{ ours: id === 'LXn' }">
          <td>{{ S21.arms[id].label }}</td>
          <td class="src">{{ SRC[id] }}</td>
          <td class="num">{{ S21.arms[id].patients }}</td>
          <td class="num">{{ score(S21.arms[id].tc, 3) }} [{{ score(S21.arms[id].tc_lo, 3) }}, {{ score(S21.arms[id].tc_hi, 3) }}]</td>
          <td class="num">{{ days(S21.arms[id].dsn) }} [{{ days(S21.arms[id].dsn_lo) }}, {{ days(S21.arms[id].dsn_hi) }}]</td>
          <td class="num">{{ pct(S21.arms[id].viol, 1) }}</td>
          <td class="num">{{ id === 'LXn' ? '' : `${signed(m(id).point, 3)} [${signed(m(id).lo_adj, 3)}, ${signed(m(id).hi_adj, 3)}] · ${m(id).claim.startsWith('withheld') ? 'withheld' : m(id).claim}` }}</td>
        </tr>
      </tbody>
    </table>
    <div class="grid">
      <div><h3>What the contrasts mean</h3>adj = TC − F(DSN), F the frontier of tuned titration rules on the same episodes. Post hoc extended frontier (rules at κ 3 and 3.5 from training patients), because the pre-registered frontier's lowest point ({{ M.prereg_frontier_lowest_dsn }} days) was above LexTD3's toxicity: the pre-registered claims were withheld. Bonferroni m = 7; a call needs both the adjusted bootstrap and the seed-level interval.</div>
      <div><h3>Limits</h3>Adaptations, not reproductions (no official code for two of three papers). Tree search on patients 0 to {{ S21.cohort.tree_search_patients - 1 }} only, {{ M.mcts_simulations }} simulations per decision with {{ M.mcts_particles.toLocaleString('en-US') }} particles, against {{ M.maier_simulations[0].toLocaleString('en-US') }} to {{ M.maier_simulations[1].toLocaleString('en-US') }} published; on those patients LexTD3 had TC {{ score(S21.lxn_on_tree_subset.tc, 3) }} at {{ days(S21.lxn_on_tree_subset.dsn) }} days, the rule {{ score(S21.rule_on_tree_subset.tc, 3) }} at {{ days(S21.rule_on_tree_subset.dsn) }}. One simulator; planners know its structure.</div>
      <div><h3>Not comparable with S22</h3>Different test cohort (index 11 vs 12), an earlier model (LexTD3, not Bayesian LexTD3) and a different frontier. The S22 dense frontier later showed LexTD3 equivalent to tuned rules at matched toxicity.</div>
    </div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; color: var(--ink); }
th { text-align: left; font-size: 12px; font-weight: 700; color: var(--ink2); border-bottom: 2px solid var(--gray-light); padding: 4px 6px; }
td { padding: 4px 6px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
td.src { color: var(--ink2); }
tr.ours td:first-child { color: var(--red); font-weight: 700; }
.grid { display: grid; grid-template-columns: 1.2fr 1.2fr 1fr; gap: 26px; margin-top: 14px; font-size: 13.5px; line-height: 1.38; color: var(--ink2); }
h3 { font-size: 15px; font-weight: 700; color: var(--ink); margin: 0 0 3px; }
</style>
