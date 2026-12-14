<script setup lang="ts">
// Backup 7: the update rules as implemented: TD3Learner.update (oncorl.v2rl.learners; TD3n, BTD3, TD3c) and
// AncFirstLearner.update / _actor_step, arm 'lex' (LXn, BLX). The lexicographic lines are checked against the source by
// scripts/build-data.mjs (method.lex.learner_lines_verified). Constants from data/research.json.
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { METHOD } from '../../data'

const H = METHOD.td3
const L = METHOD.lex
const E = METHOD.env
const tex = (s: string) => katex.renderToString(s, { throwOnError: true, output: 'html', displayMode: true })
const STD = [
  tex(String.raw`\tilde a' = \mathrm{clip}\big(\mu_{\phi'}(o') + \mathrm{clip}(\epsilon, \pm ${H.noise_clip}),\,-1,\,1\big),\quad \epsilon \sim \mathcal N(0, ${H.policy_noise}^2)`),
  tex(String.raw`y = r^T - \lambda c + \gamma^{\Delta t/21}(1-d)\,\min_{i=1,2} Q_{\theta_i'}(o', \tilde a'),\qquad \mathcal L(\theta_i) = \mathbb E\big[(Q_{\theta_i}(o,a) - y)^2\big]`),
  tex(String.raw`\max_\phi\ \mathbb E\big[Q_{\theta_1}(o, \mu_\phi(o))\big]\ \text{every ${H.policy_delay} updates};\quad \lambda \leftarrow \mathrm{clip}\big(\lambda + ${H.dual_lr}\,(\overline{\mathrm{DSN}} - ${E.kappa_days})/${E.kappa_days},\, 0,\, 5\big)`),
]
const LEX = [
  tex(String.raw`y_T = r^T + \gamma(1-d)\,\min_{i} Q_{T,i}'(o', \tilde a'),\qquad y_C = c + \gamma(1-d)\,\max_{i} Q_{C,i}'(o', \tilde a')`),
  tex(String.raw`\hat P(o) = \mathrm{softplus}(\cdot),\quad \min\ \mathbb E\big[(\hat P(o_t) - C_{<t})^2\big],\quad C_{<t} = \textstyle\sum_{k<t} c_k\ \text{(true, training only)}`),
  tex(String.raw`g = \mathbb 1\big[\hat P(o) + \max_i Q_{C,i}(o, \mu_\phi(o)) > B/7\big],\qquad L(\phi) = \mathbb E\Big[g\,\tfrac{Q_{C,1}}{\sigma_C} - (1-g)\,\tfrac{Q_{T,1}}{\sigma_T}\Big]`),
  tex(String.raw`\sigma_X \leftarrow (1-\eta)\,\sigma_X + \eta\, \overline{|\partial Q_{X,1}/\partial a|},\quad \eta = ${L.lex_scale_rate};\qquad \theta' \leftarrow \tau\theta + (1-\tau)\theta',\ \tau = ${H.tau}`),
]
</script>

<template>
  <div class="bk">
    <div class="blk std">
      <h3>Standard TD3 with a Lagrangian reward <span>(noise-trained TD3, Bayesian TD3, clean-trained TD3)</span></h3>
      <div v-for="(e, i) in STD" :key="i" class="eq" v-html="e" />
    </div>
    <div class="blk lex">
      <h3>Lexicographic TD3 <span>(LexTD3, Bayesian LexTD3): two critic pairs, a past-toxicity estimator, a gated actor step</span></h3>
      <div v-for="(e, i) in LEX" :key="i" class="eq" v-html="e" />
    </div>
    <div class="notes">
      <div><b>Units.</b> c = severe days ÷ {{ E.cost_unit_days }} (weeks), so B/7 = {{ L.budget_days }}/7 weeks. γ = {{ E.gamma_per_cycle }}: finite horizon, undiscounted; (1 − d) masks the final transition.</div>
      <div><b>Inputs.</b> Critics see (o, a) with a the normalized <i>requested</i> dose; the protocol may still administer 0. The actor never sees the true state; P̂'s training target C<sub>&lt;t</sub> uses it.</div>
      <div><b>Why max for toxicity.</b> Clipped double-Q uses the min to avoid optimism about reward; for a cost, the pessimistic choice is the max of the twins (also used in the gate).</div>
    </div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; display: flex; flex-direction: column; gap: 8px; }
.blk { border-left: 5px solid var(--gray); padding-left: 14px; }
.blk.lex { border-color: var(--red); }
h3 { font-size: 16px; font-weight: 700; color: var(--ink); margin: 0; }
h3 span { font-weight: 400; color: var(--ink2); font-size: 13.5px; }
.lex h3 { color: var(--red-dark); }
.eq { font-size: 15.5px; color: var(--ink); }
.eq :deep(.katex-display) { margin: 3px 0; text-align: left; }
.eq :deep(.katex-display > .katex) { text-align: left; }
.notes { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 22px; font-size: 13px; line-height: 1.35; color: var(--ink2); margin-top: 2px; }
.notes b { color: var(--ink); }
</style>
