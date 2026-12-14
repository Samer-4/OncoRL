<script setup lang="ts">
// Backup 6: the particle filter as implemented (extbench/mcts.py ParticleBelief; bayeslex/belief.py DedupBelief and
// BeliefTracker). Constants from data/research.json method.filter; prediction error from s22.prediction_error.
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { METHOD, S22, int } from '../../data'

const F = METHOD.filter
const tex = (s: string) => katex.renderToString(s, { throwOnError: true, output: 'html', displayMode: true })
const pe = (c: string) => S22.prediction_error.find((r: any) => r.subset === c).rmse_ln_nadir.toFixed(2)
const BLOCKS = [
  { h: 'Prior', t: `M = ${int(F.particles)} particles: training patients ${F.prior_range[0]} to ${F.prior_range[1]} × 4 neutrophil models, each with its full simulator state and parameter vector θᵢ. In about a quarter of training episodes the patient is in the prior: its four particles start at weight 0 (leave-one-out). Evaluation patients are never in the prior.`,
    eq: tex(String.raw`w_i^{(0)} \propto \exp\!\Big(-\tfrac12\big(\tfrac{\ln y_0 - \ln \mathrm{ANC}_{0,i}}{\sigma_A}\big)^2\Big)`) },
  { h: 'Propagate', t: 'Between visits each particle is advanced by the bit-identical simulator replica under the dose actually administered, stopping at every measured lab and observed scan. Copies created by resampling share their state, so each distinct particle is propagated once (exact).',
    eq: tex(String.raw`x_i(t^+) = f\big(x_i(t),\, d_{\text{executed}};\, \theta_i\big)`) },
  { h: 'Reweight', t: `Log-normal likelihood of every measured ANC (σ_A = ${F.sig_anc}) and of every observed scan, relative to the observed baseline (σ_S = ${F.sig_scan}).`,
    eq: tex(String.raw`\ln w_i \mathrel{+}= -\tfrac12\Big(\tfrac{\ln y - \ln \hat y_i}{\sigma_A}\Big)^2 \;-\; \tfrac12\Big(\tfrac{\ln (s/s_0) - \ln \hat r_i}{\sigma_S}\Big)^2`) },
  { h: 'Resample', t: `Multinomial resampling when the effective sample size falls below M/2 (= ${int(F.particles * F.resample_ess_frac)}); weights reset to uniform. No rejuvenation, so the posterior concentrates on few prior patients: about ${F.distinct_final} distinct particles by the end of an episode.`,
    eq: tex(String.raw`\mathrm{ESS} = 1 \big/ \textstyle\sum_i \tilde w_i^2 < M/2 \;\Rightarrow\; \text{resample}`) },
]
</script>

<template>
  <div class="bk">
    <div v-for="b in BLOCKS" :key="b.h" class="blk">
      <h3>{{ b.h }}</h3>
      <div class="eq" v-html="b.eq" />
      <div class="t">{{ b.t }}</div>
    </div>
    <div class="foot">
      <div><b>Features</b> are posterior expectations over distinct particles, e.g. the next-course nadir at a reference dose d ∈ {{ '{' }}{{ F.ref_doses.join(', ') }}{{ '}' }}: copy each particle, give d, simulate one interval, record its minimum ANC. The agent's pending action is never an input.</div>
      <div><b>Accuracy (S22 test, executed doses):</b> RMSE of ln nadir {{ pe('course 1') }} in course 1 (prior level), {{ pe('course 2') }} in course 2, {{ pe('course 8') }} by course 8. <b>Causality tests:</b> refuses future measurements; never calls patient-specific constructors.</div>
    </div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; display: grid; grid-template-columns: 1fr 1fr; gap: 10px 32px; align-content: start; }
.blk { border-left: 4px solid var(--red); padding-left: 12px; }
h3 { font-size: 17px; font-weight: 700; color: var(--ink); margin: 0; }
.eq { font-size: 15px; color: var(--ink); }
.eq :deep(.katex-display) { margin: 4px 0; text-align: left; }
.eq :deep(.katex-display > .katex) { text-align: left; }
.t { font-size: 13.5px; line-height: 1.35; color: var(--ink2); }
.foot { grid-column: 1 / -1; display: grid; grid-template-columns: 1fr 1fr; gap: 32px; font-size: 13.5px; line-height: 1.35; color: var(--ink2); margin-top: 4px; }
.foot b { color: var(--ink); }
</style>
