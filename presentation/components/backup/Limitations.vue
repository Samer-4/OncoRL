<script setup lang="ts">
// Backup 5: limitations and future work (docs/research/bayes_lex_report.md §0, §7, §10-11).
import { S22, days, score } from '../../data'
const c1 = S22.prediction_error.find((r: any) => r.subset === 'course 1')
const c2 = S22.prediction_error.find((r: any) => r.subset === 'course 2')
</script>

<template>
  <div class="b5">
    <div class="col">
      <h3>Limitations</h3>
      <ul>
        <li><b>Simulation only.</b> Synthetic patients; no clinical validation of the models or the policies.</li>
        <li><b>Lower absolute tumor control</b> than the optimized rule ({{ score(S22.arms.BLX.tc) }} vs {{ score(S22.arms.RULE.tc) }}).</li>
        <li><b>Bayesian benefit unproven:</b> superiority at matched toxicity over LexTD3 and over the optimized rule was not established.</li>
        <li><b>Simulator assumptions:</b> published models combined in a way never validated together; the belief's prior comes from the same population model as the test patients, which favors the Bayesian arms.</li>
        <li><b>Particle-filter prior:</b> 250 prior patients, no rejuvenation, so the posterior collapses onto a few prior patients; first-course nadir error is at prior level (RMSE {{ c1.rmse_ln_nadir.toFixed(2) }} in log units, {{ c2.rmse_ln_nadir.toFixed(2) }} by course 2).</li>
        <li><b>Single-agent treatment:</b> docetaxel dose only; no alternative drugs, no G-CSF strategy.</li>
        <li><b>Severe-neutropenia days are a proxy.</b> No demonstrated reduction in infection, hospitalization or mortality.</li>
        <li><b>Five training seeds</b> give wide seed-level intervals; the 10-day budget is a research choice.</li>
      </ul>
    </div>
    <div class="col">
      <h3>Future directions</h3>
      <ul class="fut">
        <li><b>Improve tumor control</b> while keeping the toxicity reduction.</li>
        <li><b>Better Bayesian estimation</b> and generalization beyond the prior population.</li>
        <li><b>Alternative treatments and supportive care,</b> such as G-CSF, in the decision space.</li>
        <li><b>Validate</b> the physiological models and the policies against real-world evidence.</li>
      </ul>
      <div class="disc">OncoRL is a research contribution, not a clinical product. It cannot guarantee patient safety and is not for treatment decisions.</div>
    </div>
  </div>
</template>

<style scoped>
.b5 { position: absolute; inset: 0 56px; display: grid; grid-template-columns: 1.35fr 1fr; gap: 48px; color: var(--ink); }
h3 { font-size: 21px; font-weight: 700; margin-bottom: 8px; color: var(--ink); }
ul { margin: 0; padding-left: 20px; font-size: 15.5px; line-height: 1.3; }
li { margin-bottom: 6px; }
li::marker { color: var(--red); }
.fut li::marker { color: var(--gold); }
.disc { margin-top: 24px; font-size: 16px; line-height: 1.4; border-left: 4px solid var(--red); padding-left: 12px; color: var(--ink); }
</style>
