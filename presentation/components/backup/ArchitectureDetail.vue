<script setup lang="ts">
// Backup 1: the actual S22 architecture (docs/research/bayes_lex_architecture.md; learner in
// src/oncorl/v2rl/contrib/anc_first/learner.py, belief in src/oncorl/v2rl/contrib/bayeslex/).
import { TRAIN, int } from '../../data'
</script>

<template>
  <div class="b1">
    <div class="lane-k">At every visit (deployed policy)</div>
    <div class="row r1">
      <div class="box env"><b>Simulated patient</b><span>DosingEnv, unmodified</span></div>
      <div class="arr">→</div>
      <div class="col2">
        <div class="box"><b>{{ TRAIN.base_features }} measured features</b><span>labs, scans, dosing record, flags</span></div>
        <div class="box bel"><b>Belief tracker</b><span>particle filter over a population prior of {{ int(TRAIN.prior_particles) }} particles; uses only measurements and executed doses up to this visit</span></div>
      </div>
      <div class="arr">→</div>
      <div class="box"><b>{{ TRAIN.policy_inputs }} inputs</b><span>{{ TRAIN.base_features }} + {{ TRAIN.belief_features }} belief features</span></div>
      <div class="arr">→</div>
      <div class="box red"><b>TD3 actor</b><span>MLP [256, 256], deterministic, continuous dose request</span></div>
      <div class="arr">→</div>
      <div class="box gold"><b>Protocol hold</b><span>measured ANC &lt; {{ TRAIN.hold_threshold_anc }}: dose withheld, re-check in {{ TRAIN.recheck_days }} days; request &lt; {{ TRAIN.min_dose }} mg/m² counts as a hold</span></div>
    </div>

    <div class="lane-k k2">Only while training the actor</div>
    <div class="row r2">
      <div class="box"><b>Twin tumor critics</b><span>Q<sub>T1</sub>, Q<sub>T2</sub>; clipped double-Q (min) target; tumor reward from the true lesion size</span></div>
      <div class="box"><b>Twin toxicity critics</b><span>Q<sub>C1</sub>, Q<sub>C2</sub>; max-of-twins target; predict future severe-neutropenia days from the true 6-hourly ANC</span></div>
      <div class="box"><b>Past-toxicity estimator P̂</b><span>severe days accrued so far, estimated from the measured history</span></div>
      <div class="box red gate"><b>Lexicographic actor update</b><span>if P̂ + max<sub>i</sub> Q<sub>Ci</sub> &gt; B = 10 days: descend Q<sub>C1</sub>; otherwise ascend Q<sub>T1</sub>. Never both in one state.</span></div>
    </div>

    <div class="grid3">
      <div><h3>16 belief features</h3>
        Next-course nadir and severe days at 25, 50, 75 and 100 mg/m² (8); sd of log nadir at 100 mg/m²; sensitivity mean and sd;
        P(tolerates 100 mg/m² within 10 days); expected tumor response; accrued and remaining budget; effective number of distinct particles.</div>
      <div><h3>Particle filter</h3>
        Prior: training patients 500 to 749 × 4 neutrophil models. Propagation under executed doses by an exact replica of the simulator;
        log-normal likelihoods (sd 0.20 on ln ANC, 0.205 on ln lesion size); multinomial resampling when ESS &lt; M/2; no rejuvenation; leave-one-out prior in training.</div>
      <div><h3>Training</h3>
        {{ int(TRAIN.episodes_per_run) }} episodes × {{ TRAIN.seeds }} seeds; noise mixture over four levels; learning rate 3e-4; τ 0.005; batch 256; buffer 200k.
        Rewards use true simulator state, a privileged training signal the actor never sees. The Bayesian arms use extra model access (simulator replica and population prior).</div>
    </div>
  </div>
</template>

<style scoped>
.b1 { position: absolute; inset: 0 56px; font-size: 14px; color: var(--ink2); }
.lane-k { font-size: 13px; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--red); margin-bottom: 8px; }
.k2 { margin-top: 18px; color: var(--ink2); }
.row { display: flex; align-items: center; gap: 8px; }
.col2 { display: flex; flex-direction: column; gap: 8px; width: 250px; }
.box { border: 2px solid var(--gray-light); border-radius: 12px; padding: 8px 11px; background: #fff; display: flex; flex-direction: column; gap: 3px; line-height: 1.3; }
.box b { font-size: 16px; color: var(--ink); }
.r1 > .box { width: 170px; }
.r1 > .box.env { width: 120px; }
.r1 > .box.gold { width: 210px; }
.box.bel { border-color: var(--red); background: var(--red-light); }
.box.red { border-color: var(--red); }
.box.gold { border-color: var(--gold); background: var(--gold-light); }
.arr { font-size: 22px; color: var(--ink2); }
.r2 { border: 2px dashed var(--gray); border-radius: 14px; padding: 10px; align-items: stretch; }
.r2 .box { flex: 1; }
.r2 .gate { flex: 1.3; }
.grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 22px; margin-top: 16px; line-height: 1.38; }
.grid3 h3 { font-size: 16px; margin-bottom: 4px; color: var(--ink); }
</style>
