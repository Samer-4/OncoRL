<script setup lang="ts">
// Backup 2: the pharmacological simulator (docs/guides/architecture.md §3-4, configs/v2rl/pilot.yaml).
import { TRAIN, int } from '../../data'
</script>

<template>
  <div class="b2">
    <div class="flow">
      <div class="box"><b>Synthetic patient</b><span>seeded draw with published between-patient and between-course variability</span></div>
      <div class="arr">→</div>
      <div class="box gold"><b>Pharmacokinetics</b><span>Ozawa 2007 three-compartment plasma model, 1-hour infusion, solved exactly</span></div>
      <div class="arr">→</div>
      <div class="box blue"><b>Neutrophils (ANC)</b><span>Friberg-type model: proliferating cells, three transit compartments, circulation, feedback. Four published parameter sets: Hansson 2010, Friberg 2002, Kloft 2006, Ozawa 2007</span></div>
    </div>
    <div class="flow f2">
      <div class="box ghost"></div>
      <div class="arr">↘</div>
      <div class="box red"><b>Tumor</b><span>Krishnan 2021 lesion-level growth inhibition, driven by a separate exposure state, with a resistance term that weakens later courses</span></div>
      <div class="note">The same dose record drives both pathways. Combining these published models is a research assumption: they were never validated together.</div>
    </div>
    <div class="grid">
      <div><h3>Treatment protocol</h3>
        Single-agent docetaxel. A dose decision every {{ TRAIN.course_days }} days, before day 168; outcome on day {{ TRAIN.horizon_days }}.
        Dose withheld if the measured pre-dose ANC is below {{ TRAIN.hold_threshold_anc }} × 10⁹/L, then a re-check after {{ TRAIN.recheck_days }} days.</div>
      <div><h3>What a policy observes</h3>
        Blood counts at each visit and on days 7 and 14 of a course; scans on days 0, 63, 126 and 189; its own dosing record. Medium noise: labs log-sd 0.20, scans 0.205, 10% of interim labs and 5% of scans missing.</div>
      <div><h3>Outcomes</h3>
        <b>Tumor control</b> = −ln(lesion size day 189 / day 0), from the true sum of lesion diameters.
        <b>Severe-neutropenia days</b> = days with true ANC &lt; 0.5 × 10⁹/L (6-hour resolution). Research budget: 10 days.</div>
      <div><h3>Scale</h3>
        {{ int(TRAIN.training_patients) }} synthetic training patients × {{ TRAIN.anc_models }} neutrophil models; {{ int(TRAIN.episodes_per_run) }} episodes per training run. Separate validation and test cohorts; the final test cohort was evaluated once.</div>
      <div class="warn"><h3>Validity</h3>
        Numerically verified against an independent solver, which is not clinical validation. Not modeled: G-CSF, fever and infection, hospitalization, survival, new lesions, non-blood toxicity.</div>
    </div>
  </div>
</template>

<style scoped>
.b2 { position: absolute; inset: 0 56px; font-size: 15px; color: var(--ink2); }
.flow { display: flex; align-items: stretch; gap: 10px; }
.f2 { margin-top: 10px; align-items: center; }
.box { border: 2px solid var(--gray-light); border-radius: 12px; padding: 10px 13px; display: flex; flex-direction: column; gap: 4px; width: 330px; line-height: 1.32; background: #fff; }
.box b { font-size: 17px; color: var(--ink); }
.box.gold { border-color: var(--gold); background: var(--gold-light); }
.box.blue { border-color: #9DBBDA; background: var(--blue-light); width: 420px; }
.box.red { border-color: var(--red); background: var(--red-light); }
.box.ghost { visibility: hidden; }
.arr { font-size: 24px; align-self: center; color: var(--ink2); }
.note { font-size: 15px; color: var(--ink); border-left: 4px solid var(--red); padding-left: 12px; width: 400px; }
.grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px 22px; margin-top: 18px; line-height: 1.38; }
.grid h3 { font-size: 16px; margin-bottom: 3px; color: var(--ink); }
.grid b { color: var(--ink); }
.warn h3 { color: var(--red-dark); }
</style>
