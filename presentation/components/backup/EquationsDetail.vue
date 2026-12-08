<script setup lang="ts">
// Backup 7: the published model equations the simulator implements (docs/pharmacometric_v2.md §2;
// src/oncorl/pmx/pk.py, anc.py, tumor.py docstrings).
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { TRAIN } from '../../data'

const tex = (s: string) => katex.renderToString(s, { throwOnError: true, displayMode: true, output: 'html' })
const BLOCKS = [
  {
    h: 'Drug in the body (PK)', src: 'Ozawa 2007 · three compartments, 1-hour infusion R(t), solved exactly', cls: 'b-gold',
    eqs: [
      String.raw`\frac{dA_1}{dt} = R(t) - (k_{10}+k_{12}+k_{13})\,A_1 + k_{21}A_2 + k_{31}A_3`,
      String.raw`\frac{dA_2}{dt} = k_{12}A_1 - k_{21}A_2 \qquad \frac{dA_3}{dt} = k_{13}A_1 - k_{31}A_3 \qquad C = \frac{A_1}{V_1}`,
    ],
  },
  {
    h: 'Neutrophils (PD)', src: 'Friberg 2002 structure · four published parameter sets (Hansson 2010, Friberg 2002, Kloft 2006, Ozawa 2007)', cls: 'b-blue',
    eqs: [
      String.raw`\frac{d\,\mathrm{Prol}}{dt} = k_{tr}\,\mathrm{Prol}\,(1-\mathrm{Slope}\cdot C)\Big(\frac{\mathrm{Circ}_0}{\mathrm{Circ}}\Big)^{\gamma} - k_{tr}\,\mathrm{Prol}`,
      String.raw`\frac{d\,\mathrm{Tr}_i}{dt} = k_{tr}\,(\mathrm{Tr}_{i-1} - \mathrm{Tr}_i),\ \ i = 1,2,3 \qquad \frac{d\,\mathrm{Circ}}{dt} = k_{tr}\,\mathrm{Tr}_3 - k_{circ}\,\mathrm{Circ} \qquad k_{tr} = \frac{4}{\mathrm{MTT}}`,
    ],
  },
  {
    h: 'Tumor (PD)', src: 'Krishnan 2021 · per lesion j, drug exposure A from a separate kinetic state, resistance through e^(−λτ)', cls: 'b-red',
    eqs: [
      String.raw`\frac{dA}{dt} = -k_{KPD}\,A \quad (A \mathrel{+}= \mathrm{DOSE}\cdot\mathrm{BSA}\ \text{at each dose}) \qquad \frac{d\,\mathrm{LD}_j}{dt} = k_{grow}\,\mathrm{LD}_j - k_{drug}\,A\,e^{-\lambda\tau}\,\mathrm{LD}_j`,
    ],
  },
]
const html = BLOCKS.map(b => ({ ...b, eqs: b.eqs.map(tex) }))
</script>

<template>
  <div class="b7">
    <div v-for="b in html" :key="b.h" class="blk" :class="b.cls">
      <div class="h"><b>{{ b.h }}</b><span>{{ b.src }}</span></div>
      <div v-for="(e, i) in b.eqs" :key="i" class="eq" v-html="e" />
    </div>
    <div class="foot">
      <div><b>Outcomes.</b> Tumor control = −ln(lesion size on day {{ TRAIN.horizon_days }} / day 0), from the true sum of lesion diameters. Severe-neutropenia days = time with true neutrophils below 0.5 × 10⁹/L.</div>
      <div><b>Assumptions.</b> Hansson 2010 fixes the circulating half-life (k<sub>circ</sub> ≠ k<sub>tr</sub>); Ozawa 2007 adds a dexamethasone input to Circ. One dose record drives both published pathways, which were never validated together. Numerically verified, not clinically validated.</div>
    </div>
  </div>
</template>

<style scoped>
.b7 { position: absolute; inset: 0 56px; color: var(--ink2); }
.blk { border-left: 5px solid var(--gray-light); padding: 2px 0 2px 18px; margin-bottom: 14px; }
.blk.b-gold { border-color: var(--gold); }
.blk.b-blue { border-color: var(--blue); }
.blk.b-red { border-color: var(--red); }
.h { display: flex; align-items: baseline; gap: 14px; }
.h b { font-size: 19px; color: var(--ink); }
.h span { font-size: 14px; }
.eq { color: var(--ink); font-size: 17px; }
.eq :deep(.katex-display) { margin: 4px 0; text-align: left; }
.eq :deep(.katex-display > .katex) { text-align: left; }
.foot { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; font-size: 14.5px; line-height: 1.4; margin-top: 4px; }
.foot b { color: var(--ink); }
</style>
