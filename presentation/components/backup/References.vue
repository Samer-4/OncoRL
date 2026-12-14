<script setup lang="ts">
// Backup 15: references. Clinical statistics verified against the PubMed / Europe PMC abstracts (2026-12-13); model
// and method references as cited in the repository (README, docs/research/external_benchmark_literature.md).
const GROUPS = [
  {
    h: 'Clinical context', items: [
      'Pathak R, Giri S, Aryal MR, Karmacharya P, Bhatt VR, Martin MG. Mortality, length of stay, and health care costs of febrile neutropenia-related hospitalizations among patients with breast cancer in the United States. <i>Support Care Cancer</i> 2015;23:615–617. doi:10.1007/s00520-014-2553-0. <b>Source of the 2.6% figure</b> (Nationwide Inpatient Sample, 2009–2011).',
      'Kuderer NM, Dale DC, Crawford J, Cosler LE, Lyman GH. Mortality, morbidity, and cost associated with febrile neutropenia in adult cancer patients. <i>Cancer</i> 2006;106:2258–2266. doi:10.1002/cncr.21847. (All cancers, 1995–2000: 9.5% in-hospital mortality; its 2.6% figure is for patients without major comorbidities, not breast cancer.)',
      'Smith TJ et al. Recommendations for the use of WBC growth factors: ASCO clinical practice guideline update. <i>J Clin Oncol</i> 2015;33:3199–3212. doi:10.1200/JCO.2015.62.3488. (G-CSF prophylaxis when febrile-neutropenia risk is about 20% or higher.)',
      'Lambertini M, Del Mastro L, Bellodi A, Pronzato P. The five "Ws" for bone pain due to the administration of granulocyte-colony stimulating factors. <i>Crit Rev Oncol Hematol</i> 2014;89:112–128. doi:10.1016/j.critrevonc.2013.08.006. (Bone pain: the most relevant G-CSF adverse event.)',
      'National Cancer Institute. Common Terminology Criteria for Adverse Events (CTCAE) v5.0. Grade 4 neutrophil count decreased: below 0.5 × 10⁹/L.',
    ],
  },
  {
    h: 'Simulator models', items: [
      'Ozawa K et al. 2007, <i>Cancer Sci</i> 98:1985–1992 (docetaxel PK and a neutrophil model).',
      'Friberg LE et al. 2002, <i>J Clin Oncol</i> 20:4713–4721 (semi-mechanistic neutrophil model).',
      'Hansson EK et al. 2010, <i>Cancer Chemother Pharmacol</i> 65:839–848.',
      'Kloft C et al. 2006, <i>Clin Cancer Res</i> 12:5481–5490 (as reprinted in Netterberg et al. 2017).',
      'Krishnan SM et al. 2021, <i>CPT Pharmacometrics Syst Pharmacol</i> 10:511–521 (lesion-level tumor model; AVADO docetaxel arm).',
    ],
  },
  {
    h: 'Methods', items: [
      'Fujimoto S, van Hoof H, Meger D. Addressing function approximation error in actor-critic methods (TD3). ICML 2018. arXiv:1802.09477.',
      'Maier C, Hartung N, Kloft C, Huisinga W, de Wiljes J. Reinforcement learning and Bayesian data assimilation for model-informed precision dosing in oncology. <i>CPT Pharmacometrics Syst Pharmacol</i> 2021;10:241–254.',
      'Kiram FME et al. Recurrent deep reinforcement learning for chemotherapy control under partial observability. arXiv:2605.02552 (2026).',
      'Eastman B, Przedborski M, Kohandel M. Reinforcement learning derived chemotherapeutic schedules for robust patient-specific therapy. <i>Sci Rep</i> 2021;11:17882.',
    ],
  },
]
</script>

<template>
  <div class="bk">
    <div v-for="g in GROUPS" :key="g.h" class="grp" :class="{ wide: g.h === 'Clinical context' }">
      <h3>{{ g.h }}</h3>
      <ol><li v-for="(it, i) in g.items" :key="i" v-html="it" /></ol>
    </div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; display: grid; grid-template-columns: 1fr 1fr; gap: 8px 30px; align-content: start; }
.grp.wide { grid-column: 1 / -1; }
h3 { font-size: 15px; font-weight: 700; color: var(--ink); margin: 0 0 3px; border-bottom: 3px solid var(--red); padding-bottom: 2px; }
ol { margin: 0; padding-left: 18px; }
li { font-size: 12.5px; line-height: 1.32; color: var(--ink2); margin-bottom: 3px; }
li :deep(b) { color: var(--ink); }
li :deep(i) { color: var(--ink); }
</style>
