// Verifies data/research.json against the frozen research files and the numbers quoted in the speaker notes and
// guides.   node scripts/verify-data.mjs   (npm run verify:data)
//
//   1. every source recorded in research.json still has the recorded SHA-256 (no drift since the build);
//   2. headline values re-derived independently from the raw CSV text equal research.json;
//   3. each number the presenter says (slides.md notes, PRESENTER_GUIDE.md, DEMO_GUIDE.md) appears in the form
//      computed from the data;
//   4. no em dash in any user-facing file.
import { createHash } from 'node:crypto'
import { readFileSync, readdirSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url))
const DECK = join(HERE, '..')
const ROOT = join(DECK, '..')
const D = JSON.parse(readFileSync(join(DECK, 'data', 'research.json'), 'utf8'))
let failures = 0
const check = (name, ok, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`); if (!ok) failures++ }

// 1. source hashes
for (const [key, s] of Object.entries(D.sources)) {
  const sha = createHash('sha256').update(readFileSync(join(ROOT, s.path))).digest('hex')
  check(`source unchanged: ${key}`, sha === s.sha256, sha === s.sha256 ? '' : s.path)
}

// 2. independent re-derivation from raw CSV lines (simple split; these S22 files have no quoted fields)
const rows = (rel) => {
  const [head, ...body] = readFileSync(join(ROOT, rel), 'utf8').trim().split('\n')
  const h = head.split(',')
  return body.map(l => Object.fromEntries(l.split(',').map((v, i) => [h[i], v])))
}
const R22 = 'results/studies/bayes_lex/report'
const arms = Object.fromEntries(rows(`${R22}/arms_test_medium.csv`).map(r => [r.arm, r]))
const sub = rows(`${R22}/subgroups_test_medium.csv`)
const sens = id => sub.find(r => r.subgroup === 'sensitive' && r.arm === id)
const eq = (a, b) => Math.abs(Number(a) - Number(b)) < 1e-12
check('S22 BLX severe days', eq(arms.BLX.dsn, D.s22.arms.BLX.dsn))
check('S22 rule severe days', eq(arms.RULE.dsn, D.s22.arms.RULE.dsn))
check('S22 BLX tumor control', eq(arms.BLX.tc, D.s22.arms.BLX.tc))
check('S22 rule tumor control', eq(arms.RULE.tc, D.s22.arms.RULE.tc))
check('S22 reduction 1 - BLX/rule', eq(1 - Number(arms.BLX.dsn) / Number(arms.RULE.dsn), D.s22.derived.dsn_reduction_blx_vs_rule))
check('S22 sensitive over budget, BLX', eq(sens('BLX').viol_share, D.s22.subgroups.sensitive.arms.BLX.viol))
check('S22 sensitive over budget, rule', eq(sens('RULE').viol_share, D.s22.subgroups.sensitive.arms.RULE.viol))
check('S22 sensitive subgroup size', Number(sens('BLX').n_rows) === D.s22.subgroups.sensitive.n)
const conf = rows(`${R22}/contrasts_test_medium.csv`).filter(r => r.family === 'confirmatory' && r.metric === 'adj')
check('S22 confirmatory contrasts: none established', conf.length === 4 && conf.every(r => r.decision === 'inconclusive') && D.s22.confirmatory_established === 0)
const sec = rows(`${R22}/contrasts_test_medium.csv`).filter(r => r.metric === 'adj' && ['BLX-TD3n', 'LXn-TD3n'].includes(r.contrast))
check('S22 secondary: BLX and LXn superior to noise-trained TD3', sec.length === 2 && sec.every(r => r.decision === 'superior'))

// 2b. the P02 treatment course (slide 9), re-read from the demo's own gzipped episode cache
const man = JSON.parse(readFileSync(join(ROOT, 'showcase/data/manifest.json'), 'utf8'))
for (const pol of ['blx', 'rule_opt']) {
  const entry = man.policies[pol].shards['hansson_2010|medium']
  const shard = JSON.parse(gunzipSync(readFileSync(join(ROOT, 'showcase/data', entry.file))).toString('utf8'))
  const ep = shard.episodes[`P02|hansson_2010|medium|${pol}|${man.policies[pol].seeded ? '0' : '-'}`]
  const t = D.demo.trajectories[pol]
  check(`P02 ${pol}: doses equal the demo cache`, ep.visits.length === t.visits.length && ep.visits.every((v, i) => v.day === t.visits[i].day && eq(v.dose, t.visits[i].dose)))
  check(`P02 ${pol}: severe days and tumor change equal the demo cache`, eq(ep.outcome.dsn_days, t.dsn_days) && eq(ep.outcome.pct_change_d189, t.pct_change_d189))
  check(`P02 ${pol}: daily neutrophil and tumor samples equal the 6-hourly cache`, t.anc.every((x, d) => eq(x, ep.anc_true[4 * d])) && t.tumour_rel.every((x, d) => eq(x, ep.sld_true[4 * d] / ep.sld_true[0])))
}
// 2c. patient counts: unique training patients (cohort ledger) and the Bayesian prior (architecture document)
const ledger = readFileSync(join(ROOT, 'src/oncorl/v2rl/cohorts.py'), 'utf8')
check('training patients equal the cohort ledger (index 0, "train")', new RegExp(`_e\\(0, "train", ${D.training.training_patients}, "${D.training.training_patients}"`).test(ledger))
const archDoc = readFileSync(join(ROOT, 'docs/research/bayes_lex_architecture.md'), 'utf8')
check('prior = 250 training patients x 4 models = 1000 particles (architecture document)', archDoc.includes(`M = ${D.training.prior_particles} particles: training patients ${D.training.prior_patient_range[0]}–${D.training.prior_patient_range[1]} × the four ANC models`) && D.training.prior_patients * D.training.anc_models === D.training.prior_particles)
check('S22 test cohort: 200 new patients x 4 models', D.s22.cohort.patients === 200 && D.s22.cohort.configurations === 800)

// 3. spoken numbers
const pct0 = x => `${Math.round(100 * x)}%`
const ex = D.demo.belief_example
const v = d => ex.visits.find(q => Math.abs(q.day - d) < 1e-9)
const P02 = D.demo.outcomes.P02
const P09 = D.demo.outcomes.P09
const spoken = {
  'toxicity reduction': pct0(D.s22.derived.dsn_reduction_blx_vs_rule),
  'BLX severe days': D.s22.arms.BLX.dsn.toFixed(2),
  'rule severe days': D.s22.arms.RULE.dsn.toFixed(2),
  'BLX tumor control': D.s22.arms.BLX.tc.toFixed(2),
  'rule tumor control': D.s22.arms.RULE.tc.toFixed(2),
  'sensitive over budget, rule': pct0(D.s22.subgroups.sensitive.arms.RULE.viol),
  'sensitive over budget, BLX': pct0(D.s22.subgroups.sensitive.arms.BLX.viol),
  'sensitive cases': String(D.s22.subgroups.sensitive.n),
  'test patients': `${D.s22.cohort.patients} virtual patients`,
  'P02 day-0 estimate': pct0(v(0).p_tolerant),
  'P02 day-21 estimate': pct0(v(21).p_tolerant),
  'P02 day-0 dose': `${Math.round(v(0).dose)}`,
  'P02 day-21 dose': `${Math.round(v(21).dose)}`,
  'P02 reference severe days': `${D.demo.patients.P02.ref_dsn_days} severe days`,
  'episodes per run': '3,000',
  'unique training patients': `${D.training.training_patients.toLocaleString('en-US')} unique virtual training patients`,
  'patient-model combinations': `${D.training.training_configurations.toLocaleString('en-US')} patient-model combinations`,
  'prior patients': `${D.training.prior_patients} training patients`,
  'P02 BLX course': `${D.demo.trajectories.blx.dsn_days} severe days`,
  'P02 rule course': `${D.demo.trajectories.rule_opt.dsn_days} severe days`,
  'P02 BLX shrinkage (slide 9)': `${100 - Math.round(100 + D.demo.trajectories.blx.pct_change_d189)}%`,
  'P02 rule shrinkage (slide 9)': `${100 - Math.round(100 + D.demo.trajectories.rule_opt.pct_change_d189)}%`,
}
const docs = {
  'slides.md': readFileSync(join(DECK, 'slides.md'), 'utf8'),
  'PRESENTER_GUIDE.md': readFileSync(join(DECK, 'PRESENTER_GUIDE.md'), 'utf8'),
}
for (const [doc, text] of Object.entries(docs))
  for (const [what, s] of Object.entries(spoken)) check(`${doc} quotes ${what} as "${s}"`, text.includes(s))

const demoGuide = readFileSync(join(DECK, 'DEMO_GUIDE.md'), 'utf8')
// the demo shows round(100 x relative size) and the change from 100 (showcase/static_src/js/explorer.js sizeText)
const shrink = o => `${100 - Math.round(100 + o.pct_change_d189)}%`
const grow = o => `${Math.round(100 + o.pct_change_d189) - 100}%`
const demoClaims = {
  'P02 BLX shrinkage': shrink(P02.blx), 'P02 LexTD3 shrinkage': shrink(P02.lxn), 'P02 rule shrinkage': shrink(P02.rule_opt),
  'P02 BLX severe days': `${P02.blx.dsn_days}`, 'P02 rule severe days': `${P02.rule_opt.dsn_days}`,
  'P09 BLX growth': grow(P09.blx), 'P09 LexTD3 growth': grow(P09.lxn), 'P09 rule growth': grow(P09.rule_opt),
  'P09 BLX severe days': `${P09.blx.dsn_days}`, 'P09 LexTD3 severe days': `${P09.lxn.dsn_days}`, 'P09 rule severe days': `${P09.rule_opt.dsn_days}`,
  'default patient': D.demo.defaults.patient,
}
for (const [what, s] of Object.entries(demoClaims)) check(`DEMO_GUIDE.md quotes ${what} as "${s}"`, demoGuide.includes(s))
check('P09 is low response and susceptible under every model', D.demo.patients.P09.tumour_response === 'low' && D.demo.patients.P09.sensitive_all_models)

// 4. no em dash in user-facing files
const files = ['slides.md', 'README.md', 'PRESENTER_GUIDE.md', 'DEMO_GUIDE.md',
  ...readdirSync(join(DECK, 'components')).filter(f => f.endsWith('.vue')).map(f => `components/${f}`),
  ...readdirSync(join(DECK, 'components', 'shared')).map(f => `components/shared/${f}`),
  ...readdirSync(join(DECK, 'components', 'backup')).map(f => `components/backup/${f}`),
  'layouts/stage.vue']
const dashed = files.filter(f => readFileSync(join(DECK, f), 'utf8').includes('—'))
check('no em dash in user-facing files', dashed.length === 0, dashed.join(', '))

console.log(failures ? `\n${failures} check(s) failed` : '\nall data checks passed')
process.exit(failures ? 1 : 0)
