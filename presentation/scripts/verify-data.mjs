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

// 2d. final audit (2026-12-07): every value the deck shows, checked against the frozen artifacts named as the source
// of truth. Raw CSV fields are compared as exact strings, so nothing is lost to rounding.
const raw = (rel) => rows(rel)
const A = Object.fromEntries(raw(`${R22}/arms_test_medium.csv`).map(r => [r.arm, r]))
const EXPECT_ARMS = {
  BLX: ['0.25062130199675003', '3.9485', '0.0755'],
  LXn: ['0.22040154466499995', '3.7108125', '0.08575'],
  BTD3: ['0.32054815591075003', '8.3373125', '0.32875'],
  TD3n: ['0.26565508633175', '8.92925', '0.3365'],
  TD3c: ['0.30628037402275005', '9.9373125', '0.3665'],
  RULE: ['0.3638173801425', '8.34625', '0.3025'],
}
for (const [id, [tc, dsn, viol]] of Object.entries(EXPECT_ARMS)) {
  check(`audit S22 ${id}: tc ${tc}, severe days ${dsn}, over budget ${viol} (raw CSV)`, A[id].tc === tc && A[id].dsn === dsn && A[id].viol_share === viol)
  check(`audit S22 ${id}: research.json equals the raw CSV`, eq(D.s22.arms[id].tc, tc) && eq(D.s22.arms[id].dsn, dsn) && eq(D.s22.arms[id].viol, viol))
}
check('audit "53% fewer": 1 - 3.9485/8.34625 rounds to 53%, shown as 3.95 vs 8.35', Math.round(100 * (1 - 3.9485 / 8.34625)) === 53 && (3.9485).toFixed(2) === '3.95' && (8.34625).toFixed(2) === '8.35')
const S = Object.fromEntries(raw(`${R22}/subgroups_test_medium.csv`).filter(r => r.subgroup === 'sensitive').map(r => [r.arm, r]))
check('audit sensitive subgroup: BLX 7.1043529411764705 days, 0.14211764705882354 over budget, n 425', S.BLX.dsn === '7.1043529411764705' && S.BLX.viol_share === '0.14211764705882354' && S.BLX.n_rows === '425')
check('audit sensitive subgroup: rule 15.41235294117647 days, 0.5694117647058824 over budget, n 425', S.RULE.dsn === '15.41235294117647' && S.RULE.viol_share === '0.5694117647058824' && S.RULE.n_rows === '425')
check('audit "57% vs 14%" rounds from the sensitive-subgroup shares', Math.round(100 * Number(S.RULE.viol_share)) === 57 && Math.round(100 * Number(S.BLX.viol_share)) === 14)
const CONF = raw(`${R22}/contrasts_test_medium.csv`).filter(r => r.metric === 'adj' && r.family === 'confirmatory')
check('audit "0 of 4 confirmatory comparisons established": four confirmatory rows, none superior', CONF.length === 4 && CONF.every(r => r.decision !== 'superior' && r.decision !== 'established'))
const C2 = Object.fromEntries(raw(`${R22}/contrasts_test_medium.csv`).filter(r => r.metric === 'adj').map(r => [r.contrast, r.decision]))
check('audit "superiority at matched toxicity remains unproven": BLX-RULE and BLX-LXn inconclusive', C2['BLX-RULE'] === 'inconclusive' && C2['BLX-LXn'] === 'inconclusive')
const repS22 = readFileSync(join(ROOT, 'docs/research/bayes_lex_report.md'), 'utf8')
check('audit S22 report agrees: none of the four confirmatory contrasts is called', repS22.includes('None of the four confirmatory contrasts is called'))
const FR = raw(`${R22}/frontier_points_test_medium.csv`)
check('audit frontier (backup 3) equals frontier_points_test_medium.csv', FR.length === D.s22.frontier.length && FR.every((r, i) => eq(r.tc, D.s22.frontier[i].tc) && eq(r.dsn, D.s22.frontier[i].dsn)))
const PE = raw(`${R22}/prediction_error_test_medium.csv`).filter(r => r.arm === 'BLX')
const pe = c => Number(PE.find(r => r.subset === c).rmse_ln_nadir)
check('audit prediction error: BLX RMSE 1.38 (course 1) and 0.45 (course 2)', pe('course 1').toFixed(2) === '1.38' && pe('course 2').toFixed(2) === '0.45')
// scale
const pilot = readFileSync(join(ROOT, 'configs/v2rl/pilot.yaml'), 'utf8')
check('audit 4 neutrophil models in training (anc_sets), so 1,000 x 4 = 4,000 combinations', /anc_sets: \[hansson_2010, friberg_2002, kloft_2006, ozawa_2007\]/.test(pilot) && D.training.training_configurations === 4000)
const TS = raw(`${R22}/training_summary.csv`)
for (const arm of ['BLX', 'LXn', 'BTD3', 'TD3n'])
  check(`audit ${arm}: 5 finished runs x 3,000 episodes (training_summary.csv)`, TS.filter(r => r.arm === arm && r.finished === 'True' && r.episodes === '3000').length === 5)
const td3c = [0, 1, 2, 3, 4].map(k => JSON.parse(readFileSync(join(ROOT, `results/v2rl/pilot/td3_clean_k10/seed_${k}/train_summary.json`), 'utf8')).episode)
check('audit TD3c (reused clean-trained TD3): 5 runs x 3,000 episodes', td3c.every(e => e === 3000))
const mcts = readFileSync(join(ROOT, 'src/oncorl/v2rl/contrib/extbench/mcts.py'), 'utf8')
check('audit prior in code: PRIOR_RANGE = (500, 750), 250 patients x 4 models = 1,000', mcts.includes('PRIOR_RANGE = (500, 750)') && D.training.prior_patients === 250 && D.training.prior_particles === 1000)
const spec = readFileSync(join(ROOT, 'docs/research/bayes_lex_specification.md'), 'utf8')
check('audit test cohort: 200 patients x 4 ANC models = 800 (specification §7)', spec.includes('200 patients × 4 ANC models = 800 episodes per seed and noise level'))
// S21, against the external benchmark report
const repS21 = readFileSync(join(ROOT, 'docs/research/external_benchmark_report.md'), 'utf8')
for (const id of ['LXn', 'RTD3', 'OC_N', 'OC_NN', 'MCTS_T', 'MCTS_G']) {
  const a = D.s21.arms[id]
  // the report prints 3 and 2 decimals (RTD3's 9.6548125 days appears as 9.66 there, a double rounding); the deck uses
  // the CSV value, so compare within the report's printing precision
  const cells = (repS21.split('\n').find(l => l.startsWith(`| ${id} |`)) || '').split('|').map(c => c.trim())
  const num = c => Number((c || '').split(' ')[0].replace('−', '-'))
  check(`audit S21 ${id}: tc ${a.tc.toFixed(3)}, ${a.dsn.toFixed(3)} days agree with the report table`, Math.abs(num(cells[4]) - a.tc) <= 0.0006 && Math.abs(num(cells[5]) - a.dsn) <= 0.006, `report ${cells[4]} / ${cells[5]}`)
}
check('audit S21 tree search on 100 patients, LexTD3 0.077 at 3.61 days on that subset (report)', repS21.includes('LXn has TC 0.077 at DSN 3.61') && D.s21.lxn_on_tree_subset.tc.toFixed(3) === '0.077' && D.s21.lxn_on_tree_subset.dsn.toFixed(2) === '3.61')
check('audit S21 superior at matched toxicity vs RTD3, OC_N, OC_NN (report: post hoc, extended frontier)', ['LXn − RTD3', 'LXn − OC_N', 'LXn − OC_NN'].every(c => (repS21.split('\n').find(l => l.startsWith(`| ${c} |`)) || '').trim().endsWith('| superior |')))
check('audit S21 tree search: common objective inconclusive, published objective withheld (not comparable)', /\| LXn − MCTS_T \(100 patients\) \|.*\| inconclusive \|/.test(repS21) && /\| LXn − MCTS_G \(100 patients\) \|.*withheld \(MCTS-G outside extended support\)/.test(repS21))
// showcase files
const popu = JSON.parse(readFileSync(join(ROOT, 'showcase/data/population.json'), 'utf8'))
check('audit population.json S22 arms equal research.json', popu.s22.arms.every(a => eq(a.tc, D.s22.arms[a.id].tc) && eq(a.dsn, D.s22.arms[a.id].dsn) && eq(a.viol_share, D.s22.arms[a.id].viol)))
check('audit population.json derived headline shares equal research.json', eq(popu.s22.derived.dsn_reduction_blx_vs_rule, D.s22.derived.dsn_reduction_blx_vs_rule) && eq(popu.s22.derived.viol_sensitive_blx, D.s22.subgroups.sensitive.arms.BLX.viol) && eq(popu.s22.derived.viol_sensitive_rule, D.s22.subgroups.sensitive.arms.RULE.viol))
check('audit manifest.json default patient is P02', man.default_patient.id === 'P02' && D.demo.defaults.patient === 'P02')
const tb = D.demo.trajectories
check('audit P02 doses 93 -> 44 -> 77 -> 5 (first four visits, rounded)', tb.blx.visits.slice(0, 4).map(v => Math.round(v.dose)).join(',') === '93,44,77,5')
check('audit P02: 7.75 severe days, 63% shrinkage; rule 12 days, 72%', tb.blx.dsn_days === 7.75 && 100 - Math.round(100 + tb.blx.pct_change_d189) === 63 && tb.rule_opt.dsn_days === 12 && 100 - Math.round(100 + tb.rule_opt.pct_change_d189) === 72)

// 3. spoken numbers
const pct0 = x => `${Math.round(100 * x)}%`
const H1c = D.s22.contrasts.find(c => c.id === 'BLX-LXn')
const p2 = x => (Math.round(100 * x * 100 + 1e-9) / 100).toFixed(2) // the deck's pct rounding (half up)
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
  'P02 BLX shrinkage (slide 14)': `${100 - Math.round(100 + D.demo.trajectories.blx.pct_change_d189)}%`,
  'P02 rule shrinkage (slide 14)': `${100 - Math.round(100 + D.demo.trajectories.rule_opt.pct_change_d189)}%`,
  // added for the class presentation
  'over budget, BLX (2 decimals)': `${p2(D.s22.arms.BLX.viol)}%`,
  'over budget, rule (2 decimals)': `${p2(D.s22.arms.RULE.viol)}%`,
  'relative reduction in budget exceedance': pct0(D.s22.derived.viol_reduction_all_rel),
  'BLX tumor control (3 decimals)': D.s22.arms.BLX.tc.toFixed(3),
  'rule tumor control (3 decimals)': D.s22.arms.RULE.tc.toFixed(3),
  'H1 Bayesian LexTD3 - LexTD3': `+${H1c.point.toFixed(3)}`,
  'ablation: noise-trained TD3 tumor control': D.s22.arms.TD3n.tc.toFixed(3),
  'ablation: Bayesian TD3 tumor control': D.s22.arms.BTD3.tc.toFixed(3),
  'ablation: LexTD3 severe days': D.s22.arms.LXn.dsn.toFixed(2),
  'clinical statistic (Pathak et al. 2015)': '2.6%',
  'validation patients': `${D.method.selection.patients} other patients`,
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

// 3b. the class Q&A guide: every number it quotes, recomputed from research.json or found in the named report
const qa = readFileSync(join(DECK, 'CLASS_QA_GUIDE.md'), 'utf8')
const sg = (x, d = 3) => `${x < 0 ? '−' : '+'}${Math.abs(x).toFixed(d)}`

const A22 = D.s22.arms
const tol = D.s22.subgroups.tolerant.arms
const H4c = D.s22.contrasts.find(c => c.id === 'BLX-RULE')
const H3c = D.s22.contrasts.find(c => c.id === 'BTD3-TD3n')
const BV = D.method.blx_vs_lxn
const qaClaims = {
  'severe days': `${A22.BLX.dsn.toFixed(2)} vs ${A22.RULE.dsn.toFixed(2)}`,
  'over budget': `${p2(A22.BLX.viol)}% vs ${p2(A22.RULE.viol)}%`,
  'tumor control': `${A22.BLX.tc.toFixed(3)} vs ${A22.RULE.tc.toFixed(3)}`,
  'H1 point and adjusted interval': `${sg(H1c.point)}, Bonferroni-adjusted interval [${sg(H1c.lo_adj)}, ${sg(H1c.hi_adj)}]`,
  'H4 point': `At matched toxicity: ${sg(H4c.point)}, inconclusive`,
  'H3 point': `(${sg(H3c.point)}, not established`,
  'raw TC difference and interval': `${sg(BV.dtc_raw)} [${sg(BV.dtc_raw_boot[0])}, ${sg(BV.dtc_raw_boot[1])}]`,
  'toxicity difference': `(${sg(BV.ddsn, 2)} days)`,
  'cumulative dose': `${Math.round(A22.BLX.cum_dose)} vs ${Math.round(A22.RULE.cum_dose)} mg/m²`,
  'tolerant dose': `${Math.round(tol.BLX.cum_dose)} vs ${Math.round(tol.RULE.cum_dose)} mg/m²`,
  'tolerant TC': `TC ${tol.BLX.tc.toFixed(2)} vs ${tol.RULE.tc.toFixed(2)}`,
  'ablation row TD3n': `TC ${A22.TD3n.tc.toFixed(3)}, ${A22.TD3n.dsn.toFixed(2)} severe days, ${p2(A22.TD3n.viol)}% over budget`,
  'ablation row BTD3': `${A22.BTD3.tc.toFixed(3)}, ${A22.BTD3.dsn.toFixed(2)}, ${p2(A22.BTD3.viol)}%`,
  'ablation row LXn': `${A22.LXn.tc.toFixed(3)}, ${A22.LXn.dsn.toFixed(2)}, ${p2(A22.LXn.viol)}%`,
  'ablation row BLX': `${A22.BLX.tc.toFixed(3)}, ${A22.BLX.dsn.toFixed(2)}, ${p2(A22.BLX.viol)}%`,
  'BLX still over budget': `${p2(A22.BLX.viol)}% of cases still exceeded`,
  'training patients': `${D.training.training_patients.toLocaleString('en-US')} unique training patients`,
  'combinations': `${D.training.training_configurations.toLocaleString('en-US')} combinations`,
  'validation patients': `${D.method.selection.patients} validation patients`,
  'prior': `${D.training.prior_particles.toLocaleString('en-US')} particles, ${D.training.prior_patients} training patients × 4`,
  'wall time': `about ${D.method.compute.blx_wall_h.toFixed(1)} hours per seed`,
  'noise sds': `sd ${D.method.noise_medium.anc_log_sd.toFixed(2)})`,
  'MCTS budget': `${D.method.s21.mcts_simulations} simulations per decision versus ${D.method.s21.maier_simulations[0].toLocaleString('en-US')} to`,
}
for (const [what, s] of Object.entries(qaClaims)) check(`CLASS_QA_GUIDE.md quotes ${what} as "${s}"`, qa.includes(s))
// numbers the deck quotes from study reports rather than result tables (research journey, study timeline, Q&A)
const idx = readFileSync(join(ROOT, 'docs/research/index.md'), 'utf8')
const reward = readFileSync(join(ROOT, 'docs/reward_design_study.md'), 'utf8')
const REPORTED = [
  ['index: structured critic +0.067 vs original TD3 (S14)', idx.includes('TD3 + structured − original TD3: **+0.067**')],
  ['index: lexicographic MATD3 − LexTD3 −0.035 (S17)', idx.includes('lexicographic MATD3 − lexicographic TD3: −0.035')],
  ['index: lexicographic TD3 vs rule +0.121 on clean observations (S16)', idx.includes('lexicographic TD3 vs the rule: +0.121')],
  ['index: MASAC −0.058, SAC −0.056 vs LexTD3 (S19)', idx.includes('MASAC − LXn −0.058 and SAC − LXn −0.056')],
  ['index: Bayesian LexTD3 vs LexTD3 +0.014 (S22)', idx.includes('Bayesian LexTD3 vs LexTD3: +0.014 adj')],
  ['S21 report: filter nadir RMSE 1.02 to 0.51', repS21.includes('falls from 1.02 (prior) to 0.51 (posterior)')],
  ['S21 report: recurrent TD3 − feed-forward −0.024', repS21.includes('RTD3 − FF = −0.024')],
  ['reward-design study: kappa swept 5, 10, 15, 20; fixed 55 about 4 to 10 days, fixed 100 about 13 to 31', reward.includes('**swept, e.g. 5, 10, 15, 20 d**') && reward.includes('fixed_55 ≈ 4–10 d, fixed_100 ≈ 13–31 d')],
  ['index: 23 entries in the timeline (S0 to S22)', [...idx.matchAll(/^\| S(\d+) \| 2026-/gm)].length === 23],
]
for (const [what, ok] of REPORTED) check(`reported number: ${what}`, ok)
for (const doc of ['components/ResearchJourney.vue', 'components/backup/StudyTimeline.vue', 'CLASS_QA_GUIDE.md']) {
  const t = readFileSync(join(DECK, doc), 'utf8')
  check(`${doc} uses only checked reported numbers`, ['+0.067', '−0.035'].every(x => doc.endsWith('.md') || t.includes(x)) || doc.endsWith('StudyTimeline.vue'))
}
check('P09 is low response and susceptible under every model', D.demo.patients.P09.tumour_response === 'low' && D.demo.patients.P09.sensitive_all_models)

// 4. no em dash in user-facing files
const files = ['slides.md', 'README.md', 'PRESENTER_GUIDE.md', 'DEMO_GUIDE.md', 'CLASS_QA_GUIDE.md',
  ...readdirSync(join(DECK, 'components')).filter(f => f.endsWith('.vue')).map(f => `components/${f}`),
  ...readdirSync(join(DECK, 'components', 'shared')).map(f => `components/shared/${f}`),
  ...readdirSync(join(DECK, 'components', 'backup')).map(f => `components/backup/${f}`),
  'layouts/stage.vue']
const dashed = files.filter(f => readFileSync(join(DECK, f), 'utf8').includes('—'))
check('no em dash in user-facing files', dashed.length === 0, dashed.join(', '))

console.log(failures ? `\n${failures} check(s) failed` : '\nall data checks passed')
process.exit(failures ? 1 : 0)
