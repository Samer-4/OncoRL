// Builds data/research.json, the only source of research numbers used by the slides.
//
//   node scripts/build-data.mjs            (npm run data)
//
// Inputs (read only, never modified): the frozen S22 and S21 report tables under results/studies/, the showcase
// population file (cross-check) and the showcase episode cache (one real belief trajectory). Every input is hashed
// (SHA-256) into the output. The script fails if any value disagrees with the showcase population file, so the deck,
// the poster and the live demo cannot drift apart. Standard library only.
import { createHash } from 'node:crypto'
import { execSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gunzipSync } from 'node:zlib'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = join(HERE, '..', '..') // repository root
const OUT = join(HERE, '..', 'data', 'research.json')

const sources = {}
function read(rel, key) {
  const buf = readFileSync(join(ROOT, rel))
  sources[key] = { path: rel, sha256: createHash('sha256').update(buf).digest('hex') }
  return buf
}

// RFC 4180 subset: quoted fields with commas and doubled quotes.
function parseCSV(text) {
  const rows = []
  let row = []; let f = ''; let q = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (q) {
      if (c === '"' && text[i + 1] === '"') { f += '"'; i++ }
      else if (c === '"') q = false
      else f += c
    }
    else if (c === '"') q = true
    else if (c === ',') { row.push(f); f = '' }
    else if (c === '\n') { row.push(f); rows.push(row); row = []; f = '' }
    else if (c !== '\r') f += c
  }
  if (f !== '' || row.length) { row.push(f); rows.push(row) }
  const [head, ...body] = rows.filter(r => r.length > 1 || r[0] !== '')
  return body.map(r => Object.fromEntries(head.map((h, i) => [h, r[i]])))
}
const csv = (rel, key) => parseCSV(read(rel, key).toString('utf8'))
const num = (v) => {
  if (v === undefined || v === '') return null
  const x = Number(v)
  if (!Number.isFinite(x)) throw new Error(`not a number: ${v}`)
  return x
}
function fail(msg) { console.error(`build-data: ${msg}`); process.exit(1) }
function same(a, b, what, tol = 1e-12) {
  if (a === null || b === null || a === undefined || b === undefined || Math.abs(a - b) > tol * Math.max(1, Math.abs(b)))
    fail(`${what}: ${a} disagrees with ${b}`)
}

// ------------------------------------------------------------------------------------------------- S22 (final study)
const R22 = 'results/studies/bayes_lex/report'
const S22_LABEL = {
  BLX: 'Bayesian LexTD3',
  LXn: 'LexTD3',
  BTD3: 'Bayesian TD3',
  TD3n: 'Noise-trained TD3',
  TD3c: 'Clean-trained TD3',
  RULE: 'Optimized dosing rule',
}
const arms22 = {}
for (const r of csv(`${R22}/arms_test_medium.csv`, 's22_arms')) {
  if (!S22_LABEL[r.arm]) fail(`unexpected S22 arm ${r.arm}`)
  arms22[r.arm] = {
    label: S22_LABEL[r.arm],
    ours: r.arm === 'BLX' || r.arm === 'LXn',
    n_seeds: num(r.n_seeds),
    tc: num(r.tc), tc_lo: num(r.tc_lo), tc_hi: num(r.tc_hi),
    dsn: num(r.dsn), dsn_lo: num(r.dsn_lo), dsn_hi: num(r.dsn_hi),
    viol: num(r.viol_share), viol_lo: num(r.viol_share_lo), viol_hi: num(r.viol_share_hi),
    adj: num(r.adj), adj_lo: num(r.adj_lo), adj_hi: num(r.adj_hi),
    cum_dose: num(r.cum_dose),
    supported: r.supported === 'True',
  }
}
if (Object.keys(arms22).length !== 6) fail('expected 6 S22 arms')

const frontier = csv(`${R22}/frontier_points_test_medium.csv`, 's22_frontier')
  .map(r => ({ dsn: num(r.dsn), tc: num(r.tc) }))
  .sort((a, b) => a.dsn - b.dsn)

const contrasts22 = csv(`${R22}/contrasts_test_medium.csv`, 's22_contrasts')
  .filter(r => r.metric === 'adj')
  .map(r => ({
    id: r.contrast, x: r.x, y: r.y, family: r.family,
    point: num(r.point),
    lo95: num(r.boot_lo95), hi95: num(r.boot_hi95),
    lo_adj: num(r.boot_lo_adj), hi_adj: num(r.boot_hi_adj),
    t_lo95: num(r.t_lo95), t_hi95: num(r.t_hi95),
    t_lo_adj: num(r.t_lo_adj), t_hi_adj: num(r.t_hi_adj),
    family_size: num(r.family_size),
    decision: r.decision, reason: r.decision_reason, unadjusted: r.unadjusted_call,
  }))
const confirmatory = contrasts22.filter(c => c.family === 'confirmatory')
if (confirmatory.length !== 4) fail('expected 4 confirmatory contrasts')
const established = confirmatory.filter(c => c.decision === 'superior' || c.decision === 'inferior')

const subgroups = { sensitive: { n: null, arms: {} }, tolerant: { n: null, arms: {} } }
for (const r of csv(`${R22}/subgroups_test_medium.csv`, 's22_subgroups')) {
  const g = subgroups[r.subgroup]
  if (!g) fail(`unexpected subgroup ${r.subgroup}`)
  const n = num(r.n_rows)
  if (g.n !== null && g.n !== n) fail('subgroup size differs between arms')
  g.n = n
  g.arms[r.arm] = {
    dsn: num(r.dsn), dsn_lo: num(r.dsn_lo), dsn_hi: num(r.dsn_hi),
    viol: num(r.viol_share), viol_lo: num(r.viol_share_lo), viol_hi: num(r.viol_share_hi),
    tc: num(r.tc), tc_lo: num(r.tc_lo), tc_hi: num(r.tc_hi),
    cum_dose: num(r.cum_dose), cum_dose_lo: num(r.cum_dose_lo), cum_dose_hi: num(r.cum_dose_hi),
  }
}

const predErr = csv(`${R22}/prediction_error_test_medium.csv`, 's22_prediction_error')
  .filter(r => r.arm === 'BLX')
  .map(r => ({ subset: r.subset, n: num(r.n), rmse_ln_nadir: num(r.rmse_ln_nadir), mae_severe_days: num(r.mae_severe_days) }))

const training = csv(`${R22}/training_summary.csv`, 's22_training')
const blxRuns = training.filter(r => r.arm === 'BLX')
if (blxRuns.length !== 5 || blxRuns.some(r => num(r.episodes) !== 3000)) fail('BLX training runs are not 5 x 3000 episodes')

// ---------------------------------------------------------------------------------------- S21 (literature benchmark)
const R21 = 'results/studies/external_benchmark/report'
const S21_LABEL = {
  LXn: 'LexTD3 (earlier version)',
  RTD3: 'Recurrent TD3',
  OC_N: 'Nominal optimal control',
  OC_NN: 'Nearest-neighbor optimal control',
  MCTS_T: 'Tree search, common objective',
  MCTS_G: 'Tree search, published objective',
  TD3: 'Standard TD3',
  RULE: 'Optimized dosing rule',
}
const S21_PUBLISHED = new Set(['RTD3', 'OC_N', 'OC_NN', 'MCTS_T', 'MCTS_G'])
const S21_TREE = new Set(['MCTS_T', 'MCTS_G'])
const pick21 = r => ({
  label: S21_LABEL[r.arm], tc: num(r.tc), tc_lo: num(r.tc_lo), tc_hi: num(r.tc_hi),
  dsn: num(r.dsn), dsn_lo: num(r.dsn_lo), dsn_hi: num(r.dsn_hi), viol: num(r.viol_share),
})
const a21 = Object.fromEntries(csv(`${R21}/arms_heldout_medium.csv`, 's21_arms').map(r => [r.arm, r]))
const a21h = Object.fromEntries(csv(`${R21}/arms_heldout100_medium.csv`, 's21_arms_100').map(r => [r.arm, r]))
const arms21 = {}
for (const id of Object.keys(S21_LABEL)) {
  const row = S21_TREE.has(id) ? a21h[id] : a21[id]
  if (!row) fail(`S21 arm ${id} missing`)
  arms21[id] = { ...pick21(row), published: S21_PUBLISHED.has(id), ours: id === 'LXn', patients: S21_TREE.has(id) ? 100 : 200 }
}
const lxn100 = pick21(a21h.LXn)
const rule100 = pick21(a21h.RULE)

const ext200 = csv(`${R21}/contrasts_ext_heldout_medium.csv`, 's21_contrasts_ext')
const ext100 = csv(`${R21}/contrasts_ext_heldout100_medium.csv`, 's21_contrasts_ext_100')
const matched21 = ['RTD3', 'OC_N', 'OC_NN', 'MCTS_T', 'MCTS_G', 'TD3', 'RULE'].map((y) => {
  const src = S21_TREE.has(y) ? ext100 : ext200
  const r = src.find(c => c.contrast === `LXn-${y}` && c.metric === 'adj')
  if (!r) fail(`S21 contrast LXn-${y} missing`)
  return {
    comparator: y, patients: S21_TREE.has(y) ? 100 : 200, point: num(r.point),
    lo_adj: num(r.boot_lo_adj), hi_adj: num(r.boot_hi_adj), t_lo_adj: num(r.t_lo_adj), t_hi_adj: num(r.t_hi_adj),
    decision: r.decision, claim: r.claim, both_supported: r.both_supported === 'True',
  }
})

// ------------------------------------------------------------- cross-check against the live demo's population file
const pop = JSON.parse(read('showcase/data/population.json', 'showcase_population'))
for (const a of pop.s22.arms) {
  const m = arms22[a.id]
  for (const k of ['tc', 'dsn', 'adj', 'cum_dose']) same(m[k], a[k], `S22 ${a.id}.${k}`)
  same(m.viol, a.viol_share, `S22 ${a.id}.viol`)
}
same(frontier.length, pop.s22.frontier.length, 'frontier length')
frontier.forEach((p, i) => { same(p.dsn, pop.s22.frontier[i].dsn, `frontier ${i}`); same(p.tc, pop.s22.frontier[i].tc, `frontier ${i}`) })
for (const a of pop.s21.arms) {
  const m = arms21[a.id]
  if (!m) continue
  same(m.tc, a.tc, `S21 ${a.id}.tc`); same(m.dsn, a.dsn, `S21 ${a.id}.dsn`)
}
for (const m of pop.s21.matched_toxicity) {
  const ours = matched21.find(c => c.comparator === m.comparator)
  same(ours.point, m.point, `S21 matched ${m.comparator}`)
  if (ours.decision !== m.decision) fail(`S21 matched ${m.comparator}: decision differs`)
}

const dsnReduction = 1 - arms22.BLX.dsn / arms22.RULE.dsn
same(dsnReduction, pop.s22.derived.dsn_reduction_blx_vs_rule, 'derived DSN reduction')
same(subgroups.sensitive.arms.BLX.viol, pop.s22.derived.viol_sensitive_blx, 'derived sensitive BLX')
same(subgroups.sensitive.arms.RULE.viol, pop.s22.derived.viol_sensitive_rule, 'derived sensitive rule')

// ------------------------------------------------------------------------------------- showcase demo (live Space)
const manifest = JSON.parse(read('showcase/data/manifest.json', 'showcase_manifest'))
const patients = JSON.parse(read('showcase/data/patients.json', 'showcase_patients'))
const DEFAULT = { patient: manifest.default_patient.id, anc: 'hansson_2010', noise: 'medium', seed: '0', panels: ['blx', 'lxn', 'rule_opt'] }
if (DEFAULT.patient !== 'P02') fail(`default patient is ${DEFAULT.patient}, expected P02`)

function shard(policy) {
  const entry = manifest.policies[policy].shards[`${DEFAULT.anc}|${DEFAULT.noise}`]
  if (!entry) fail(`no shard for ${policy}`)
  const rel = `showcase/data/${entry.file}`
  const buf = read(rel, `shard_${policy}`)
  if (sources[`shard_${policy}`].sha256 !== entry.sha256) fail(`${rel}: SHA-256 differs from the manifest`)
  return JSON.parse(gunzipSync(buf).toString('utf8'))
}
const shards = Object.fromEntries(DEFAULT.panels.map(p => [p, shard(p)]))
const key = (pid, pol) => `${pid}|${DEFAULT.anc}|${DEFAULT.noise}|${pol}|${manifest.policies[pol].seeded ? DEFAULT.seed : '-'}`

const outcomes = {}
for (const pid of ['P02', 'P09']) {
  outcomes[pid] = {}
  for (const pol of DEFAULT.panels) {
    const ep = shards[pol].episodes[key(pid, pol)]
    if (!ep) fail(`episode ${key(pid, pol)} missing`)
    const o = ep.outcome
    outcomes[pid][pol] = { pct_change_d189: o.pct_change_d189, tumour_control: o.tumour_control, dsn_days: o.dsn_days, cum_dose: o.cum_dose, n_doses: o.n_doses, forced_holds: o.forced_holds, requested_holds: o.requested_holds }
  }
}
const patientInfo = {}
for (const pid of ['P02', 'P09']) {
  const p = patients.patients.find(q => q.id === pid)
  const sc = p.scenarios[`${DEFAULT.anc}|${DEFAULT.noise}`]
  patientInfo[pid] = { tumour_response: p.tumour_response, toxicity: sc.toxicity, ref_dsn_days: sc.ref_dsn_days, ref_pct_change_d189: sc.ref_pct_change_d189, sensitive_all_models: Object.entries(p.scenarios).filter(([k]) => k.endsWith('|medium')).every(([, v]) => v.toxicity === 'sensitive') }
}

// One real belief trajectory: the default patient under Bayesian LexTD3 (the demo's belief panel shows the same).
const blxEp = shards.blx.episodes[key('P02', 'blx')]
const SHOWN_DAYS = [0, 21, 63]
const beliefVisits = blxEp.visits.map((v) => {
  const b = v.belief
  if (!b) fail('belief record missing')
  return {
    day: v.day, status: v.status, dose: v.dose,
    labs: blxEp.labs.filter(l => l[0] <= v.day + 1e-9 && l[1] !== null).length,
    scans: blxEp.scans.filter(s => s[0] <= v.day + 1e-9 && s[2] !== null).length,
    p_tolerant: b.p_tolerant, severe_ref: b.severe_ref, nadir_ref: b.nadir_ref, ref_doses: b.ref_doses,
    sd_ln_nadir_100: b.sd_ln_nadir_100, ess_frac: b.ess_frac,
  }
})
for (const d of SHOWN_DAYS) if (!beliefVisits.some(v => Math.abs(v.day - d) < 1e-9)) fail(`no visit on day ${d}`)
if (beliefVisits.find(v => v.day === 63).scans < 2) fail('the day-63 scan is missing in this episode')

// The real treatment course of the default patient, for the "watch the agent" slide: Bayesian LexTD3 (seed 0) and the
// optimized rule, exactly as the demo replays them. Daily samples of the 6-hourly simulator state (every 4th point),
// the measured labs and scans, and the exact severe-neutropenia intervals.
function trajectory(policy) {
  const ep = shards[policy].episodes[key('P02', policy)]
  if (ep.anc_true.length !== 4 * TRAIN_HORIZON + 1 || ep.sld_true.length !== ep.anc_true.length) fail(`${policy}: unexpected time grid`)
  const daily = a => Array.from({ length: TRAIN_HORIZON + 1 }, (_, d) => a[4 * d])
  const sld0 = ep.sld_true[0]
  const severe = ep.severe_intervals.reduce((s, [a, b]) => s + (b - a), 0)
  if (Math.abs(severe - ep.outcome.dsn_days) > 1e-9) fail(`${policy}: severe intervals do not add up to dsn_days`)
  return {
    visits: ep.visits.map(v => ({ day: v.day, dose: v.dose, status: v.status })),
    anc: daily(ep.anc_true),
    tumour_rel: daily(ep.sld_true).map(x => x / sld0),
    labs: ep.labs.filter(l => l[1] !== null).map(l => [l[0], l[1]]),
    scans_rel: ep.scans.filter(s => s[2] !== null).map(s => [s[0], s[2] / ep.scans[0][2]]),
    severe_intervals: ep.severe_intervals,
    dsn_days: ep.outcome.dsn_days,
    pct_change_d189: ep.outcome.pct_change_d189,
    cum_dose: ep.outcome.cum_dose,
  }
}
const TRAIN_HORIZON = 189
const trajectories = { patient: 'P02', anc: DEFAULT.anc, noise: DEFAULT.noise, seed: DEFAULT.seed, severe_threshold_anc: 0.5, blx: trajectory('blx'), rule_opt: trajectory('rule_opt') }

// --------------------------------------------------------------------------------- training scale (patient counts)
// Unique training patients come from the cohort ledger; the Bayesian prior from the frozen architecture document.
const ledger = read('src/oncorl/v2rl/cohorts.py', 'cohort_ledger').toString('utf8')
const trainEntry = /_e\(0, "train", (\d+), "(\d+)"/.exec(ledger)
if (!trainEntry || trainEntry[1] !== trainEntry[2]) fail('cohort ledger: training cohort entry not found')
const trainingPatients = Number(trainEntry[1])
const arch = read('docs/research/bayes_lex_architecture.md', 'bayes_lex_architecture').toString('utf8')
const priorM = /M = (\d+) particles: training patients (\d+)–(\d+) × the four ANC models/.exec(arch)
if (!priorM) fail('architecture document: prior definition not found')
const prior = { particles: Number(priorM[1]), first: Number(priorM[2]), last: Number(priorM[3]) }
const priorPatients = prior.last - prior.first + 1
if (priorPatients * 4 !== prior.particles) fail(`prior: ${priorPatients} patients × 4 models != ${prior.particles} particles`)
if (prior.last >= trainingPatients) fail('prior patients are not training patients')

// ------------------------------------------------------------------- method constants (frozen code and configs)
// Added for the class presentation: every hyper-parameter, threshold and feature name the technical slides show is
// parsed from the frozen source files below (hashed like the result tables), never typed into a component.
const txt = (rel, key) => read(rel, key).toString('utf8')
const pilotYaml = txt('configs/v2rl/pilot.yaml', 'pilot_config')
const yamlNum = (k) => {
  const m = new RegExp(`^\\s+${k}: ([-\\d.e+]+)`, 'm').exec(pilotYaml)
  if (!m) fail(`pilot.yaml: ${k} not found`)
  return Number(m[1])
}
const yamlList = (k) => {
  const m = new RegExp(`^\\s+${k}: \\[([^\\]]+)\\]`, 'm').exec(pilotYaml)
  if (!m) fail(`pilot.yaml: ${k} not found`)
  return m[1].split(',').map(s => s.trim())
}
const armPy = txt('src/oncorl/v2rl/contrib/anc_first/config.py', 'anc_first_config')
const pyDefault = (src, k, what) => {
  const m = new RegExp(`^\\s+${k}: [^=]+= ([^\\n#]+)`, 'm').exec(src)
  if (!m) fail(`${what}: default ${k} not found`)
  return m[1].trim()
}
const tuple = s => s.replace(/[()]/g, '').split(',').map(x => x.trim()).filter(Boolean).map(Number)
const envPy = txt('src/oncorl/v2rl/env.py', 'env_source')
const pyTuple = (name) => {
  const m = new RegExp(`^${name} = \\(([^)]*)\\)`, 'ms').exec(envPy)
  if (!m) fail(`env.py: ${name} not found`)
  return [...m[1].matchAll(/"([a-z0-9_A-Z]+)"/g)].map(x => x[1])
}
const featShared = pyTuple('SHARED_FEATURES')
const featOnc = pyTuple('ONCOLOGY_FEATURES')
const featTox = pyTuple('TOXICITY_FEATURES')
if (featShared.length + featOnc.length + featTox.length !== 27) fail('base layout is not 27 features')

const beliefPy = txt('src/oncorl/v2rl/contrib/bayeslex/belief.py', 'belief_source')
const refDosesM = /^REF_DOSES = \(([^)]*)\)/m.exec(beliefPy)
if (!refDosesM) fail('belief.py: REF_DOSES not found')
const refDoses = tuple(refDosesM[1])
if (refDoses.join(',') !== '25,50,75,100') fail(`belief.py: reference doses ${refDoses}`)
if (!/^BUDGET_DAYS = 10\.0/m.test(beliefPy)) fail('belief.py: BUDGET_DAYS is not 10')
// the FEATURES tuple, expanded exactly as belief.py builds it (f-strings over REF_DOSES, then the eight named features)
const featBelief = [...refDoses.map(d => `bel_lognadir_d${d}`), ...refDoses.map(d => `bel_sev_d${d}`)]
const namedBelief = /\+ \["(bel_sd_lognadir_d100)",[\s\S]*?"(bel_ess_frac)"\]\)/.exec(beliefPy)
if (!namedBelief) fail('belief.py: named belief features not found')
featBelief.push(...[...namedBelief[0].matchAll(/"(bel_[a-z0-9_]+)"/g)].map(x => x[1]))
if (featBelief.length !== 16) fail(`belief features: ${featBelief.length}, expected 16`)
if (!beliefPy.includes('[f"bel_lognadir_d{int(d)}" for d in REF_DOSES]') || !beliefPy.includes('[f"bel_sev_d{int(d)}" for d in REF_DOSES]'))
  fail('belief.py: the action-conditioned feature definitions changed')

const mctsPy = txt('src/oncorl/v2rl/contrib/extbench/mcts.py', 'filter_source')
const sigM = /^SIG_ANC, SIG_SCAN = ([\d.]+), ([\d.]+)/m.exec(mctsPy)
const priorRangeM = /^PRIOR_RANGE = \((\d+), (\d+)\)/m.exec(mctsPy)
if (!sigM || !priorRangeM) fail('mcts.py: filter constants not found')
if (!mctsPy.includes('if e < self.M / 2.0:')) fail('mcts.py: resampling threshold changed')

const noisePy = txt('src/oncorl/v2rl/noise.py', 'noise_source')
const mediumM = /"medium", ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+),/.exec(noisePy)
if (!mediumM) fail('noise.py: medium level not found')

const selPy = txt('src/oncorl/v2rl/contrib/lexmarl/selection.py', 'selection_source')
const selConst = k => { const m = new RegExp(`^${k} = ([\\d.]+)`, 'm').exec(selPy); if (!m) fail(`selection.py: ${k}`); return Number(m[1]) }
const armsPy = txt('src/oncorl/v2rl/contrib/bayeslex/arms.py', 'bayeslex_arms')
const ruleCumM = /^RULE_CUM_DOSE_SELECTION = ([\d.]+)/m.exec(armsPy)
if (!ruleCumM) fail('arms.py: RULE_CUM_DOSE_SELECTION not found')

// the learner's update rule, checked line by line (the slides render these equations)
const learnerPy = txt('src/oncorl/v2rl/contrib/anc_first/learner.py', 'learner_source')
const LEARNER_LINES = {
  tumour_target_min: 'y_t = T["tumour"] + cont * torch.min(self.qt1_t(xn), self.qt2_t(xn))',
  cost_target_max: 'y_x = sig + cont * torch.max(self.qx1_t(xn), self.qx2_t(xn))',
  gate_max_of_twins: 'd_hat = self.phat_weeks(obs) + torch.max(self.qx1(xa), self.qx2(xa)).squeeze(-1)',
  gate_threshold: 'gate = (d_hat > self.budget_w).float().unsqueeze(-1)',
  gated_loss: 'loss = (gate * qx / (self.scale_x + 1e-8) - (1.0 - gate) * qt / (self.scale_t + 1e-8)).mean()',
  smoothing: 'noise = (torch.randn(nu.shape, generator=self.torch_gen) * c.policy_noise).clamp(-c.noise_clip,',
  delayed_actor: 'if self.updates % c.policy_delay == 0:',
  phat_softplus: 'return F.softplus(self.phat(o)).squeeze(-1)',
  budget_weeks: 'self.budget_w = cfg.budget_days / DAYS_PER_WEEK',
}
for (const [k, line] of Object.entries(LEARNER_LINES)) if (!learnerPy.includes(line)) fail(`learner.py: ${k} line changed`)
const choices = csv('results/studies/bayes_lex/selection/checkpoint_choices.csv', 'checkpoint_choices')
const blxChoices = choices.filter(r => r.arm === 'BLX')
if (blxChoices.length !== 5 || blxChoices.some(r => !r.pls_reason.startsWith('feasible'))) fail('BLX checkpoints are not 5 feasible patient-level choices')

const repS22 = txt('docs/research/bayes_lex_report.md', 's22_report')
const wall = id => { const m = new RegExp(`^\\| ${id} \\| ([\\d.]+) h \\|`, 'm').exec(repS22); if (!m) fail(`S22 report: wall time ${id}`); return Number(m[1]) }
const specS22 = txt('docs/research/bayes_lex_specification.md', 's22_specification')
if (!specS22.includes('675 rules in all')) fail('specification: dense grid size changed')
const repS21 = txt('docs/research/external_benchmark_report.md', 's21_report')
const lowest21 = /rule on the pre-registered frontier \(lowest point ([\d.]+) days\)/.exec(repS21)
const plan21 = /MCTS: M = (\d+) particles, (\d+) simulations per decision/.exec(repS21)
const maier21 = /against Maier's\s+(\d+)–(\d+)/.exec(repS21)
if (!lowest21 || !plan21 || !maier21) fail('S21 report: frontier or planning-budget sentence not found')

// the optimized rule (the S22 comparator) as the live demo records it, and its titration semantics from the code
const ruleGroup = manifest.policies.rule_opt.checkpoints['-'].rule
const ruleM = /^T_s(\d+)_d(\d+)_u(\d+)_th([\d.]+)$/.exec(ruleGroup)
if (!ruleM || manifest.policies.rule_opt.arm !== 'RULE') fail(`unexpected optimized rule ${ruleGroup}`)
const rulesPy = txt('src/oncorl/v2rl/contrib/extbench/rules.py', 'rules_source')
if (!rulesPy.includes('if any(v < 0.5 for v in meas):') || !rulesPy.includes('elif meas and all(v >= self.theta for v in meas):'))
  fail('rules.py: titration semantics changed')
const distinctM = /about (\d+) distinct particles\s+remain \(effective fraction ([\d.]+)\)/.exec(repS22)
if (!distinctM) fail('S22 report: final distinct-particle sentence not found')

const dsnDiffM = /^- ΔDSN \+([\d.]+) days, bootstrap \[([−\d.+-]+), ([−\d.+-]+)\], seed-level \[([−\d.+-]+), ([−\d.+-]+)\];$/m.exec(repS22)
const rawTcM = /^\*\*Raw TC, BLX − LXn:\*\* \+([\d.]+), bootstrap \[([−\d.+-]+), ([−\d.+-]+)\], seed-level \[([−\d.+-]+), ([−\d.+-]+)\]\.$/m.exec(repS22)
if (!dsnDiffM || !rawTcM || !repS22.includes('- **comparable toxicity: met.**')) fail('S22 report: BLX - LXn toxicity / raw TC sentences not found')
const sgn = v => Number(v.replace('−', '-'))
const blxVsLxn = {
  comparable_toxicity_met: true,
  ddsn: Number(dsnDiffM[1]), ddsn_boot: [sgn(dsnDiffM[2]), sgn(dsnDiffM[3])], ddsn_seed: [sgn(dsnDiffM[4]), sgn(dsnDiffM[5])],
  dtc_raw: Number(rawTcM[1]), dtc_raw_boot: [sgn(rawTcM[2]), sgn(rawTcM[3])], dtc_raw_seed: [sgn(rawTcM[4]), sgn(rawTcM[5])],
}
same(blxVsLxn.ddsn, Number((arms22.BLX.dsn - arms22.LXn.dsn).toFixed(2)), 'report ΔDSN vs arms table', 1e-9)
same(blxVsLxn.dtc_raw, Number((arms22.BLX.tc - arms22.LXn.tc).toFixed(3)), 'report raw ΔTC vs arms table', 1e-9)

const method = {
  blx_vs_lxn: blxVsLxn,
  rule: { group: ruleGroup, start: Number(ruleM[1]), down: Number(ruleM[2]), up: Number(ruleM[3]), theta: Number(ruleM[4]), floor: 25 },
  env: {
    max_dose: yamlNum('max_dose'), min_administered_dose: yamlNum('min_administered_dose'),
    anc_hold_threshold: yamlNum('anc_hold_threshold'), cycle_days: yamlNum('cycle_days'), hold_days: yamlNum('hold_days'),
    horizon_days: yamlNum('horizon_days'), evaluation_day: yamlNum('evaluation_day'),
    lab_days_after_visit: yamlList('lab_days_after_visit').map(Number),
    severe_anc: yamlNum('severe_anc'), cost_unit_days: yamlNum('cost_unit_days'), kappa_days: yamlNum('kappa_days'),
    gamma_per_cycle: yamlNum('gamma_per_cycle'), anc_sets: yamlList('anc_sets'),
  },
  td3: {
    hidden_sizes: yamlList('hidden_sizes').map(Number), actor_lr: yamlNum('actor_lr'), critic_lr: yamlNum('critic_lr'),
    tau: yamlNum('tau'), policy_noise: yamlNum('policy_noise'), noise_clip: yamlNum('noise_clip'),
    policy_delay: yamlNum('policy_delay'), exploration_noise: yamlNum('exploration_noise'),
    batch_size: yamlNum('batch_size'), buffer_size: yamlNum('buffer_size'), grad_clip: yamlNum('grad_clip'),
    episodes: yamlNum('episodes'), warmup_episodes: yamlNum('warmup_episodes'), updates_per_step: yamlNum('updates_per_step'),
    eval_every_episodes: yamlNum('eval_every_episodes'), lagrangian_lam0: yamlNum('lam'), dual_lr: yamlNum('dual_lr'),
    dual_every_episodes: yamlNum('dual_every_episodes'),
  },
  lex: {
    budget_days: Number(pyDefault(armPy, 'budget_days', 'anc_first config')),
    phat_hidden: tuple(pyDefault(armPy, 'phat_hidden', 'anc_first config')),
    phat_lr: Number(pyDefault(armPy, 'phat_lr', 'anc_first config')),
    lex_scale_rate: Number(pyDefault(armPy, 'lex_scale_rate', 'anc_first config')),
    phat_pretrain_steps: 1000,
    learner_lines_verified: Object.keys(LEARNER_LINES),
  },
  features: { shared: featShared, oncology: featOnc, toxicity: featTox, belief: featBelief },
  filter: {
    particles: prior.particles, prior_patients: priorPatients, prior_range: [Number(priorRangeM[1]), Number(priorRangeM[2]) - 1],
    sig_anc: Number(sigM[1]), sig_scan: Number(sigM[2]), resample_ess_frac: 0.5, ref_doses: refDoses,
    distinct_final: Number(distinctM[1]), ess_frac_final: Number(distinctM[2]),
  },
  noise_medium: { scan_log_sd: Number(mediumM[1]), anc_log_sd: Number(mediumM[2]), p_lab_missing: Number(mediumM[3]), p_scan_missing: Number(mediumM[4]) },
  selection: {
    patients: yamlNum('selection_patients'), configurations: yamlNum('selection_patients') * 4,
    pls_alpha: selConst('ALPHA'), pls_hold_share_max: selConst('HOLD_SHARE_MAX'), pls_min_dose_ratio: selConst('MIN_DOSE_RATIO'),
    rule_cum_dose_selection: Number(ruleCumM[1]),
    blx_episodes: blxChoices.map(r => Number(r.pls_episode)),
  },
  frontier: { grid_rules: 675, tune_patients: 200, points_medium: frontier.length },
  compute: { blx_wall_h: wall('BLX'), btd3_wall_h: wall('BTD3'), td3n_wall_h: wall('TD3n') },
  s21: { prereg_frontier_lowest_dsn: Number(lowest21[1]), mcts_particles: Number(plan21[1]), mcts_simulations: Number(plan21[2]), maier_simulations: [Number(maier21[1]), Number(maier21[2])] },
}
if (method.env.max_dose !== 100 || method.env.anc_hold_threshold !== 1.5 || method.env.severe_anc !== 0.5 || method.lex.budget_days !== 10) fail('unexpected protocol constants')
if (method.filter.prior_range[0] !== prior.first || method.filter.prior_range[1] !== prior.last) fail('filter prior range disagrees with the architecture document')

let commit = 'unknown'
try { commit = execSync('git rev-parse HEAD', { cwd: ROOT }).toString().trim() } catch {}

const out = {
  schema: 1,
  note: 'Generated by scripts/build-data.mjs from frozen research tables. Do not edit by hand.',
  repository_commit_at_build: commit,
  research_commit: '030d0a58a4c64063b8e5f1b009c60d654e869f82',
  sources,
  s22: {
    study: 'S22', cohort: { ledger_index: 12, patients: 200, anc_models: 4, configurations: 800, seeds: 5, noise: 'medium' },
    budget_days: 10,
    arms: arms22,
    frontier,
    contrasts: contrasts22,
    confirmatory_established: established.length,
    subgroups,
    prediction_error: predErr,
    derived: {
      dsn_reduction_blx_vs_rule: dsnReduction,
      viol_reduction_sensitive_rel: 1 - subgroups.sensitive.arms.BLX.viol / subgroups.sensitive.arms.RULE.viol,
      viol_reduction_all_rel: 1 - arms22.BLX.viol / arms22.RULE.viol,
    },
  },
  method,
  s21: {
    study: 'S21', cohort: { ledger_index: 11, patients: 200, anc_models: 4, tree_search_patients: 100, noise: 'medium' },
    arms: arms21, lxn_on_tree_subset: lxn100, rule_on_tree_subset: rule100,
    matched_toxicity: matched21,
    matched_note: pop.s21.matched_note,
  },
  training: {
    // unique synthetic training patients (cohort ledger index 0); each training episode draws one of them and one of
    // the four neutrophil models uniformly; the Bayesian prior is a subset of them, each under all four models
    episodes_per_run: 3000, seeds: 5, training_patients: trainingPatients, anc_models: 4,
    training_configurations: trainingPatients * 4,
    prior_particles: prior.particles, prior_patients: priorPatients, prior_patient_range: [prior.first, prior.last],
    base_features: 27, belief_features: 16, policy_inputs: 43,
    reference_doses: [25, 50, 75, 100], hold_threshold_anc: 1.5, min_dose: 5, horizon_days: 189, course_days: 21, recheck_days: 7,
  },
  demo: {
    space_url: 'https://huggingface.co/spaces/Samer17/OncoRL-Chemotherapy-Dosing',
    app_url: 'https://samer17-oncorl-chemotherapy-dosing.static.hf.space',
    repo_url: 'https://github.com/Samer-4/OncoRL',
    defaults: { ...DEFAULT, rule: manifest.default_patient.rule },
    patients: patientInfo,
    outcomes,
    belief_example: { patient: 'P02', policy: 'blx', anc: DEFAULT.anc, noise: DEFAULT.noise, seed: DEFAULT.seed, shown_days: SHOWN_DAYS, visits: beliefVisits },
    trajectories,
  },
}
writeFileSync(OUT, `${JSON.stringify(out, null, 1)}\n`)
console.log(`wrote ${OUT}`)
console.log(`  S22 BLX ${arms22.BLX.dsn} vs rule ${arms22.RULE.dsn} days: ${(100 * dsnReduction).toFixed(1)}% fewer`)
console.log(`  sensitive over budget: BLX ${(100 * subgroups.sensitive.arms.BLX.viol).toFixed(2)}% vs rule ${(100 * subgroups.sensitive.arms.RULE.viol).toFixed(2)}%`)
console.log(`  confirmatory contrasts established: ${established.length} of 4`)
