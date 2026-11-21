# Research integrity record

> **Simulation only.** OncoRL's patients are synthetic and its integrated simulator is not clinically validated. The
> safeguards below protect the *internal* validity of simulation experiments. They say nothing about clinical validity.

This page explains how results were protected from unintended tuning, selective reporting and silent change, and
where each safeguard's record lives. Known defects and corrections are listed in [`errata.md`](errata.md).

## 1. Working rules followed by the v2 studies

- **Every seed is reported.** Failed seeds are reported, never replaced. Example: structured MATD3 seed 2,
  `docs/v2_rl_structured_critic.md` §6.2.
- **Gates halt on failure.** A failed pre-registered gate stops the pipeline until the user decides how to proceed.
  Example: the action-boundary canary ([`errata.md` C1](errata.md#c1-canary-evaluator-parser-defect)).
- **Decision rules are fixed in writing before data exist.** Plans and pre-registrations are written before the
  patients they evaluate are simulated. Deviations are disclosed. Example: the offline critic benchmark's registered
  rule returned GO, the author reported INCONCLUSIVE instead, and the reasons are in
  `docs/v2_rl_offline_critic_benchmark.md` §6.
- **Both-intervals calling rule.** Since the engineering audit, a difference is called only if both the hierarchical
  bootstrap and the seed-level t interval exclude zero (`scripts/v2rl_bounded_stats.py`,
  [`errata.md` E2](errata.md#e2-bootstrap-intervals-narrower-than-seed-level-intervals)).
- **No clinical claims.** Every report states that it describes a simulator.

## 2. Data partitions

The full list of cohort indices is in [`cohort_ledger.md`](cohort_ledger.md).

| partition | use | protection |
|---|---|---|
| training cohort (index 0, 1000 patients) | RL training; rule tuning on patients 0–99 | — |
| validation patients 0–24 | checkpoint selection | disjoint from reporting patients (`src/oncorl/v2rl/config.py`, `Experiment.__post_init__`) |
| validation patients 25–99 | confirmation / robustness | **not untouched**: used in reward-design work and as a confirmation set in several studies |
| validation patients 100–199 | primary reporting | reused across studies, which risks adaptive conclusions (audit F7); mitigated by the audit cohort |
| test cohort (index 2, 200 patients) | held out | the RL pipeline cannot build it (`src/oncorl/v2rl/data.py`, `cohort()`; `tests/test_v2rl_integrity.py`). **Exposure note:** before any RL work, `scripts/pmx_population_report.py` simulated it once under a fixed 100 mg/m² regimen with the label hold rule, and its patient parameters and outcomes are committed (`results/pmx_v2/population/test_cohort_*.csv`). No policy was tuned or selected on it. |
| audit cohort (index 3, 200 patients) | one-shot confirmation | pre-registered before any bounded model existed; evaluated exactly once; rows committed (`results/v2rl/bounded_k10/audit_cohort/episodes.csv`) |

## 3. Pre-registrations and gates

| record | what was fixed in advance | outcome |
|---|---|---|
| `results/v2rl/coordinated_k10/intervention/pre_registration.json`, `.../intervention_coordinated/pre_registration.json` | single-visit dose-intervention protocol | run as registered (`docs/v2_rl_coordinated_matd3_report.md` §3) |
| `results/v2rl/bounded_k10/preflight/preflight_report.{json,md}` | Gates 1–5: baseline integrity, numerical, temporal, biological/observation, integration | all 12 checks passed |
| `results/v2rl/bounded_k10/canary/canary_preregistration.json` | canary criteria, config hash | as run: failed C6 (parser defect); corrected evaluation passed; continuation authorised (`user_decision.json`) |
| `results/v2rl/bounded_k10/audit_cohort/preregistration.json` | cohort hash, policies, rules, metrics, statistics module (by SHA-256), decision rule | evaluated once; checkpoint hashes recorded first (`checkpoint_hashes.json`) |
| `results/v2rl/offline_critic/plan.json` | criteria G1–G6 | rule said GO; reported INCONCLUSIVE, with reasons disclosed |
| `results/v2rl/offline_critic_diff/plan.json` | criteria S1–S7 | all pass: GO, with a post-hoc caveat (the gain is a dose-lean correction) |
| `results/v2rl/critic_fix/offline/offline_plan.json` | offline gate | NO-GO; online training not run |
| `results/v2rl/structured_critic/structured_plan.json` | offline gate on confirmation cohort 8 | GO (73.7% vs 53.3% balanced accuracy) |
| `results/v2rl/structured_critic/online/canary_preregistration.json` | SHA-256 of 4 source files and 4 configs; canary criteria | canary passed; five-seed runs followed |

## 4. Hash records

| record | covers |
|---|---|
| `results/v2rl/bounded_k10/verification/baseline_manifest.json` | SHA-256 of 779 result files (pilot, κ = 10, history, coordinated and n-step studies), frozen before the 2026-11-15 engineering changes |
| `ARTIFACTS.sha256` | SHA-256 of every gitignored research artifact: 937 files, 1.59 GB (checkpoints, replay buffers, per-episode tables, logs). These files are not in git. |
| git tag `v2rl-snapshot-2026-11-20` | the exact code, configs, docs, gate records and summaries behind every v2 report |
| git tag `pmx-cohorts-2026-11-12` (commit `7ef2bc3`) | the `git_head` recorded by every v2 pre-registration. It contains the simulator and cohorts but **none** of the v2rl code those registrations cover. The registered code is identified only by the SHA-256 values inside each registration. |

### Hash-frozen files (do not edit)

The registrations above re-check these files at runtime. Changing a single byte, including by an automatic formatter,
makes the recorded verification impossible to replay.

- **Audit-cohort registration:** `scripts/v2rl_bounded_stats.py`, `scripts/v2rl_audit_cohort.py`,
  `configs/v2rl/pilot.yaml`, `results/v2rl/study_k10/tuned_baselines.json`.
- **Structured-critic canary registration:** `src/oncorl/v2rl/learners.py`, `counterfactual.py`, `train.py`,
  `config.py`; `configs/v2rl/structured_td3_k10.yaml`, `structured_matd3_k10.yaml`, `structured_td3_canary.yaml`,
  `structured_matd3_canary.yaml`.
- **Bounded canary registration:** `configs/v2rl/bounded_k10.yaml`.
- **Pinned by plan hashes** (`script_sha256` fields written when each study's plan was registered; added to this list
  on 2026-11-20):
  - `scripts/v2rl_structured_critic.py`, pinned by `results/v2rl/structured_critic/structured_plan.json`;
  - `scripts/v2rl_offline_critic_diff.py`, pinned by `results/v2rl/offline_critic_diff/plan.json`;
  - `scripts/v2rl_offline_critic.py`, pinned by the same plan's `base_script_sha256`.

  These hashes are recorded rather than re-checked at runtime by a gate, but changing the scripts would break the
  recorded match. The earlier plans of the offline-critic benchmark and the critic-fix study record script hashes that
  no longer match; that is documented, not corrected ([errata P1](errata.md#p1-scripts-modified-after-their-registered-plans)).
- **Pinned by `results/v2rl/structured_critic/structured_plan.json`:** the ten A1/C1 `best.pt` checkpoints (gitignored)
  and three cached critic datasets (`results/v2rl/offline_critic/dataset_rows.csv.gz`,
  `results/v2rl/offline_critic_diff/dataset_rows.csv.gz`, `results/v2rl/critic_fix/offline/confirmation_rows.csv.gz`).

`.gitattributes` (`* -text`) disables end-of-line conversion, so these bytes are identical in every checkout.

### Re-checking the hashes

**These checks run automatically** in `tests/test_frozen_files.py`, which is part of `python -m pytest`. It reads the
expected hashes from the registration records and covers:

- every file listed above;
- the 779-file baseline manifest;
- every present file in `ARTIFACTS.sha256`;
- the two documented mismatches, which must stay exactly as documented.

Tests that need gitignored artifacts are marked `requires_artifacts`. They are skipped when the files are absent, and
fail when a present file does not match its listed hash.

For a manual check, run this from the repository root. On a fresh clone without the gitignored artifacts, the 779-file
manifest and the ten checkpoints cannot be checked (they are reported as missing). The tracked frozen files can still
be checked.

```bash
python - <<'EOF'
import hashlib, json, pathlib
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
J = lambda p: json.loads(pathlib.Path(p).read_text())
a = J("results/v2rl/bounded_k10/audit_cohort/preregistration.json")
pairs = {"scripts/v2rl_bounded_stats.py": a["analysis"]["stats_module_sha256"],
         "scripts/v2rl_audit_cohort.py": a["analysis"]["this_script_sha256"],
         "configs/v2rl/pilot.yaml": a["episodes"]["environment_config_sha256"],
         "results/v2rl/study_k10/tuned_baselines.json": a["policies"]["rule_parameters_sha256"]}
pairs.update(J("results/v2rl/structured_critic/online/canary_preregistration.json")["sha256"])
c = J("results/v2rl/bounded_k10/canary/canary_preregistration.json"); pairs[c["config"]] = c["config_sha256"]
pairs.update(J("results/v2rl/structured_critic/structured_plan.json")["checkpoint_sha256"])
pairs["scripts/v2rl_structured_critic.py"] = J("results/v2rl/structured_critic/structured_plan.json")["script_sha256"]
d = J("results/v2rl/offline_critic_diff/plan.json")
pairs["scripts/v2rl_offline_critic_diff.py"], pairs["scripts/v2rl_offline_critic.py"] = d["script_sha256"], d["base_script_sha256"]
missing = [p for p in pairs if not pathlib.Path(p).exists()]
bad = [p for p, h in pairs.items() if p not in missing and sha(p) != h]
print(f"{len(pairs)} frozen/pinned files: {len(bad)} mismatched, {len(missing)} missing (gitignored artifacts)")
EOF
shasum -a 256 -c --quiet ARTIFACTS.sha256    # only where the ignored artifacts are present
```

## 5. Statistical conventions used in the reports

- **Tumour control (TC):** −log(SLD(189 d) / SLD(0)), from the simulator's true sum of lesion diameters.
- **DSN:** days with true ANC < 0.5 ×10⁹/L between day 0 and day 189, at 6-hour resolution.
- **Matched-toxicity tumour control (`adj`):** TC − F(DSN), where F is the frontier through the tuned ANC-titration
  rules. Since the audit, F is piecewise-linear through κ = 5, 10, 15 and 20; earlier it was a straight κ10–κ15 line
  ([E1](errata.md#e1-frontier-extrapolation)).
- **Uncertainty:** hierarchical bootstrap (patients with all their ANC-model rows together, crossed with seeds) and a
  seed-level t interval. A difference is called only if both exclude zero.
- **Power:** five seeds per arm. With a between-seed SD of 0.03–0.05, the minimum detectable raw TC effect is about
  0.07 (`docs/v2_rl_history_study_report.md`, Interpretation 5; `docs/v2_rl_coordinated_matd3_report.md` §7). Intervals
  that include zero are not evidence of equivalence.
