# OncoRL showcase: developer notes

The public demo **OncoRL: learning to personalize chemotherapy dosing** is a static Hugging Face Space
(<https://huggingface.co/spaces/Samer17/OncoRL-Chemotherapy-Dosing>, direct app
<https://samer17-oncorl-chemotherapy-dosing.static.hf.space>). The URL is printed on the research poster: never
rename the Space. Research simulation only; synthetic patients; not for treatment decisions.

There is no server, Gradio, Docker, GPU or live inference. The browser replays cached outputs of the unchanged
research simulator and renders the frozen population tables.

## Layout

| path | role | deployed |
|---|---|---|
| `export_demo_data.py` | rolls out the frozen policies on the showcase cohort, verifies, writes `data/` (needs the research `.venv` with PyTorch, numba) | no |
| `export_population.py` | copies the frozen S22/S21 research tables into `data/population.json` (standard library) | no |
| `data/` | generated, committed: `manifest.json`, `patients.json`, `population.json`, `episodes/<policy>/<anc>__<noise>.json.gz` + `provenance.json` | yes (copied) |
| `static_src/` | the front end: `index.html`, `css/app.css`, `js/{app,data,explorer,population,util}.js`, `fonts/`, Space `README.md` + `LICENSE` | yes (copied) |
| `build_static_space.py` | assembles `static_space/` and checks it (standard library) | no |
| `static_space/` | the generated deployable folder (upload exactly this) | yes |
| `tests/test_showcase_data.py` | data, provenance, population and build integrity tests (pytest) | no |
| `dev/static_ui_check.py` | browser check of the built page (Playwright + local Chrome) | no |
| `huggingface_space/`, `dev/ui_check.py` | the v1 Gradio reference app (2026-11-16) and its browser check; frozen, not deployed (Gradio Spaces need PRO) | no |

## The data

**Showcase cohort** (unchanged since v1; ledger index 10, never research evidence):
`draw_patient(20261112, "showcase_demo", cohort_index=10, i)`. The first 60 valid draws are simulated only under a
fixed 100 mg/m² reference schedule. Each draw's tumour drug sensitivity (mean day-189 tumour control over the four
ANC models, clean labs) is placed in the tertiles of the same quantity on validation patients 100-199, and the first 4
draws by index per tertile are kept (P01-P12). No strategy outcome and no research test cohort is used.

**Labels shown on the page** (never policy inputs):
- tumour response high / intermediate / low: the selection stratum above;
- *susceptible to neutropenia* vs *tolerates treatment better*: the S22 subgroup definition, i.e. more than 10
  severe-neutropenia days under 100 mg/m² at every visit on the same episode key (patient, ANC model, noise). It is
  computed per ANC model and noise level. The v1 tertile labels are kept in `patients[].labels` but are not this
  definition and are not shown.
- **Default patient:** the first patient by draw index who is susceptible under Hansson 2010, medium noise
  (policy-independent; recorded in `manifest.default_patient`).

**Policies** (`POLICIES` in `export_demo_data.py`; identifiers are distinct, and the earlier ANC rule is never the
S22 rule):

| id | strategy | source | seeds |
|---|---|---|---|
| `blx` | Bayesian LexTD3 (final) | S22 pre-registration `results/studies/bayes_lex/test/preregistration.json` (patient-level checkpoint rule) | 0-4 |
| `lxn` | LexTD3 (noise-aware) | same pre-registration (lexmarl runs) | 0-4 |
| `rule_opt` | optimized dosing rule `T_s90_d30_u20_th1.5` (TN κ = 10, the S22 and S21 comparator) | `extbench.rules.comparator_group()` | none |
| `btd3`, `td3n`, `td3c` | Bayesian TD3, noise-trained TD3, clean-trained TD3 | same pre-registration (historical `best.pt` rule for TD3) | 0-4 |
| `rtd3`, `oc_n`, `oc_nn`, `mcts_t`, `mcts_g` | S21 literature-inspired adaptations | `extbench.arms.specs` (Stage 2 choices; MCTS offline tables; NTNOC library) | RTD3 0-4; others none |
| `rule_anc`, `td3s`, `matd3` | earlier research agents (v1 showcase) | v1 sources | rule none; 0-4 |

Every checkpoint's SHA-256 is checked against the pre-registration before any rollout (and S22 BLX/BTD3/TD3n
against `selection/checkpoint_choices.csv`). The Bayesian arms run their real causal `BeliefTracker` through the S22
evaluation policy (`bayeslex.evaluate.build_policy`, the S22 evaluation loop); the 16 belief features of every
decision and the posterior predictive of each administered dose are exported (`visits[].belief`, `visits[].pred_exec`).

**Verification at export** (the export aborts on any failure):
1. *Reproduction:* saved research episodes are re-run through the exporter and compared with the saved outcomes and
   every saved per-visit value (belief features included): S22 validation patients 100-102 × 4 ANC models ×
   clean/medium at seed 0 for every S22 policy; the v1 saved rows for the earlier tier, plus every regenerated v1
   episode compared byte for byte with the v1 cache; S21 validation rows for RTD3 and optimal control. Tree search was
   only ever evaluated on S21 held-out cohort 11, so its first two saved episodes are re-run as a loader check only.
   Wall-clock fields are excluded.
2. *Validation of every episode* (`_validate`): DSN, longest run, prolonged flag, nadir and tumour control re-derived
   from the 6-hour trace equal the environment's outcome; doses, hold reasons, visit spacing, labs and scans; finite
   values; severe intervals sum exactly to DSN.
3. *Identical baselines* for every strategy on a scenario (patient, ANC model, noise).

**Schema.** Each shard is schema-v1 episodes (`anc_true`, `sld_true` on the 0.25-day grid, 757 points;
`severe_intervals`; `labs`; `scans`; `visits`; `outcome`; `baseline`) plus a header (policy, setting, cohort,
patients and their digest) and per-episode `meta`. `manifest.json` (schema 2) indexes shards with SHA-256, sizes and
seeds, and carries patients, labels, definitions, the simulator configuration, baselines and each policy's
verification summary. Keys: `patient|anc_model|noise|policy|seed` (`-` for deterministic strategies).

**The browser** (`js/data.js`) loads one shard per policy and setting on demand, verifies its SHA-256 (in secure
contexts), its header, patient identities, grid, finite values and severe-day sums, and refuses anything that fails.
Day-189 numbers always come from the outcome record; the panels and the table share one function (`metrics`).

## Regenerate, build, test

```bash
.venv/bin/python showcase/export_demo_data.py --tier final --tier earlier --tier external   # about 30 min on 6 cores
python3 showcase/export_population.py
python3 showcase/build_static_space.py
python3 -m pytest -q showcase/tests
python3 -m http.server 8766 --bind 127.0.0.1 --directory showcase/static_space               # preview
showcase/.venv/bin/python showcase/dev/static_ui_check.py --url http://127.0.0.1:8766/ --out showcase/dev/screenshots_static
```

Exports are byte-reproducible (gzip mtime 0); `--tier` can be run separately, and `--manifest-only` rebuilds the
manifest from the per-policy provenance.

## Deployment (static SDK; keep the URL)

Only after the local build passes the tests and the browser check, and with the owner's approval:

```bash
# rollback point: record the live revision first
curl -s https://huggingface.co/api/spaces/Samer17/OncoRL-Chemotherapy-Dosing | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])"
hf upload Samer17/OncoRL-Chemotherapy-Dosing showcase/static_space . --repo-type space \
  --commit-message "Bayesian LexTD3 showcase" \
  --delete "app.py" --delete "population.py" --delete "requirements.txt" --delete "assets/*" --delete "tests/*" \
  --delete "data/demo_data.json.gz" --delete "data/overview.json" --delete "data/provenance.json" --delete "data/ui.json" \
  --delete ".gitignore"
```

The `--delete` patterns remove the v1 files that the new build no longer contains (an upload alone never deletes).
`.gitattributes` on the Hub is kept. Afterwards: re-run `dev/static_ui_check.py` against the direct app URL, compare
the served files with `static_space/build_manifest.json`, and check the poster URL on a phone. Rollback: re-upload the
recorded revision (`hf download ... --revision <sha>` then upload), or revert the commit on the Hub.

Revision before the Bayesian LexTD3 release: `7c15e5ce0536722d0b1d807d14e86acfc38732a7` (2026-11-16).
