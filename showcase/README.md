# OncoRL showcase: developer notes

This folder holds the public-facing demo **OncoRL — The Chemotherapy Dosing Race**. It is research simulation
only: synthetic patients and non-clinically-validated models, and not for medical decisions.

**Research documentation.** The studies behind the displayed strategies, with their full results, uncertainty and
caveats, are indexed in [`../docs/research/index.md`](../docs/research/index.md) (see S14 and S15). The project
overview is the root [`README.md`](../README.md).

| path | role | deployed? |
|---|---|---|
| `huggingface_space/` | the self-contained Hugging Face Space: `app.py`, `population.py` (Population Overview aggregation), `README.md` (Space frontmatter), `requirements.txt`, `assets/style.css`, `data/`, `tests/` | yes |
| `export_demo_data.py` | regenerates `huggingface_space/data/` from the frozen policies and the unchanged simulator (needs the research environment with PyTorch) | no |
| `dev/ui_check.py` | browser check of a running app (Playwright driving the local Google Chrome) | no |
| `dev/screenshots/` | screenshots from the last UI check | no |
| `.venv/` | local environment for the app (Gradio) and the dev tools; not in git | no |

## Regenerate the demo data

From the repository root, with the research environment:

```bash
.venv/bin/python showcase/export_demo_data.py      # about 1.5 minutes on 8 processes
```

**What the exporter does.**
1. Loads the frozen strategies, read only:
   - the tuned titrate-κ10 rule (`results/v2rl/study_k10/tuned_baselines.json`);
   - TD3 with the structured critic, seeds 0–4 (`results/v2rl/structured_critic/online/td3s_clean_k10`);
   - coordinated MATD3 n = 1, seeds 0–4 (`results/v2rl/coordinated_k10/matd3_seq-adj20_clean_k10`).
2. **Verifies first.** It re-runs 120 saved research evaluation episodes (validation patients 100–104, rule and seed
   0) through the same tracing code. It aborts on any mismatch with the saved rows.
3. **Selects demo patients without looking at any strategy.**
   - It draws a pool of 60 new synthetic patients (`draw_patient(20261112, "showcase_demo", cohort_index=10, i)`;
     research cohorts use 0–9; the test cohort, index 2, is never built).
   - It simulates them only under a fixed 100 mg/m² reference schedule.
   - It keeps the first 4 by index in each tumour-sensitivity tertile, using validation-cohort cut points.
4. **Runs the demo rollouts.** 12 patients × 4 ANC models × 2 noise levels × (rule + 5 TD3 + 5 MATD3 seeds), 1,056
   deterministic rollouts. A read-only hook records the simulator's 6-hourly true ANC and tumour size.
5. **Validates every episode** against the environment's own outcome definitions:
   - DSN, longest severe run, prolonged-severe flag, nadir and tumour control;
   - doses, hold reasons and visit spacing;
   - lab and scan values;
   - the same patient baseline for every strategy.
6. **Writes the outputs:**
   - `data/demo_data.json.gz` (about 3.6 MB; schema below);
   - `data/provenance.json` (code revision and file hashes, checkpoint hashes, seeds, simulator settings, export
     timestamp and verification summary).

**Selection history.** An earlier export used the first 10 draws. It contained no low-sensitivity tumour, so it did
not cover the response profiles, and it was replaced by the stratified rule above. The provenance records this.

### Data schema (`schema_version` 1)

- `patients[]`: `id` (P01…), `patient_id` (`showcase_demo-000NN`), and the research `labels` per ANC model.
  - The labels are toxicity susceptibility and tumour sensitivity under the fixed-100 reference schedule.
  - They are simulator-derived, educational only, and never a policy input.
- `episodes["P|anc_model|noise|policy|seed"]` (seed `-` for the rule):
  - **time series** on a 0.25-day grid (757 points, days 0–189): `anc_true` (×10⁹/L), `sld_true` (mm);
  - `severe_intervals`: [start, end) days counted as severe neutropenia;
  - **events**:
    - `labs`: `[day, measured ANC or null if missing, interim flag]`;
    - `scans`: `[day, true SLD, observed SLD or null]`;
    - `visits`: `day`, `request`, `dose`, `status` (`given` / `mandatory_hold` / `requested_hold`),
      `anc_measured`, `anc_true`, and for MATD3 `d_tox` and `d_adj`;
  - `outcome`: the environment's outcome dict (`tumour_control`, `pct_change_d189`, `dsn_days`,
    `longest_severe_run_days`, `prolonged_severe`, `cum_dose`, `n_doses`, `forced_holds`, `requested_holds`, …);
  - `baseline`.
- `research_findings`: verified population results copied from the saved research report tables, with their hashes.
- `provenance`, `definitions`, `units`.

## Population Overview (default tab)

`population.py` computes the population view at app start-up (about 0.4 s) from the same cached episodes. It runs no
simulation.

**Aggregation.**
- **Scenario.** A scenario is one patient × ANC model × lab condition: 12 × 4 × 2 = 96, identical for every strategy.
- **Seeds.** The 5 seed episodes of a learned strategy are averaged within each scenario first. The deterministic rule
  has exactly one episode per scenario.
- **Average.** The unweighted mean of the 96 scenario values (the design is balanced).
- **Trajectories.** They use the cache's common 6-hour grid, with no interpolation.
  - Tumour size is normalised per scenario.
  - Mean ANC is an arithmetic mean.
  - The severe-neutropenia share uses the export's `severe_intervals`; its area equals the mean DSN.
  - Cumulative dose is a step function of administered doses only.
- **Uncertainty.** A pointwise 95% percentile bootstrap: 2,000 replicates, seed 20261116.
  - Patients are resampled as clusters of 8 scenarios.
  - The 5 seeds are resampled per learned strategy; the rule is resampled over patients only.
  - ANC models and lab conditions are fixed.
  - This mirrors `scripts/v2rl_bounded_stats.py`.
  - It is descriptive and is not a significance test.

**Data note.** Visit doses are cached to 3 decimals, while the summary's total dose is the environment's
full-precision `cum_dose`. The cumulative-dose curve's final point can therefore differ from the summary by less than
0.01 mg/m².

## Run, test and check locally

```bash
uv venv showcase/.venv --python 3.10
uv pip install --python showcase/.venv/bin/python -r showcase/huggingface_space/requirements.txt pytest
cd showcase/huggingface_space
../.venv/bin/python app.py                 # http://127.0.0.1:7860
../.venv/bin/python -m pytest -q tests     # 32 tests: data integrity, aggregation, app behaviour
```

**Optional browser check** (Playwright drives the installed Google Chrome; there is no browser download):

```bash
uv pip install --python showcase/.venv/bin/python playwright
GRADIO_SERVER_PORT=7861 showcase/.venv/bin/python showcase/huggingface_space/app.py &
showcase/.venv/bin/python showcase/dev/ui_check.py --url http://127.0.0.1:7861 --out showcase/dev/screenshots
```

It checks:
- **Population Overview:** it is the default tab, and the caption and summary are present. The four charts render, with
  a "Day N" hover title. "Show variability" adds and removes the per-patient lines, and the breakdown regroups.
- **Explore One Patient:** playback keeps all three panels on one day, pause holds, the slider scrubs, and restart
  works. The patient selector and the Advanced Research Settings (ANC model, lab condition) re-render every card, and
  day 189 shows the summaries. Leaving the tab pauses playback.
- **Phone:** at 390 px the page lays out at the phone's own width, and the tiles, charts and cards stack. The check
  compares the layout width itself, because a mobile browser zooms out on overflow, which would hide a scroll-width
  overflow.
- **Console:** there are no errors.

**Gradio 6 CSS note.** Gradio scopes custom CSS under `.contain`. Only top-level rules that name `.gradio-container`
also reach Gradio's own outer wrappers; rules inside media queries never do. `assets/style.css` therefore sets the
outer gutters with fluid `clamp()` widths.

## Deployment (2026-11-16): public static Space

**Live:** https://huggingface.co/spaces/Samer17/OncoRL-Chemotherapy-Dosing (direct:
https://samer17-oncorl-chemotherapy-dosing.static.hf.space). The SDK is `static`; there is no server, and it is free.

**Why static.** Hugging Face now requires a PRO plan to host Gradio or Docker Spaces on free CPU (HTTP 402 on
create). Gradio-Lite (in-browser Python) is not an option either. Its newest release is 5.45.0, there is no Gradio 6
version, and its installer fails today on a `huggingface-hub` version conflict.

**The static build** (`showcase/static_space/`, generated; upload this folder):

```bash
showcase/.venv/bin/python showcase/build_static_space.py        # rebuild static_space/ from the reference app
showcase/.venv/bin/python showcase/dev/static_equivalence.py    # JS race vs Python render(): 4,516 frames
python3 -m http.server 8766 --directory showcase/static_space   # preview at http://127.0.0.1:8766/
showcase/.venv/bin/python showcase/dev/static_ui_check.py --url http://127.0.0.1:8766/ --out showcase/dev/screenshots_static
```

- **Sources** (in `showcase/static_src/`): `index.template.html`, `race.js` (the JavaScript port of the race),
  `app.js`, `static.css`, `README.md` (Space YAML, `sdk: static`, `license: mit`) and `LICENSE`.
- **Copied unchanged from `huggingface_space/`:** the code, tests, styles, dataset and provenance, checked by SHA-256.
- **Generated by the reference app's own functions:** the overview (`data/overview.json`), the constants
  (`data/ui.json`) and every text block in `index.html`.
- **Checks before release:**
  - `static_equivalence.py`: identical texts and chart data within 1e-12 across all 480 scenarios. Planted defects
    are caught, so the check is not vacuous.
  - `static_ui_check.py`: both tabs, the toggle, the breakdown, the selectors and playback, the 390 px phone layout,
    and no console errors.
  - The privacy scan was clean.
- **Live checks:**
  - The Hub copy is byte-identical to the build.
  - The served files are identical, except that the host adds preview meta tags to `index.html` and renders
    `README.md`.
  - `static_ui_check.py` passed against the live URL, and spot checks of live frames equal `app.render()`. The
    screenshots are in `dev/screenshots_live/`.

**Updating.** Rebuild and re-run both checks, then upload:
`hf upload Samer17/OncoRL-Chemotherapy-Dosing showcase/static_space . --repo-type space`.

## Publishing the Gradio version instead (needs a PRO plan)


Nothing has been uploaded. When approved:

1. Create a Gradio Space on huggingface.co (CPU basic is enough). Decide the visibility and a licence; no `license:`
   field is set yet.
2. Upload the contents of `showcase/huggingface_space/` only, never the research results, checkpoints or the
   `.venv`. For example, with the Hugging Face CLI logged in:
   `hf upload <user>/<space> showcase/huggingface_space . --repo-type space --exclude "__pycache__/*" --exclude ".pytest_cache/*"`
   (the CLI does not necessarily read `.gitignore`, so the local caches are excluded explicitly).
   - The CLI handles the binary `data/demo_data.json.gz` automatically.
   - With plain git, track `*.gz` with Git LFS or Xet first, because the Hub stores binary files that way.
3. The Space installs `requirements.txt` (Gradio, plus numpy, which Gradio already depends on) and runs `app.py`. It
   needs no PyTorch, GPU, secrets or network access at run time.
