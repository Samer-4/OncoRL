# results/studies/lexmarl_k10

Outputs of the lexicographic multi-agent study (research only; simulated patients). Specification:
[`docs/lexmarl_specification.md`](../../../docs/lexmarl_specification.md); report:
[`docs/lexmarl_report.md`](../../../docs/lexmarl_report.md). Reproduced by `scripts/lexmarl_k10.sh`.

| path | content | in git |
|---|---|---|
| `runs/<arm>/seed_<k>/` | `lexmarl_config.yaml` or `config.yaml` (K4), `run_metadata.json` (provenance), `train_summary.json`, `selection.csv`, `selection_pls.csv`, `selection_choice.json` (both selection rules), `selection_patient_metrics.csv` (K4) | yes |
| | `best.pt`, `last.pt`, `snapshots/ep_*.pt`, `last_buffer.npz`, `trainer_state.json`, `episodes.csv`, `updates.csv` | no (`ARTIFACTS.sha256`) |
| `runs/<arm>/selection_summary.csv` | per-seed choices of both rules | yes |
| `selection/` | rule metrics on the selection sets, the patient-level rule applied to the ANC-first logs, LX reproduction checks | yes |
| `eval_parts/<arm>/` | evaluation rows (`episodes.csv`, `visits.csv.gz`) and `run_metadata.json` | rows: no; metadata: yes |
| `counterfactual/<arm>/` | specialist-replacement evaluations | rows: no; metadata: yes |
| `probe/` | critic dose-direction probe: pairs, summary, differences, metadata | yes, except `probe_rows.csv` |
| `prelaunch/` | the 400-episode pre-launch runs (seed 99) of spec §12 and amendment A1 | configs and selection logs only |
| `report/` | statistics tables, patient-level tables, specialist diagnostics, counterfactuals, flags, frontier sensitivity, figures, `hypotheses.json`, `summary.json` | yes |
| `logs/` | stdout logs of every stage | no |
| `ARTIFACTS.sha256` | SHA-256 of every gitignored file above (`scripts/lexmarl_k10.sh manifest`) | yes |

Arm labels:
- K4 = `td3_k4` (primary checkpoint: historical rule, group `td3_k4@hist`; patient-level rule `td3_k4`);
- LX = `lex_clean_k10`; LXn = `lex_noise_k10`; MA = `lmatd3_clean_k10`; MAn = `lmatd3_noise_k10`; SDC = `sdc_clean_k10`.

Group suffixes: `@hist` is the historical-rule checkpoint where it differs from the primary one, `@last` is last.pt, and
`~<variant>` is a specialist counterfactual. Comparators were not re-run: A1, A2, C1 and the rules are read from
`results/v2rl/structured_critic/online/eval`, and LXh from `results/studies/anc_first_k10/eval_parts/lex_k10`.
