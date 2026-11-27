# results/studies/screening_stage1

Outputs of the Stage 1 architecture screening (research only; simulated patients). Specification:
[`docs/screening_specification.md`](../../../docs/screening_specification.md); report:
[`docs/screening_report.md`](../../../docs/screening_report.md). Reproduced by `scripts/screening_stage1.sh`.

| path | content | in git |
|---|---|---|
| `runs/<group>/seed_<k>/` | `screen_config.yaml` or `lexmarl_config.yaml`, `run_metadata.json`, `train_summary.json`, `selection.csv`, `selection_pls.csv`, `selection_choice.json` | yes |
| | `best.pt`, `last.pt`, `snapshots/ep_*.pt`, `last_buffer.npz`, `trainer_state.json`, `episodes.csv`, `updates.csv` | no (`ARTIFACTS.sha256`) |
| `eval/<group>/seed_<k>/` | screening evaluation of every checkpoint (validation 25–99, clean and medium): rows, `run_metadata.json`, `post_done.json` | rows: no |
| `counterfactual/<group>/seed_<k>/` | specialist interventions (oncology := ceiling, toxicity := 100) for S3–S6 | rows: no |
| `probe/<sandbox>/` | critic dose-direction probe (pairs, summary) | yes, except `probe_rows.csv` |
| `stage0/` | controlled-problem results and the 50-episode smoke runs (seed 99) | summaries yes, checkpoints no |
| `selection/` | the κ10 rule on the mixture selection set (trivial-safety threshold) | yes |
| `gates.json` | gate record (no sandbox invalid) | yes |
| `report/` | tables, learning curves, classification, figures, `summary.json` | yes |
| `resources.csv`, `launcher_summary.json` | launcher resource log and job records | yes |
| `logs/` | stdout logs | no |
| `ARTIFACTS.sha256` | SHA-256 of every gitignored file above | yes |

Sandbox groups: S0 `s0_lex_td3`, S1 `s1_lex_sac`, S2 `s2_lex_ppo`, S3 `s3_lex_masac`, S4 `s4_lex_mappo`,
S5 `s5_lex_maddpg`, S6 `s6_lex_matd3`. Evaluation groups are `<group>@ep_XXXX` (one per checkpoint) and
`<group>~<intervention>`.
