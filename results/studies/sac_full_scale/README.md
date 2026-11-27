# results/studies/sac_full_scale

Outputs of the full-scale lexicographic SAC / multi-agent SAC experiment (research only; simulated patients).
Specification: [`docs/sac_full_scale_specification.md`](../../../docs/sac_full_scale_specification.md); report:
[`docs/sac_full_scale_report.md`](../../../docs/sac_full_scale_report.md). Reproduced by `scripts/sac_full_scale.sh`.

| path | content | in git |
|---|---|---|
| `parity/` | configuration parity audit (34 settings; the 11 that differ) | yes |
| `verification/arm_a_reuse.json` | Arm A reuse verification (configuration, completion, 93 artifact hashes, selection inputs, bit-identical 250-episode reproduction) | yes |
| `verification/s0_reproduction/seed_0/` | the reproduction run (configs, selection) | summaries yes, checkpoints/logs no |
| `smoke/` | 50-episode Stage 3 smoke runs of Arms B and C (seed 99), `smoke_summary.csv` | summaries yes, checkpoints no |
| `selection/` | the κ10 rule on the mixture selection set (identical to `lexmarl_k10/selection/`) | yes |
| `runs/<group>/seed_<k>/` | `screen_config.yaml`, `run_metadata.json`, `train_summary.json`, `selection.csv`, `selection_pls.csv`, `selection_choice.json` | yes |
| | `best.pt`, `last.pt`, `snapshots/ep_*.pt`, `last_buffer.npz`, `trainer_state.json`, `episodes.csv`, `updates.csv` | no (`ARTIFACTS.sha256`) |
| `eval/<group>/seed_<k>/` | evaluation of the primary checkpoint (validation 100–199 and 25–99), `@last` and `@hist` (validation 100–199), clean and medium: rows, `run_metadata.json`, `post_done.json` | rows: no |
| `counterfactual/s3_lex_masac_stage3/seed_<k>/` | specialist replacements (oncology := ceiling, toxicity := 100), validation 100–199, clean and medium | rows: no |
| `probe/` | critic dose-direction probe: per-seed rows (no), pairs, summary, paired differences (yes) | partly |
| `report/` | tables, figures, primary family, claims, `summary.json` | yes |
| `resources.csv`, `resources_post.csv`, `resources_probe.csv`, `launcher_summary.json` | launcher resource logs (training; post-processing and probe campaigns) and job records | yes |
| `thermal.csv` | `pmset -g therm` and the free-memory level every 60 s during the campaigns | yes |
| `gates.json` | pre-training gate record | yes |
| `logs/` | stdout logs (`campaign_post.log` and `campaign_post2.log`: the two post-processing campaigns) | no |
| `ARTIFACTS.sha256` | SHA-256 of every gitignored file above | yes |

Groups: Arm B `s1_lex_sac_stage3`, Arm C `s3_lex_masac_stage3`. Arm A (`lex_noise_k10`) lives in
`results/studies/lexmarl_k10/` and is reused unchanged. Evaluation groups: `<group>` (patient-level rule),
`<group>@last`, `<group>@hist` (only where the historical rule picks a different checkpoint), `<group>~<intervention>`.
