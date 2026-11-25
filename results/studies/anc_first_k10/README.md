# results/studies/anc_first_k10

Outputs of the ANC-first study (research only; simulated patients). The specification is in
[`docs/anc_first_k10_specification.md`](../../../docs/anc_first_k10_specification.md) and the report in
[`docs/anc_first_k10_report.md`](../../../docs/anc_first_k10_report.md). It is reproduced by `scripts/anc_first_k10.sh`.

| path | content | in git |
|---|---|---|
| `runs/<arm>_k10/seed_<k>/` | `arm_config.yaml`, `run_metadata.json` (provenance), `train_summary.json`, `selection.csv`, `shield_fits.csv` (shield) | yes |
| | `best.pt`, `last.pt`, `last_buffer.npz`, `trainer_state.json`, `episodes.csv`, `updates.csv` | no (`ARTIFACTS.sha256`) |
| `arm_d_selection/` | arm D's Δ_up selection on train patients 0–99 (per seed, summary, frontier, selected value) | yes |
| `eval_parts/<group>/` | evaluation rows (`episodes.csv`, `visits.csv.gz`) and `run_metadata.json` | rows: no; metadata: yes |
| `rules_grid/` | post-hoc evaluation of the 24-rule titration grid | rows: no; metadata: yes |
| `probe/` | critic dose-direction probe: pairs, summary, paired differences, metadata | yes, except `probe_rows.csv` |
| `report/` | statistics tables, patient-level tables, diagnostics, figures, trajectory cases, `summary.json` | yes |
| `logs/` | stdout logs of every stage | no |
| `ARTIFACTS.sha256` | SHA-256 of every gitignored file above (`scripts/anc_first_k10.sh manifest`) | yes |

Arm labels:
- LX = `lex_k10`
- PC = `pcc_k10`
- SC = `sep_k10`
- SH = `shield_k10`
- SD = `td3_stable_k10`, the rate limit on the original TD3 checkpoints. `td3s_stable_k10` and
  `matd3_seq_stable_k10` are secondary diagnostics.

Comparators were not re-run. A1, A2, C1 and the rules are read from
`results/v2rl/structured_critic/online/eval`.
