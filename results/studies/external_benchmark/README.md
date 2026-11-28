# results/studies/external_benchmark

Outputs of the external literature benchmark (research only; simulated patients).

- Specification (pre-registered): [`docs/research/external_benchmark_specification.md`](../../../docs/research/external_benchmark_specification.md)
- Literature extraction: [`docs/research/external_benchmark_literature.md`](../../../docs/research/external_benchmark_literature.md)
- Report: [`docs/research/external_benchmark_report.md`](../../../docs/research/external_benchmark_report.md)
- Reproduce with `scripts/external_benchmark.sh <step>`.

| path | content | in git |
|---|---|---|
| `smoke/` | Stage 1: every arm on 2 development patients (8 episodes each), with constraint checks | yes |
| `mcts/` | Offline UCT tables of the Maier adaptation (grade objective; common objective μ = 0.05, 0.2), with construction metadata | metadata yes; `*.pkl` no |
| `optctrl/` | Nominal optimal-control plan; NTNOC library of 1000 oracle trajectories of training patients | plan yes; library no |
| `stage2/` | Recurrent TD3 tuning runs (C0–C3 × 2 seeds × 1000 episodes), MCTS μ / budget screening on development patients, `choices.json`, `rtd3_winner.yaml` | summaries, configs and selection logs yes; checkpoints and raw rows no |
| `runs/rtd3`, `runs/ff` | Full-scale recurrent TD3 and feed-forward control (5 seeds × 3000 episodes) | configs, selection logs and summaries yes; checkpoints, buffers and raw logs no |
| `eval/<arm>/<set>_<noise>/seed_<k>/` | Patient-level evaluation shards (`episodes.csv`, `visits.csv.gz`) | no (hashed in `ARTIFACTS.sha256`) |
| `heldout/preregistration.json` | Freeze manifest of the one-shot held-out cohort (checkpoint, artefact and code hashes; cohort hash) | yes |
| `report/` | Arm tables, contrasts (Bonferroni family), per-seed results, subgroups, compute tables, completion status, figures | yes |
| `trackb/` | Track B (AhnChemoEnv setting 4): recurrent TD3 with and without the reward input | summaries yes; checkpoints no |
| `logs/` | stdout logs | no |
| `ARTIFACTS.sha256` | SHA-256 of every gitignored file above | yes |

Patient sets:

- **training:** train cohort (index 0);
- **selection:** validation 0–24;
- **development:** validation 25–99;
- **validation:** validation 100–199;
- **held-out:** the new cohort 11 `external_benchmark_test`, patients 0–199, evaluated once after the freeze.

The ledger's `test` cohort (index 2) is never built.
