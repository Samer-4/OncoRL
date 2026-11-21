# Preflight report (2026-11-15 21:24)

config `configs/v2rl/bounded_k10.yaml` · git HEAD `7ef2bc32afa6dbfda7cd14dc9541a31d5b431192` (plus uncommitted working-tree changes) · **ALL GATES PASSED**

| gate | check | result | seconds |
|---|---|---|---|
| 1 | historical result files unchanged (frozen SHA-256 manifest) | pass | 13.7 |
| 1 | saved evaluations reproduce (original TD3 / coordinated checkpoints, tuned titration rule) | pass | 230.3 |
| 1 | original training runs reproduce value by value from their saved configs | pass | 244.1 |
| 2 | actions, requested doses, losses, targets, gradients and parameters finite; doses in range unguarded | pass | 0.2 |
| 2 | derivatives (analytic / autograd / finite differences) agree; interior actor gradients non-zero | pass | 2.9 |
| 2 | mandatory ANC holds enforced for every ANC model; sub-minimum requests are holds | pass | 2.4 |
| 3 | replay buffers of the original runs: rewards, discounts, intervals, chaining, actions and holds | pass | 0.2 |
| 3 | historical n = 1 learners bit-for-bit unchanged; reward telescoping; n-step identity | pass | 9.8 |
| 4 | simulator biology, observation construction and measured timing unchanged | pass | 19.8 |
| 4 | no privileged, future or analysis-only information reaches either actor; test cohort unreachable | pass | 3.8 |
| 5 | rollouts complete for every ANC model and noise level | pass | 1.3 |
| 5 | small training run: updates, checkpoints, bit-identical resume, replay integrity, reproducible eval | pass | 10.4 |

Details for every check: `preflight_report.json`.
