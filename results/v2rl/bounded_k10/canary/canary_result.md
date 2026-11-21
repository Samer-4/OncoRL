# Canary result: FAILED (pipeline halted)

registration `canary_preregistration.json` (sha256 1b5d57207cc6), seed 0, 1000 episodes, config `configs/v2rl/bounded_k10.yaml`

| criterion | rule | result |
|---|---|---|
| C1 | training completes the registered episodes; last.pt and best.pt parameters finite; the replay-integrity check of the preflight reports no problem on the canary's complete replay buffer | pass |
| C2 | actor gradients alive: in every 100-episode block of learning, the block mean of frac_zero_grad_oncology and of frac_zero_grad_toxicity is < 0.05, and every logged actor gradient norm is > 0 | pass |
| C3 | no saturation collapse: in every 100-episode block of learning, the mean share of batch requests >= 99 mg/m2 (frac_request_ge99) and the mean share of each actor's outputs with |a| > 0.999 are < 0.9 | pass |
| C4 | pre-activations bounded: mean frac_preact_gt5 of each actor over the last 200 episodes < 0.25 | pass |
| C5 | dual variable not pinned: lambda (mean over ANC configurations) at the last selection evaluation < 1.0 (cap 5.0) | pass |
| C6 | at least one of the selection evaluations (every 250 episodes) is feasible (selection DSN <= kappa) | **FAIL** |
| C7 | non-degenerate dosing: best.pt on validation patients 0-24 x 4 ANC models (clean; the checkpoint-selection patients) gives a share of administered doses >= 99 mg/m2 < 0.75 and a share of visits held < 0.5 | pass |
| C8 | dose responds to toxicity susceptibility: on the same episodes, the Spearman correlation between the per-episode mean administered dose and that patient/ANC model's fixed-100 DSN is < 0 (undefined or fewer than 20 dosed episodes counts as failure) | pass |
