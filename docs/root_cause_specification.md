# Root-cause investigation: specification of the corrective experiments

> **Simulation only.** Synthetic patients in a research simulator that is not clinically validated. Nothing here is a
> dosing recommendation or evidence about clinical safety or effectiveness.

- **Branch:** `research/root-cause-investigation`, from `4f20e1a`; `main` = `origin/main` = `58022d8` is untouched.
- **When written:** committed before any corrective experiment runs. The diagnostics (Phases 1–3) are not
  corrections and do not need pre-registration; their code and first results are in `ca5ece3`.
- **Code and outputs:** code in `src/oncorl/v2rl/contrib/rootcause/`, outputs in `results/studies/root_cause/`.

## 1. Evidence motivating the corrections (diagnostics already run)

| id | mechanism | status | evidence |
|---|---|---|---|
| D1 | The tumour value increases with dose (fixed timing). Every trained tumour critic's dose response is essentially random, so actors get no consistent signal to dose up to the feasibility boundary. | confirmed | closed form reproduces the simulator to 5e-15 (`environment/tumour_closed_form.csv`); learned critics: 49–59% of dose-grid steps increasing, argmax at 100 mg/m² in 11–32% of states (`identify/critic_dose_shape.csv`) |
| D1a | Every learner, and the tuned rule, under-doses patients who tolerate 100 mg/m² every cycle at zero severe days. | confirmed | tolerant pairs (37%): tumour-control loss against fixed 100 of 0.18 (rule), 0.15–0.18 (LXn), 0.28–0.30 (SAC), 0.24 (MASAC); report rows |
| D1b | In SAC, the gate does not cause the low doses: 100 mg/m² is gate-feasible in 94–97% of tolerant states, while the tumour critic peaks near 50 mg/m². | confirmed | checkpoint diagnostic (seeds 0–2) |
| D2 | SAC's tanh-Gaussian with target entropy −1 cannot place its deterministic action above 95.7 mg/m². | confirmed (analytic) | quadrature (report §M2); secondary to D1 (SAC's tolerant median dose is 66 mg/m²) |
| D3 | With the critic dose shape uninformative, the ceiling × fraction oncology specialist has no independent decision (its optimum is f = 1). | confirmed (analytic) plus intervention data | report §M2; `sac_full_scale` interventions |

## 2. Corrections

Each correction changes one major variable and keeps an unchanged reference control. Both act on the shared defect
D1. No new multi-agent formulation is proposed: the evidence (D3 and the M3 derivation) gives the oncology
specialist no independent decision.

### C1. Boundary actor on the existing checkpoints (evaluation only; no training)

**Change.** The trained actor is replaced, for evaluation only, by the largest request on a 0.5 mg/m² grid (5–100)
that the arm's own learned feasibility test accepts: P̂(s) + max(Q_C1, Q_C2)(s, a) ≤ B, with B = 10 days, in weeks
as trained. The tumour critic and actor are not used.
- If no dose is feasible, the request minimising the predicted DSN (including a hold, 0 mg/m²) is taken.
- For MASAC, the central toxicity critic and P̂ are used with the executed-dose action.

**Control.** The same checkpoint with its learned actor.

**Arms.** LXn (noise-trained lexicographic TD3), SAC, MASAC. Primary checkpoints, seeds 0–4.

**Data.** Development patients only: validation 25–99 × 4 ANC models, clean and medium (noise replicate 0). The
reporting patients 100–199 are not used.

**Hypothesis H1.** If the noisy tumour critic is the binding defect, the boundary actor raises matched-toxicity tumour
control (adj, polyline through the published tuned titration rules on the same episodes) against the learned actor.

**Predicted failure mode.** Q_C estimates future toxicity under the learned (lower-dosing) continuation, so the
boundary policy may exceed the patient budget more often.

**Measures:**
- adj, TC, DSN;
- share of patient-episodes with DSN > 10;
- prolonged severe neutropenia;
- tolerant-patient mean dose (mechanism check).

**Statistics.** Per arm, the contrast "boundary − learned" uses the canonical package: both intervals, seeds paired
(same seed family). The calling rule is the historical both-intervals rule.

**Decision.** H1 is supported for an arm if adj is called higher on medium noise. It counts as a safety regression if
the violation share is called higher by more than 0.05.

### C2. Boundary policy iteration (bounded training; single agent)

**Change.** LXn's actor and tumour critics are removed. The policy is the boundary rule of C1, applied to the
learner's own P̂ and twin Q_C:
- the Q_C target uses the boundary action at the next state (target critics, 21-point grid, hard maximum of the
  twins, as in LXn);
- behaviour adds Gaussian exploration noise (σ = 0.15 in action units, as LXn).

**Unchanged from LXn:**
- environment, observation, noise mixture and patient budget B = 10;
- P̂ and its pre-fit, critic architecture (256×256), learning rate 3e-4, τ 0.005, batch 256, buffer 200,000;
- 2 updates per step, warm-up 100 episodes, selection every 250 episodes on validation 0–24 (mixture), and the
  patient-level selection rule.

**Budget.** Seeds 0–2 × 1000 episodes. A debugging run (seed 99, 50 episodes) is not evidence.

**Control.** LXn seeds 0–2 restricted to its checkpoints at episodes 249–999, with the same patient-level rule
applied to those four checkpoints.

**Data.** Validation 25–99, clean and medium.

**Hypothesis H2.** Learning only the toxicity boundary, with the policy consistent with its own critic, matches or
exceeds LXn at matched toxicity, at the same training budget.

**Decision (screening level; 3 seeds, not confirmatory).**
- **Promising:** adj − control > 0 on medium and the violation share not higher by more than 0.05.
- **Not promising:** otherwise.

No 3000-episode campaign is launched in this sprint.

## 3. References that are not corrections

These are run on development patients (validation 25–49 × 4 ANC models) and used for the headroom questions only:
- the full-information oracle (privileged; greedy maximum feasible dosing, uniform budget release, global
  optimisation);
- the measured-information planner (particle belief from training patients; belief, prior-only and privileged
  variants);
- the richer rule frontier (generalised titration and nadir-proportional families tuned on training patients 0–99
  only).

## 4. Integrity

- **No sealed or reporting data:** no sealed test or audit cohort is accessed, and no reporting outcome is used for
  any choice.
- **Isolation:** each training run is one process with its own environment, generators, networks, optimisers, replay
  and output directory.
- **No changes to historical code or artifacts:** frozen learners, simulator dynamics and historical artifacts are not
  modified. The diagnostic replica is used only inside optimisers, and every reported number comes from `DosingEnv`
  or the bit-identical replica, validated in `environment/replica_validation.csv`.
- **Deviations** from this specification are listed in the report.
