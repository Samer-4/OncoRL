# TD3 in OncoRL

This document explains Twin Delayed Deep Deterministic Policy Gradient (TD3; Fujimoto, van Hoof &
Meger, ICML 2018, PMLR 80:1587–1596, arXiv:1802.09477) as implemented in
`src/oncorl/agents/td3.py`, and how it interacts with the upstream AhnChemoEnv.

## 1. What problem TD3 is solving here

| RL object | In AhnChemoEnv (see `docs/mathematical_model.md`) |
|---|---|
| hidden state | normal cells *N*, tumour cells *T*, immune cells *I*, drug *B*, plus this patient's 16 sampled parameters and *N₀*, *T₀* |
| observation *o_t* | `[T, I, B]`, possibly noisy, clipped, or a carried-forward stale value (setting-dependent) |
| action *a_t* | dose rate *u_t* ∈ [0, 1], held for 6 hours |
| reward *r_t* | *N_t/N₀ − T_t/T₀ − u_t*, or −100 when the patient dies |
| termination | *N_{t+1}* < 0.7 *N₀* (death) |
| truncation | 600 steps (150 days) |

Because *N* and the patient parameters are hidden, this is a **POMDP**. The baseline TD3 deliberately
uses a *memoryless* policy *a = μ_φ(o)* and critics *Q_θ(o, a)*. It treats the current observation
as if it were the state. That is a simplification, not a property of the environment, and it limits
what any memoryless policy can achieve in the noisy, missing-data and heterogeneous-patient settings.

TD3 maximises the expected **discounted** return E[Σ_t γ^t r_t] with γ = 0.99, which gives an
effective horizon of about 1/(1 − γ) = 100 steps ≈ 25 days. Results are reported as the
**undiscounted** episode return, the same metric used by DTR-Bench.

## 2. Starting point: deterministic policy gradient (DDPG)

An actor *μ_φ* maps observations to actions. A critic *Q_θ* estimates the action value. The critic is
trained by temporal-difference regression, and the actor follows the deterministic policy gradient:

$$
\nabla_\phi J(\phi) \approx \mathbb{E}_{o \sim \mathcal{D}}\Big[\nabla_a Q_\theta(o, a)\big|_{a=\mu_\phi(o)}\,\nabla_\phi \mu_\phi(o)\Big].
$$

With function approximation, maximising over a learned *Q* produces a systematic **overestimation
bias**. TD errors also accumulate through bootstrapping. Both make DDPG brittle. TD3 adds three
fixes.

## 3. TD3's three modifications

Given a minibatch of transitions (*o, a, r, o′, d*) drawn uniformly from the replay buffer 𝒟:

**(1) Target policy smoothing.** Evaluate the target at a noisy target action:

$$
\tilde a' = \operatorname{clip}\!\Big(\mu_{\phi'}(o') + \operatorname{clip}(\epsilon, -c, c),\, -1,\, 1\Big),\qquad \epsilon \sim \mathcal{N}(0, \tilde\sigma^2).
$$

This regularises the critic: similar actions should have similar values. It stops the actor from
exploiting narrow, erroneous peaks of *Q*.

**(2) Clipped double-Q learning.** Keep two *independent* critics *Q_θ₁*, *Q_θ₂* and their target
copies, and bootstrap from the smaller of the two target estimates:

$$
y = r + \gamma\,(1 - d)\,\min_{i=1,2} Q_{\theta_i'}(o', \tilde a').
$$

Both critics regress onto the same target:

$$
\mathcal{L}(\theta_i) = \mathbb{E}\big[(Q_{\theta_i}(o, a) - y)^2\big],\qquad i = 1, 2.
$$

Taking the minimum counteracts the overestimation bias, at the price of a mild underestimation bias.

**(3) Delayed policy updates.** The actor and all target networks are updated only once every
*d_π* critic updates (`policy_delay = 2`). The actor therefore follows a critic whose errors have had
time to shrink. The actor loss uses the first critic only:

$$
\mathcal{L}(\phi) = -\,\mathbb{E}\big[Q_{\theta_1}(o, \mu_\phi(o))\big].
$$

Target networks track the online networks by Polyak averaging, applied at the delayed step:

$$
\theta_i' \leftarrow \tau\,\theta_i + (1-\tau)\,\theta_i',\qquad \phi' \leftarrow \tau\,\phi + (1-\tau)\,\phi'.
$$

## 4. Algorithm and where each line lives

```
initialise actor φ, critics θ1, θ2 (independent random init); targets φ' ← φ, θi' ← θi
for step = 1 .. total_steps:
    if step <= start_steps:  a ← Uniform(-1, 1)                                  # warm-up
    else:                    a ← clip(μφ(o) + N(0, σ_explore²), -1, 1)            # behaviour noise
    u ← low + (a + 1)/2 · (high - low)      (= (a+1)/2 for [0, 1])                 # action scaling
    o', r, terminated, truncated ← env.step(u)
    store (o, a, r, o', d = terminated) in the replay buffer                       # truncation is NOT terminal
    if step > start_steps:  update(minibatch)                                     # see below
    if terminated or truncated: o ← env.reset(seed = next training patient)
    every eval_interval steps: evaluate μφ (no noise) on validation patients; save last.pt / best.pt

update(minibatch):
    y ← r + γ(1-d) min_i Qθi'(o', clip(μφ'(o') + clip(ε, -c, c), -1, 1))          # (1)+(2)
    one Adam step on (Qθ1(o,a) - y)²  and one on (Qθ2(o,a) - y)²
    every policy_delay updates:
        one Adam step on -Qθ1(o, μφ(o))   (critic frozen)                          # (3)
        Polyak-average φ', θ1', θ2' with τ
```

| Piece | Code |
|---|---|
| actor / critic MLPs (2×256, ReLU, tanh actor head) | `oncorl/agents/networks.py`: `Actor`, `Critic` |
| two independent critics, separate Adam optimisers | `TD3Agent.__init__` |
| target networks (deep copies, gradients disabled) | `TD3Agent.__init__` |
| target smoothing + clipped double-Q target | `TD3Agent.compute_target` |
| critic regression, delayed actor step, soft updates | `TD3Agent.update`, `soft_update` |
| behaviour noise, warm-up actions | `TD3Agent.select_action`, `TD3Agent.random_action` |
| action scaling and clipping to the env bounds | `oncorl/agents/action_scaling.py`: `ActionScaler` |
| replay buffer (uniform, circular, private RNG) | `oncorl/agents/replay_buffer.py` |
| training loop, validation, checkpoint selection | `oncorl/training.py`: `train_td3` |
| checkpoint save / load (networks, optimisers, RNG states) | `TD3Agent.save`, `TD3Agent.load` |

Each mechanism has a unit test in `tests/test_td3.py`:

- the target uses the *minimum* of the two target critics;
- the smoothing noise is clipped to ±*c*;
- target actions stay inside [−1, 1];
- terminal transitions do not bootstrap;
- the actor and targets change only on every `policy_delay`-th update;
- Polyak averaging is exact.

`test_td3_learns_a_one_step_continuous_bandit` is a functional check that all of these together
learn the optimum of a known problem. `tests/test_checkpoint.py` checks that a reloaded agent
continues training bit-identically.

## 5. How TD3 interacts with this environment

- **Normalised actions.** The actor outputs tanh ∈ [−1, 1]. The env needs *u* ∈ [0, 1], so
  `ActionScaler` maps *u* = (*a* + 1)/2. The replay buffer and critics work in the normalised space.
  The noise scales are in normalised units: `exploration_noise = 0.1` is a standard deviation of
  0.05 dose units, and `policy_noise = 0.2` is 0.1 dose units. Env actions are clipped in float32
  because upstream raises `ValueError` for any out-of-bounds action, even one caused by round-off.
- **Death vs time limit.** Only `terminated` (death) sets *d* = 1. When the 150-day limit truncates
  an episode, the TD target still bootstraps from *o′*, because the patient would have continued to
  accrue reward. This follows the gymnasium terminated/truncated split (Pardo et al., 2018,
  "Time Limits in Reinforcement Learning"). Upstream quirk: a death on the very last step is
  reported as a truncation with no −100.
- **Reward scale.**
  - Per-step rewards lie roughly in [−3, 1.1], with −100 on death.
  - With γ = 0.99, Q-values lie roughly in [−200, 110].
  - No reward scaling or clipping is applied, so the agent optimises exactly the upstream reward.
- **Delayed benefits.** The dose cost −*u* is immediate. Its benefit, avoiding death or shrinking
  the tumour, arrives days (tens of steps) later and must propagate through bootstrapping. In
  settings where some patients die regardless of treatment, the critic sees large, partly
  unpredictable −100 targets.
- **Observations.** Raw `[T, I, B]` are fed to the networks. They are already O(1) and bounded by
  the observation box. *T* spans many orders of magnitude, so once the tumour is nearly cleared the
  network effectively sees *T* ≈ 0. A log transform is a possible agent-side change; it is not used
  in the baseline.
- **Patients and seeds.** Every training episode is a new simulated patient
  (seed `1,000,000·(train_seed + 1) + k`). Validation patients (seeds 10,000+) select the `best.pt`
  checkpoint. Test patients (seeds 20,000+) are used only for final reporting and are identical for
  every policy. The simulator uses NumPy's global RNG, so all agent-side randomness has its own
  generators, and validation rollouts restore the global RNG state afterwards (`oncorl/seeding.py`).

## 6. Hyperparameters

| Hyperparameter | OncoRL (all settings) | Fujimoto et al. reference impl. | DTR-Bench TD3 (for context) |
|---|---|---|---|
| implementation | this repo (PyTorch) | sfujim/TD3 (PyTorch) | Tianshou 0.5.0 `TD3Policy` |
| actor / critic hidden layers | 256-256 | 256-256 | 256-256-256-256 |
| optimiser, learning rates | Adam, 3e-4 / 3e-4 | Adam, 3e-4 / 3e-4 | Adam, Optuna over {1e-3, 1e-4, 1e-5, 1e-6} |
| discount γ | 0.99 | 0.99 | 0.95 |
| Polyak τ | 0.005 | 0.005 | 0.001 |
| target smoothing σ̃ / clip *c* | 0.2 / 0.5 | 0.2 / 0.5 | 0.2 / 0.5 |
| policy delay | 2 | 2 | Optuna over {1, 5, 10} |
| exploration noise σ | 0.1 | 0.1 | Optuna over {0.1, 0.2, 0.5} |
| batch size | 256 | 256 | Optuna over {128, 256, 512, 1024} |
| uniform warm-up steps | 10,000 | 25,000 | 0 |
| gradient updates per env step | 1 | 1 | Optuna over {0.1, 0.5} |
| env steps per training run | 200,000 | (1M on MuJoCo) | 100 × 1,000 = 100,000 (retrain default) |
| training seeds | 5 | – | 5 |

OncoRL's values are the reference defaults. The warm-up is shortened to fit a 200k-step budget,
and nothing was tuned on this environment. DTR-Bench tuned each setting with 100 Optuna trials. A
validation-based search is listed as remaining work in the README.

## 7. Computational cost (measured)

On an Apple M1 (8 GB RAM) with PyTorch 2.1.2 on CPU, a gradient update (batch 256, 2×256 networks)
takes about 1.6 ms single-threaded and is slower with more threads. One simulator step takes about
0.1 ms. A 200k-step run is therefore dominated by its 190k updates. `torch_threads = 1` is the
default, and several seeds are trained in parallel processes (`--jobs`). See the README for the
wall-clock times measured for the full runs.

## 8. Observed behaviour on AhnChemoEnv (full runs)

The numbers below come from the full runs: 5 settings × 5 seeds × 200k steps, summarised in
README §5. Reproduce them with `scripts/reproduce_all.sh`.

**Zero-dose collapse.** Within the first few thousand gradient updates after the 10k-step warm-up,
the deterministic policy of most runs (19 of 25) drops to zero dose; the first validation after
warm-up (step 15k) already shows it. Some runs recover. Others stay at the lower action bound for the
remaining ~185k steps:

| setting | runs at zero dose at the first post-warm-up validation (15k) | runs at zero dose at the end (200k) | share of post-warm-up validations at zero dose (mean over seeds) |
|---|---|---|---|
| 1 | 4/5 | 2/5 | 43% |
| 2 | 4/5 | 0/5 | 5% |
| 3 | 4/5 | 4/5 | 66% |
| 4 | 4/5 | 4/5 | 52% |
| 5 | 3/5 | 1/5 | 22% |
| **all** | 19/25 | 11/25 | 38% |

"Zero dose" = mean validation dose < 0.01 (validation.csv, column val_mean_dose).

A collapsed policy behaves differently by setting:
- In setting 1 it kills every patient (death on day 18.25, return −163.2).
- In settings 2–5 it reproduces the no-treatment baseline: doses of about 1e-8, and returns equal to
  no treatment within 2e-5.

Evidence from `scripts/diagnose_saturation.py` on the final setting-1 checkpoints
(`results/ahn_setting1/evaluation/actor_saturation_last.txt`):

- **Saturation.** Collapsed seeds have a pre-tanh actor output of −9 to −11 on every reference
  observation, so tanh′ ≈ 10⁻⁸. Every actor gradient is multiplied by tanh′, so the deterministic
  policy gradient cannot move the action off the bound, whatever the critic says.
- **Flat Q^π along the action.** For π = "never dose", a one-step deviation cannot prevent death. The
  critic correctly learns a Q^π(o, ·) that is almost flat in *a*. At *t* = 0 it is −92.3 at dose 0
  vs −93.9 at dose 1: the dose cost makes zero marginally preferable. The deterministic policy
  gradient probes only infinitesimal one-step deviations around μ(o), so it carries no signal that
  *sustained* dosing would avoid death.
- **Recovered seeds** saturate at the opposite bound at *t* = 0 (pre-tanh +16 to +34, i.e. maximum
  dose) and then taper the dose. This is qualitatively similar to the tumour-feedback heuristic.
- **Setting 3** (`results/ahn_setting3/evaluation/actor_saturation_last.txt`): all five final actors
  output zero dose at *t* = 0, with pre-tanh between −7.5 and −211. In two of them the critic's slope
  is *positive* (∂Q₁/∂a = 0.69 and 2.39; Q₁ rises with dose). The critic "wants" more drug, but
  tanh′ ≈ 10⁻⁶–10⁻⁸ stops the actor from following it.

Hypothesis, consistent with the timing but not tested: right after warm-up the bootstrapped values
are still uninformative, so ∂Q/∂a is dominated by the immediate −u dose cost. The actor follows that
gradient into the zero-dose bound, where saturation and the flat Q^π make the bound absorbing.
README §8 lists candidate remedies.

**Chattering doses.** Several non-collapsed policies switch between near-zero and near-maximal
doses from one 6-hour step to the next. Examples are setting 2, seeds 3 and 4 in
`results/ahn_setting2/evaluation/figures/dose_schedules.png`. Nothing in the upstream reward or
action space penalises dose changes. A memoryless policy that observes the drug concentration *B*
can also oscillate: high *B* → low dose → low *B* → high dose. This is a property of the learned
policies, not of the simulator, and it is clinically implausible.

**Return is not safety.** In setting 2 TD3 reaches a higher mean return than the tumour-feedback
heuristic. It does so with less drug and **more deaths** (death rate 0.29 vs 0.18). Under the
upstream reward a death costs −100 plus the forgone per-step rewards, while dosing costs up to 1
per 6-hour step, so trading some deaths for a lower cumulative dose can raise the expected return.
A comparison of "better" policies must therefore name its metric. OncoRL reports return together
with death rate, cumulative dose and the normal-cell nadir.
