<script setup lang="ts">
// Backup 8: networks, hyperparameters, checkpoint selection and compute. Every value from data/research.json
// (method.td3 and method.env from configs/v2rl/pilot.yaml; method.lex from anc_first/config.py; method.selection from
// lexmarl/selection.py and bayeslex/arms.py; method.compute from the S22 report).
import { METHOD, TRAIN, int } from '../../data'

const H = METHOD.td3
const L = METHOD.lex
const S = METHOD.selection
const CP = METHOD.compute
const hs = H.hidden_sizes.join(' → ')
const ROWS: [string, string][][] = [
  [
    ['Actor', `${TRAIN.policy_inputs} → ${hs} → 1, ReLU, tanh output (deterministic)`],
    ['Critics (each of 4)', `${TRAIN.policy_inputs} + 1 → ${hs} → 1, ReLU`],
    ['Past-toxicity P̂', `${TRAIN.policy_inputs} → ${L.phat_hidden.join(' → ')} → 1, softplus`],
    ['Optimizer', `Adam, learning rate ${H.actor_lr} (actor, critics), ${L.phat_lr} (P̂)`],
    ['Batch, buffer', `${H.batch_size}; ${int(H.buffer_size)} transitions`],
    ['Target networks', `τ = ${H.tau} (actor and all four critics)`],
    ['Target smoothing', `σ = ${H.policy_noise}, clip ± ${H.noise_clip}`],
    ['Exploration', `Gaussian σ = ${H.exploration_noise} on the actor output`],
    ['Policy delay, clipping', `${H.policy_delay}; gradient norm ≤ ${H.grad_clip}`],
    ['Gradient scale EMA', `rate ${L.lex_scale_rate} (lexicographic arms)`],
  ],
  [
    ['Episodes, seeds', `${int(H.episodes)} per run × ${TRAIN.seeds} seeds per method`],
    ['Warm-up', `${H.warmup_episodes} episodes of uniform random actions; P̂ pre-fit ${int(L.phat_pretrain_steps)} steps`],
    ['Updates', `${H.updates_per_step} gradient updates per environment step`],
    ['Training noise', 'one level per episode, uniform over clean, low, medium, high'],
    ['Selection', `every ${H.eval_every_episodes} episodes on ${S.patients} validation patients × 4 (${S.configurations} episodes)`],
    ['Lexicographic arms', `patient-level rule: exclude trivially safe checkpoints (hold share > ${S.pls_hold_share_max} or dose < ${S.pls_min_dose_ratio} × ${S.rule_cum_dose_selection} mg/m²), then highest tumor control with P(DSN > 10) ≤ ${S.pls_alpha}`],
    ['Bayesian LexTD3 picks', `episodes ${S.blx_episodes.join(', ')} (all feasible)`],
    ['Standard TD3 arms', 'historical rule: highest tumor control with mean DSN ≤ 10, else smallest violation'],
    ['Lagrangian TD3', `λ₀ = ${H.lagrangian_lam0}; step ${H.dual_lr} every ${H.dual_every_episodes} episodes`],
    ['Wall time per seed', `Bayesian LexTD3 ${CP.blx_wall_h} h, Bayesian TD3 ${CP.btd3_wall_h} h, noise-trained TD3 ${CP.td3n_wall_h} h (CPU)`],
  ],
]
</script>

<template>
  <div class="bk">
    <div v-for="(col, c) in ROWS" :key="c" class="col">
      <h3>{{ c === 0 ? 'Networks and optimization' : 'Training protocol, selection, compute' }}</h3>
      <div v-for="[k, v] in col" :key="k" class="row"><span class="k">{{ k }}</span><span class="v">{{ v }}</span></div>
    </div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; display: grid; grid-template-columns: 1fr 1.15fr; gap: 36px; }
h3 { font-size: 17px; font-weight: 700; color: var(--ink); margin: 0 0 6px; border-bottom: 3px solid var(--red); padding-bottom: 4px; }
.row { display: grid; grid-template-columns: 170px 1fr; gap: 12px; border-bottom: 1px solid var(--grid); padding: 4px 0; }
.k { font-size: 14px; font-weight: 700; color: var(--ink); }
.v { font-size: 14px; line-height: 1.3; color: var(--ink2); }
</style>
