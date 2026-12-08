<script setup lang="ts">
// Small observation icons shared by the learning slides: blood test, tumour scan, dose record, and the agent glyph.
import { C } from '../../theme/tokens'

withDefaults(defineProps<{ kind: 'blood' | 'scan' | 'doses' | 'history' | 'cycle' | 'agent' | 'lock' | 'shield'; x?: number; y?: number; s?: number; color?: string }>(),
  { x: 0, y: 0, s: 1 })
</script>

<template>
  <g class="icon" :transform="`translate(${x},${y}) scale(${s})`">
    <template v-if="kind === 'blood'">
      <!-- test tube with blood -->
      <rect x="-9" y="-22" width="18" height="44" rx="9" fill="#fff" :stroke="C.ink2" stroke-width="2.5" />
      <rect x="-6.5" y="-2" width="13" height="21.5" rx="6.5" :fill="color ?? C.red" />
      <rect x="-12" y="-25" width="24" height="7" rx="2" :fill="C.ink2" />
    </template>
    <template v-else-if="kind === 'scan'">
      <!-- scan: concentric rings with a lesion -->
      <circle r="21" fill="#fff" :stroke="C.ink2" stroke-width="2.5" />
      <circle r="13" fill="none" :stroke="C.gray" stroke-width="2" stroke-dasharray="3 3" />
      <circle cx="4" cy="-3" r="6" :fill="color ?? C.red" />
    </template>
    <template v-else-if="kind === 'doses'">
      <!-- dose record: three bars -->
      <rect x="-21" y="-21" width="42" height="42" rx="6" fill="#fff" :stroke="C.ink2" stroke-width="2.5" />
      <rect x="-13" y="-2" width="7" height="16" rx="1.5" :fill="color ?? C.gold" />
      <rect x="-3.5" y="-11" width="7" height="25" rx="1.5" :fill="color ?? C.gold" />
      <rect x="6" y="2" width="7" height="12" rx="1.5" :fill="color ?? C.gold" />
    </template>
    <template v-else-if="kind === 'agent'">
      <!-- a small network: three layers -->
      <g :stroke="C.gray" stroke-width="1.6">
        <line v-for="(l, i) in [[-30,-18,0,-26],[-30,-18,0,0],[-30,-18,0,26],[-30,18,0,-26],[-30,18,0,0],[-30,18,0,26],[0,-26,30,0],[0,0,30,0],[0,26,30,0]]" :key="i"
              :x1="l[0]" :y1="l[1]" :x2="l[2]" :y2="l[3]" />
      </g>
      <circle cx="-30" cy="-18" r="7" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
      <circle cx="-30" cy="18" r="7" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
      <circle cx="0" cy="-26" r="7" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
      <circle cx="0" cy="0" r="7" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
      <circle cx="0" cy="26" r="7" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
      <circle cx="30" cy="0" r="8" :fill="color ?? C.red" />
    </template>
    <template v-else-if="kind === 'history'">
      <!-- response to previous treatment: a small chart with a falling, then flattening line -->
      <rect x="-21" y="-21" width="42" height="42" rx="6" fill="#fff" :stroke="C.ink2" stroke-width="2.5" />
      <path d="M-13,13 V-13 M-13,13 H14" fill="none" :stroke="C.gray" stroke-width="2" />
      <path d="M-10,-8 L-3,2 L4,5 L12,4" fill="none" :stroke="color ?? C.red" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
    </template>
    <template v-else-if="kind === 'cycle'">
      <!-- a repeating visit: circular arrow -->
      <path d="M17,-6 A18,18 0 1,0 14,11" fill="none" :stroke="color ?? C.ink2" stroke-width="3.5" stroke-linecap="round" />
      <path d="M22,-14 L18,1 L6,-8 Z" :fill="color ?? C.ink2" />
    </template>
    <template v-else-if="kind === 'lock'">
      <path d="M-8,-4 v-6 a8,8 0 0 1 16,0 v6" fill="none" :stroke="color ?? C.ink2" stroke-width="3" />
      <rect x="-12" y="-5" width="24" height="18" rx="4" :fill="color ?? C.ink2" />
    </template>
    <template v-else-if="kind === 'shield'">
      <path d="M0,-24 L20,-16 V0 C20,14 10,22 0,26 C-10,22 -20,14 -20,0 V-16 Z" fill="#fff" :stroke="color ?? C.blue" stroke-width="3" />
      <path d="M-8,0 l6,6 l11,-12" fill="none" :stroke="color ?? C.blue" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" />
    </template>
  </g>
</template>
