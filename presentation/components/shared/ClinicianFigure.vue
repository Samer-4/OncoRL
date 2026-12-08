<script setup lang="ts">
// The oncologist: the same silhouette as the virtual patient (PatientFigure), in a white coat with a stethoscope.
import { C } from '../../theme/tokens'

withDefaults(defineProps<{ x?: number; y?: number; s?: number; label?: string }>(), { x: 0, y: 0, s: 1 })
const BODY = 'M -112,164 C -112,102 -74,64 -30,60 L 30,60 C 74,64 112,102 112,164 L 112,306 Q 112,332 86,332 L -86,332 Q -112,332 -112,306 Z'
</script>

<template>
  <g class="cf" :transform="`translate(${x},${y}) scale(${s})`">
    <rect x="-16" y="26" width="32" height="40" rx="8" :fill="C.skin" :stroke="C.skinLine" stroke-width="2" />
    <path :d="BODY" fill="#fff" :stroke="C.ink2" stroke-width="2.5" />
    <!-- coat: shirt, lapels, buttons, pocket -->
    <path d="M -30,60 L 0,132 L 30,60 Z" :fill="C.blueLight" :stroke="C.blueLine" stroke-width="2" />
    <path d="M -30,60 L -8,150 L -40,118 L -52,74 M 30,60 L 8,150 L 40,118 L 52,74" fill="none" :stroke="C.ink2" stroke-width="2.5" stroke-linejoin="round" />
    <line x1="0" y1="150" x2="0" y2="332" :stroke="C.skinLine" stroke-width="2" />
    <circle cx="-10" cy="196" r="4" :fill="C.skinLine" /><circle cx="-10" cy="244" r="4" :fill="C.skinLine" />
    <rect x="44" y="168" width="40" height="8" rx="2" :fill="C.skinLine" />
    <line x1="56" y1="152" x2="56" y2="172" :stroke="C.red" stroke-width="4" stroke-linecap="round" />
    <!-- stethoscope -->
    <path d="M -22,64 C -40,104 -36,150 0,164 C 36,150 40,104 22,64" fill="none" :stroke="C.ink2" stroke-width="3.5" stroke-linecap="round" />
    <path d="M 0,164 V 184" :stroke="C.ink2" stroke-width="3.5" />
    <circle cx="0" cy="194" r="10" fill="#fff" :stroke="C.ink2" stroke-width="3.5" />
    <circle cx="0" cy="0" r="35" :fill="C.skin" :stroke="C.skinLine" stroke-width="2.5" />
    <text v-if="label" x="0" y="372" text-anchor="middle" font-size="26" font-weight="700" class="t-ink">{{ label }}</text>
  </g>
</template>
