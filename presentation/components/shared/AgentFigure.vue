<script setup lang="ts">
// The dosing agent used on every slide: a rounded box holding a small network, centred on (x, y).
// Parents animate it by class (.ag-box, .ag-net, .ag-glow) inside their own root.
import { C } from '../../theme/tokens'
import Icons from './Icons.vue'

withDefaults(defineProps<{ x?: number; y?: number; s?: number; label?: string; sub?: string }>(), { x: 0, y: 0, s: 1 })
</script>

<template>
  <g class="ag" :transform="`translate(${x},${y}) scale(${s})`">
    <rect class="ag-glow" x="-98" y="-80" width="196" height="160" rx="32" :fill="C.redLight" opacity="0" />
    <rect class="ag-box" x="-86" y="-68" width="172" height="136" rx="26" fill="#fff" :stroke="C.ink" stroke-width="3" />
    <g class="ag-net"><Icons kind="agent" :x="0" :y="0" :s="1.55" /></g>
    <text v-if="label" x="0" y="106" text-anchor="middle" font-size="26" font-weight="700" class="t-ink">{{ label }}</text>
    <text v-if="sub" x="0" y="134" text-anchor="middle" font-size="18">{{ sub }}</text>
  </g>
</template>
