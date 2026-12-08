<script setup lang="ts">
// The virtual patient used on every slide: a neutral silhouette, a tumour in the chest and a sample of neutrophils
// (healthy white blood cells) in a capsule. Parents animate it by class (.pf-tumor-shape, .pf-cell .pf-live, .pf-haze),
// always inside their own root, so several patients can share a slide.
import { computed } from 'vue'
import { C } from '../../theme/tokens'
import { blobPath } from '../../utils/geom'

const props = withDefaults(defineProps<{
  x?: number
  y?: number
  s?: number
  rows?: number
  cols?: number
  tumorR?: number
  seed?: number
  label?: string
  sub?: string
  capsule?: boolean
  tumorX?: number
  tumorY?: number
}>(), { x: 0, y: 0, s: 1, rows: 2, cols: 6, tumorR: 24, seed: 7, capsule: true, tumorX: -44, tumorY: 126 })

const tumor = computed(() => blobPath(props.tumorR, props.seed))
const cells = computed(() => {
  const out: { x: number; y: number; i: number }[] = []
  const gap = 26
  const x0 = -((props.cols - 1) * gap) / 2
  const y0 = 250 - ((props.rows - 1) * 40) / 2
  for (let r = 0; r < props.rows; r++)
    for (let c = 0; c < props.cols; c++)
      out.push({ x: x0 + c * gap + (r % 2 ? 6 : -6) * (props.rows > 2 ? 1 : 0), y: y0 + r * 40, i: r * props.cols + c })
  return out
})
const BODY = 'M -112,164 C -112,102 -74,64 -30,60 L 30,60 C 74,64 112,102 112,164 L 112,306 Q 112,332 86,332 L -86,332 Q -112,332 -112,306 Z'
</script>

<template>
  <g class="pf" :transform="`translate(${x},${y}) scale(${s})`">
    <rect class="pf-neck" x="-16" y="26" width="32" height="40" rx="8" :fill="C.skin" :stroke="C.skinLine" stroke-width="2" />
    <path class="pf-body" :d="BODY" :fill="C.skin" :stroke="C.skinLine" stroke-width="2.5" />
    <circle class="pf-head" cx="0" cy="0" r="35" :fill="C.skin" :stroke="C.skinLine" stroke-width="2.5" />
    <ellipse class="pf-haze" cx="0" cy="196" rx="96" ry="122" :fill="C.gold" opacity="0" />
    <g class="pf-tumor" :transform="`translate(${tumorX},${tumorY})`">
      <path class="pf-tumor-shape" :d="tumor" :fill="C.red" :stroke="C.redDark" stroke-width="2.5" />
    </g>
    <g v-if="capsule" class="pf-capsule-g">
      <rect class="pf-capsule" x="-90" :y="250 - rows * 20 - 12" width="180" :height="rows * 40 + 24" rx="28" :fill="C.blueLight" :stroke="C.blueLine" stroke-width="2" />
      <g v-for="c in cells" :key="c.i" class="pf-cell" :data-i="c.i" :transform="`translate(${c.x},${c.y})`">
        <circle class="pf-ghost" r="10.5" fill="none" :stroke="C.blueLine" stroke-width="1.8" stroke-dasharray="3 3" />
        <g class="pf-live">
          <circle r="10.5" :fill="C.blue" />
          <circle cx="-4" cy="1.5" r="2.7" fill="#fff" opacity="0.85" />
          <circle cx="0" cy="-3.2" r="2.7" fill="#fff" opacity="0.85" />
          <circle cx="4" cy="1.5" r="2.7" fill="#fff" opacity="0.85" />
        </g>
      </g>
    </g>
    <text v-if="label" class="pf-label t-ink" x="0" y="372" text-anchor="middle" font-size="26" font-weight="700">{{ label }}</text>
    <text v-if="sub" class="pf-sub" x="0" y="400" text-anchor="middle" font-size="18">{{ sub }}</text>
  </g>
</template>
