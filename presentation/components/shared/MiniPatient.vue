<script setup lang="ts">
// A small virtual patient for crowds: the same silhouette, tumour and neutrophils as PatientFigure, at icon scale.
// tumor: tumour scale (1 = typical); cells: which of the four neutrophils remain; haze: drug exposure tint (0 to 1).
// The outer group positions it; parents animate the inner .mini (svgOrigin '0 40').
import { C } from '../../theme/tokens'
import { blobPath } from '../../utils/geom'

withDefaults(defineProps<{ x: number; y: number; s?: number; tumor?: number; cells?: boolean[]; seed?: number; haze?: number }>(),
  { s: 1, tumor: 1, cells: () => [true, true, true, true], seed: 3, haze: 0 })
const BODY = 'M -30,46 C -30,28 -20,17 -8,16 L 8,16 C 20,17 30,28 30,46 L 30,78 Q 30,86 22,86 L -22,86 Q -30,86 -30,78 Z'
</script>

<template>
  <g :transform="`translate(${x},${y}) scale(${s})`">
    <g class="mini">
      <path :d="BODY" :fill="C.skin" :stroke="C.skinLine" stroke-width="1.6" />
      <path v-if="haze > 0" :d="BODY" :fill="C.gold" :opacity="0.06 + 0.2 * haze" />
      <circle cx="0" cy="0" r="12" :fill="C.skin" :stroke="C.skinLine" stroke-width="1.6" />
      <g :transform="`translate(-9,36) scale(${tumor})`"><path :d="blobPath(7, seed)" :fill="C.red" /></g>
      <circle v-for="(c, k) in cells" :key="k" :cx="-14 + k * 9.5" cy="66" r="4" :fill="c ? C.blue : 'none'" :stroke="C.blueLine" stroke-width="1.2" :stroke-dasharray="c ? undefined : '2 2'" />
    </g>
  </g>
</template>
