<script setup lang="ts">
// Infusion bag with a tube to (tx, ty). Docetaxel is given as a 1-hour intravenous infusion.
// Particles (.drug-p) sit at the bag outlet; parents move them along .iv-tube with MotionPathPlugin.
import { computed } from 'vue'
import { C } from '../../theme/tokens'
import { range } from '../../utils/geom'

const props = withDefaults(defineProps<{ x: number; y: number; tx: number; ty: number; n?: number; label?: string; bend?: number }>(),
  { n: 8, label: 'Docetaxel', bend: 60 })
const tube = computed(() => {
  const sx = props.x; const sy = props.y + 96
  const mx = (sx + props.tx) / 2; const my = Math.max(sy, props.ty) + props.bend
  return `M${sx},${sy} Q${mx},${my} ${props.tx},${props.ty}`
})
</script>

<template>
  <g class="iv">
    <path class="iv-tube" :d="tube" fill="none" :stroke="C.skinLine" stroke-width="4" stroke-linecap="round" />
    <g :transform="`translate(${x},${y})`">
      <rect x="-4" y="-14" width="8" height="12" rx="2" :fill="C.skinLine" />
      <rect class="iv-bag" x="-30" y="-4" width="60" height="78" rx="12" fill="#fff" :stroke="C.gold" stroke-width="2.5" />
      <rect class="iv-fluid" x="-25" y="22" width="50" height="47" rx="8" :fill="C.goldLight" />
      <text x="0" y="50" text-anchor="middle" font-size="11" font-weight="700" :fill="C.gold">{{ label }}</text>
      <rect x="-7" y="74" width="14" height="22" rx="4" fill="#fff" :stroke="C.skinLine" stroke-width="2" />
    </g>
    <circle v-for="i in range(n)" :key="i" class="drug-p" :cx="x" :cy="y + 96" r="5.5" :fill="C.gold" opacity="0" />
  </g>
</template>
