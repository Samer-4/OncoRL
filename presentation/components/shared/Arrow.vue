<script setup lang="ts">
// Arrow drawn as a quadratic curve plus a separate head (no <marker> ids, so a slide can appear twice on one page in
// presenter mode). pathLength="1" lets parents draw the line on with stroke-dashoffset 1 -> 0.
import { computed } from 'vue'

const props = withDefaults(defineProps<{
  x1: number
  y1: number
  x2: number
  y2: number
  bend?: number
  color?: string
  width?: number
  head?: number
  dashed?: boolean
  drawable?: boolean
}>(), { bend: 0, color: '#5F5F66', width: 3, head: 13, dashed: false, drawable: false })

const geom = computed(() => {
  const { x1, y1, x2, y2, bend, head } = props
  const mx = (x1 + x2) / 2; const my = (y1 + y2) / 2
  const dx = x2 - x1; const dy = y2 - y1
  const len = Math.hypot(dx, dy) || 1
  const cx = mx - (dy / len) * bend; const cy = my + (dx / len) * bend
  // tangent at the end of a quadratic Bezier points from the control point to the end
  const tx = x2 - cx; const ty = y2 - cy; const tl = Math.hypot(tx, ty) || 1
  const ux = tx / tl; const uy = ty / tl
  const bx = x2 - ux * head * 0.9; const by = y2 - uy * head * 0.9 // line stops under the head
  const hx1 = x2 - ux * head - uy * head * 0.55; const hy1 = y2 - uy * head + ux * head * 0.55
  const hx2 = x2 - ux * head + uy * head * 0.55; const hy2 = y2 - uy * head - ux * head * 0.55
  return {
    d: `M${x1},${y1} Q${cx},${cy} ${bx},${by}`,
    h: `M${x2},${y2} L${hx1},${hy1} L${hx2},${hy2} Z`,
  }
})
</script>

<template>
  <g class="ar">
    <path class="ar-line" :d="geom.d" fill="none" :stroke="color" :stroke-width="width" :stroke-linecap="drawable ? 'butt' : 'round'"
          :stroke-dasharray="dashed ? '7 7' : (drawable ? '1 2' : undefined)" :pathLength="drawable && !dashed ? 1 : undefined" />
    <path class="ar-head" :d="geom.h" :fill="color" />
  </g>
</template>
