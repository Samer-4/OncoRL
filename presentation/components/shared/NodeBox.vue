<script setup lang="ts">
// A labelled box for the technical diagrams (SVG): a rounded rectangle, a bold title and optional detail lines.
// The outer group positions it; parents animate the inner .nb (opacity, colour) by class. Lines are explicit (no
// automatic wrapping), so every label is laid out deterministically and checked by the visual QA.
import { computed } from 'vue'
import { C } from '../../theme/tokens'

const props = withDefaults(defineProps<{
  x: number
  y: number
  w: number
  h: number
  title: string
  lines?: string[]
  tone?: 'ink' | 'red' | 'gold' | 'blue' | 'gray' | 'hidden'
  titleSize?: number
  lineSize?: number
  dashed?: boolean
  align?: 'middle' | 'start'
  fill?: string
}>(), { lines: () => [], tone: 'ink', titleSize: 20, lineSize: 15, dashed: false, align: 'middle' })

const TONES = {
  ink: { stroke: C.ink, fill: '#fff', title: C.ink },
  red: { stroke: C.red, fill: C.redLight, title: C.redDark },
  gold: { stroke: C.gold, fill: C.goldLight, title: '#7A5E33' },
  blue: { stroke: C.blueLine, fill: C.blueLight, title: C.blue },
  gray: { stroke: C.grayLight, fill: '#fff', title: C.ink },
  hidden: { stroke: C.ink2, fill: '#F4F4F6', title: C.ink },
} as const
const t = computed(() => TONES[props.tone])
const tx = computed(() => (props.align === 'middle' ? props.w / 2 : 16))
const block = computed(() => props.titleSize + props.lines.length * (props.lineSize * 1.3))
const y0 = computed(() => (props.h - block.value) / 2 + props.titleSize * 0.82)
</script>

<template>
  <g :transform="`translate(${x},${y})`">
    <g class="nb">
      <rect class="nb-rect" x="0" y="0" :width="w" :height="h" rx="14" :fill="fill ?? t.fill" :stroke="t.stroke" stroke-width="2.5"
            :stroke-dasharray="dashed ? '7 6' : undefined" />
      <text class="nb-title" :x="tx" :y="y0" :text-anchor="align" :font-size="titleSize" font-weight="700" :fill="t.title">{{ title }}</text>
      <text v-for="(l, i) in lines" :key="i" class="nb-line" :x="tx" :y="y0 + props.titleSize * 0.35 + (i + 1) * lineSize * 1.3" :text-anchor="align"
            :font-size="lineSize" :fill="C.ink2">{{ l }}</text>
    </g>
  </g>
</template>
