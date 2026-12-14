<script setup lang="ts">
// The one layout every slide uses: kicker and heading, a full-width stage for the animation, an evidence badge, and a
// quiet footer (wordmark, research disclaimer, optional source, section progress and page number).
import { computed, onMounted } from 'vue'
import { useSlideContext } from '@slidev/client'
import { HANDOFF_AT, SECTIONS } from '../theme/tokens'

const props = defineProps<{
  kicker?: string
  heading?: string
  section?: string
  source?: string
  badge?: 'concept' | 'actual' | 'mixed' | 'backup'
  badgeText?: string
  footLeft?: string
  headingSize?: number
  full?: boolean
}>()

const { $page, $nav } = useSlideContext()
// Slidev exposes window.__slidev__ only in development; the automated check (scripts/check-deck.mjs) reads this.
onMounted(() => { (window as any).__oncorlNav = $nav.value })
const BADGES = {
  concept: { text: 'Concept illustration', cls: 'b-concept' },
  actual: { text: 'Actual research results', cls: 'b-actual' },
  mixed: { text: 'Illustration + actual data', cls: 'b-mixed' },
  backup: { text: 'Backup · technical detail', cls: 'b-backup' },
} as const
const badgeInfo = computed(() => (props.badge ? { ...BADGES[props.badge], text: props.badgeText ?? BADGES[props.badge].text } : null))
const backup = computed(() => props.section === 'Backup')
</script>

<template>
  <div class="slidev-layout stage">
    <header v-if="kicker || heading" class="stage-head">
      <div v-if="kicker" class="kicker">{{ kicker }}</div>
      <h1 v-if="heading" class="heading" :style="headingSize ? { fontSize: `${headingSize}px` } : undefined">{{ heading }}</h1>
    </header>
    <div v-if="badgeInfo" class="badge" :class="badgeInfo.cls" data-badge>{{ badgeInfo.text }}</div>
    <main class="stage-body" :class="{ full }">
      <slot />
    </main>
    <footer class="stage-foot">
      <span class="foot-left">
        <span class="wordmark">Onco<span class="red">RL</span></span>
        <span class="sep">·</span>
        <span>{{ footLeft ?? 'Research simulation only. Not for treatment decisions.' }}</span>
      </span>
      <span v-if="source" class="src">{{ source }}</span>
      <span class="sections">
        <template v-if="!backup">
          <i v-for="(s, i) in SECTIONS" :key="s" :class="{ on: s === section, gap: i === HANDOFF_AT }" :title="s" />
        </template>
        <span v-else class="bk">Backup</span>
        <span class="pg num">{{ $page }}</span>
      </span>
    </footer>
  </div>
</template>

<style scoped>
.stage { position: relative; width: 100%; height: 100%; overflow: hidden; }
.stage-head { position: absolute; left: 56px; top: 30px; right: 56px; z-index: 2; }
.kicker {
  display: table;
  font-size: 15px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--red);
  margin-bottom: 6px;
}
.heading { font-size: 42px; line-height: 1.1; font-weight: 700; white-space: nowrap; }
.badge {
  position: absolute; top: 24px; right: 56px; z-index: 3;
  font-size: 12px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  padding: 4px 10px 3px; border-radius: 4px; border: 1.5px solid currentColor; background: #fff;
}
.b-concept { color: var(--ink2); border-style: dashed; }
.b-actual { color: var(--red-dark); background: var(--red-light); border-color: var(--red-light); }
.b-mixed { color: var(--ink2); border-style: dashed; }
.b-backup { color: var(--ink2); background: var(--gray-light); border-color: var(--gray-light); }
.stage-body { position: absolute; left: 0; right: 0; top: 128px; bottom: 40px; }
.stage-body.full { top: 0; }
.stage-foot {
  position: absolute; left: 56px; right: 56px; bottom: 12px; z-index: 2;
  display: flex; align-items: baseline; gap: 18px;
  font-size: 13px; color: var(--ink2);
}
.foot-left { white-space: nowrap; }
.wordmark { font-weight: 700; color: var(--ink); }
.sep { margin: 0 6px; color: var(--gray); }
.src { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: right; color: var(--gray); }
.sections { margin-left: auto; display: flex; align-items: center; gap: 4px; }
.sections i { display: inline-block; width: 11px; height: 4px; border-radius: 2px; background: var(--gray-light); }
.sections i.gap { margin-left: 8px; }
.sections i.on { background: var(--red); }
.sections .bk { font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; font-size: 12px; color: var(--ink2); }
.sections .pg { margin-left: 12px; min-width: 18px; text-align: right; color: var(--ink2); }
</style>
