// Automated verification of the production build (20 main + 15 backup slides) in a real Chrome (playwright-core, installed Google Chrome).
//
//   npm run build && npm run check           (writes check-output/: screenshots, check-report.json)
//   node scripts/check-deck.mjs --url http://localhost:3131   (check a running dev server instead of dist/)
//
// Checks, all with external network blocked (the deck must work offline):
//   1. every slide at every click state, loaded directly: no console/page errors, no element outside the canvas,
//      frontmatter clicks == animation steps, no em dash in visible text, the bundled font is in use;
//      1920x1080 screenshots of every state (check-output/slides);
//   2. reversibility: keyboard forward through every click, onto the next slide and back, then backward to 0;
//      every state reached by keyboard must match the direct load pixel for pixel (small tolerance);
//   3. chart coordinates: every plotted point maps back to its research.json value through the axis scale;
//   4. presenter mode shows the notes and the next-slide preview; overview mode; fullscreen key;
//   5. the demo link and QR code (decoded from the rendered slide) point to the existing public Space,
//      and the Space answers (this one request is made from Node, outside the offline browser).
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import jsQR from 'jsqr'
import { chromium } from 'playwright-core'
import { PNG } from 'pngjs'
import { serve } from './serve-dist.mjs'

const HERE = dirname(fileURLToPath(import.meta.url))
const OUT = join(HERE, '..', 'check-output')
const DATA = JSON.parse(readFileSync(join(HERE, '..', 'data', 'research.json'), 'utf8'))
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d }
mkdirSync(join(OUT, 'slides'), { recursive: true })
mkdirSync(join(OUT, 'reverse'), { recursive: true })

let server = null
let base = arg('--url')
if (!base) { server = await serve(0); base = `http://127.0.0.1:${server.address().port}` }
const host = new URL(base).host

const results = []
const fail = []
const check = (name, ok, detail = '') => { results.push({ name, ok, detail }); if (!ok) fail.push(`${name}: ${detail}`); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`) }

const browser = await chromium.launch({ executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true })
const external = []
const errors = []
async function newPage(viewport) {
  const ctx = await browser.newContext({ viewport, deviceScaleFactor: 1 })
  await ctx.route('**/*', (route) => {
    const u = new URL(route.request().url())
    if (u.host === host || u.protocol === 'data:' || u.protocol === 'blob:') return route.continue()
    external.push(u.href)
    return route.abort()
  })
  const page = await ctx.newPage()
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`[console] ${m.text()}`) })
  page.on('pageerror', e => errors.push(`[pageerror] ${e.message}`))
  // ERR_ABORTED = a prefetch cancelled because this script reloaded the page; anything else is a real failure
  page.on('requestfailed', (r) => { const t = r.failure()?.errorText || ''; if (new URL(r.url()).host === host && !t.includes('ERR_ABORTED')) errors.push(`[requestfailed] ${r.url()} ${t}`) })
  return page
}
const go = async (page, path) => { await page.goto(`${base}/?r=${Date.now()}#${path}`, { waitUntil: 'networkidle' }); await page.waitForTimeout(700) }
const idle = async (page) => {
  await page.waitForFunction(() => !(window.__oncorlAnimating > 0), null, { timeout: 15000 }).catch(() => {})
  await page.waitForTimeout(250)
}
const nav = page => page.evaluate(() => { const n = window.__oncorlNav || window.__slidev__?.nav; return { cur: n?.currentSlideNo, clicks: n?.clicks, total: n?.clicksTotal, slides: n?.total } })
function diffPNG(a, b) {
  const A = PNG.sync.read(a); const B = PNG.sync.read(b)
  if (A.width !== B.width || A.height !== B.height) return 1
  let bad = 0
  for (let i = 0; i < A.data.length; i += 4) {
    if (Math.abs(A.data[i] - B.data[i]) > 40 || Math.abs(A.data[i + 1] - B.data[i + 1]) > 40 || Math.abs(A.data[i + 2] - B.data[i + 2]) > 40) bad++
  }
  return bad / (A.width * A.height)
}

// ------------------------------------------------------------------------------- 1. every slide, every click state
const page = await newPage({ width: 1920, height: 1080 })
await go(page, '/1')
const total = (await nav(page)).slides
check('deck has 20 main + 15 backup slides', total === 35, `total ${total}`)
const clicksPerSlide = {}
const direct = {} // 1280x720 reference screenshots for the reversibility check
const visible = {} // visible text of every state, written to check-output/visible-text.json for the number audit
const ref = await newPage({ width: 1280, height: 720 })
for (let n = 1; n <= total; n++) {
  await go(page, `/${n}?clicks=0`)
  const info = await nav(page)
  clicksPerSlide[n] = info.total
  const steps = await page.evaluate(k => window.__oncorlSteps?.[k], n)
  if (steps !== undefined) check(`slide ${n}: frontmatter clicks match animation steps`, steps === info.total, `clicks ${info.total}, steps ${steps}`)
  for (let c = 0; c <= info.total; c++) {
    await go(page, `/${n}?clicks=${c}`)
    const file = join(OUT, 'slides', `s${String(n).padStart(2, '0')}-c${c}.png`)
    await page.screenshot({ path: file })
    const probe = await page.evaluate(() => {
      // the active page only: Slidev keeps the neighbouring slides mounted with display: none
      const root = document.querySelector('#slide-content .slidev-page-active')
      const R = root.getBoundingClientRect()
      let seen = 0
      const alpha = (el) => { let a = 1; for (let e = el; e && e !== document.body; e = e.parentElement) a *= Number(getComputedStyle(e).opacity); return a }
      const out = []
      root.querySelectorAll('text, div, span, b, img, rect, path, circle, li, td, th, h3').forEach((el) => {
        if (alpha(el) < 0.05) return
        const s = getComputedStyle(el)
        if (s.visibility === 'hidden' || s.display === 'none') return
        const r = el.getBoundingClientRect()
        if (r.width < 1 || r.height < 1) return
        seen++
        const tol = 2 * (R.width / 1280)
        if (r.right > R.right + tol || r.bottom > R.bottom + tol || r.left < R.left - tol || r.top < R.top - tol)
          out.push(`${el.tagName.toLowerCase()}.${(el.getAttribute('class') || '').split(' ')[0]} "${(el.textContent || '').trim().slice(0, 30)}"`)
      })
      const visibleText = [...root.querySelectorAll('*')].filter(e => alpha(e) > 0.05 && e.childNodes.length && [...e.childNodes].some(t => t.nodeType === 3)).map(e => [...e.childNodes].filter(t => t.nodeType === 3).map(t => t.textContent).join('')).join(' ')
      const head = root.querySelector('.heading, .title')
      return { seen, text: visibleText, overflow: out.slice(0, 6), emdash: visibleText.includes('—'), font: head ? getComputedStyle(head).fontFamily : '', fontReady: document.fonts.check('16px "Atkinson Hyperlegible Next"') }
    })
    // the floor only guards against probing a hidden page; some first states (column-by-column reveals) are sparse
    check(`slide ${n} click ${c}: nothing outside the canvas (${probe.seen} visible elements probed)`, probe.seen > 12 && probe.overflow.length === 0, probe.overflow.join('; '))
    visible[`${n}-${c}`] = probe.text.replace(/\s+/g, ' ').trim()
    if (probe.emdash) check(`slide ${n} click ${c}: no em dash`, false, 'em dash in visible text')
    if (n === 1 && c === 0) check('bundled Atkinson Hyperlegible Next is loaded and used', probe.fontReady && probe.font.includes('Atkinson Hyperlegible Next'), probe.font)
    await go(ref, `/${n}?clicks=${c}`)
    direct[`${n}-${c}`] = await ref.screenshot()
  }
}
check('no em dash in any visible slide text', !results.some(r => r.name.includes('no em dash') && !r.ok))
writeFileSync(join(OUT, 'visible-text.json'), `${JSON.stringify(visible, null, 1)}\n`)

// ------------------------------------------------------------------------------- 2. reversibility by keyboard
const kb = await newPage({ width: 1280, height: 720 })
for (let n = 1; n <= total; n++) {
  const T = clicksPerSlide[n]
  if (!T) continue
  await go(kb, `/${n}?clicks=0`)
  let worst = 0; let worstAt = ''
  const cmp = async (c, how) => {
    const shot = await kb.screenshot()
    const d = diffPNG(shot, direct[`${n}-${c}`])
    if (d > worst) { worst = d; worstAt = `${how} ${c}` }
    if (d > 0.002) writeFileSync(join(OUT, 'reverse', `s${String(n).padStart(2, '0')}-${how}-${c}.png`), shot)
  }
  for (let c = 1; c <= T; c++) { await kb.keyboard.press('ArrowRight'); await idle(kb); await cmp(c, 'forward') }
  if (n < total) {
    await kb.keyboard.press('ArrowRight'); await kb.waitForTimeout(900)
    await kb.keyboard.press('ArrowLeft'); await kb.waitForTimeout(900); await idle(kb)
    const back = await nav(kb)
    check(`slide ${n}: returning from the next slide lands on the final click`, back.cur === n && back.clicks === T, JSON.stringify(back))
    await cmp(T, 'returned')
  }
  for (let c = T - 1; c >= 0; c--) { await kb.keyboard.press('ArrowLeft'); await idle(kb); await cmp(c, 'backward') }
  check(`slide ${n}: keyboard states match direct loads (${T} clicks, forward and backward)`, worst <= 0.002, `worst ${(100 * worst).toFixed(3)}% of pixels at ${worstAt}`)
}

// ------------------------------------------------------------------------------- 3. chart coordinates vs data
async function chartCheck(slide, clicks, plotSel, ptSel, source) {
  await go(page, `/${slide}?clicks=${clicks}`)
  const pts = await page.evaluate(([plotSel, ptSel]) => [...document.querySelectorAll(plotSel)].flatMap((plot) => {
    const a = k => Number(plot.dataset[k])
    return [...plot.querySelectorAll(ptSel)].map((g) => {
      const m = /translate\(([-\d.]+),\s*([-\d.]+)\)/.exec(g.getAttribute('transform') || g.querySelector('.mark')?.getAttribute('transform') || '')
      const x = Number(m[1]); const y = Number(m[2])
      return {
        arm: g.dataset.arm, dsn: Number(g.dataset.dsn), tc: Number(g.dataset.tc),
        dsnFromPx: a('x0') + (x - a('px0')) / (a('px1') - a('px0')) * (a('x1') - a('x0')),
        tcFromPx: a('y0') + (y - a('py0')) / (a('py1') - a('py0')) * (a('y1') - a('y0')),
      }
    })
  }), [plotSel, ptSel])
  const bad = pts.filter((p) => {
    const want = source[p.arm]
    return !want || Math.abs(want.dsn - p.dsn) > 1e-12 || Math.abs(want.tc - p.tc) > 1e-12 || Math.abs(p.dsnFromPx - want.dsn) > 0.005 || Math.abs(p.tcFromPx - want.tc) > 0.0005
  })
  check(`slide ${slide}: ${pts.length} plotted points equal research.json and their pixel positions`, pts.length > 0 && bad.length === 0, bad.map(b => b.arm).join(', '))
}
await chartCheck(17, 3, '.plot22', '.pt22', DATA.s22.arms)
await chartCheck(18, 1, '.plot21', '.pt21', DATA.s21.arms)
await chartCheck(29, 0, '.plot-ci', '.pt-ci', DATA.s22.arms)
// headline numbers as rendered
const want53 = `${Math.round(100 * DATA.s22.derived.dsn_reduction_blx_vs_rule)}%`
const p2 = x => `${(Math.round(100 * x * 100 + 1e-9) / 100).toFixed(2)}%` // the deck's pct(x, 2)
const A22 = DATA.s22.arms
const txt = (sel) => page.evaluate(q => [...document.querySelectorAll(`.slidev-page-active ${q}`)].map(e => e.innerText).join(' | '), sel)
await go(page, '/17?clicks=5')
const callout = await txt('.callout')
check('slide 17 headline shows the computed toxicity reduction and over-budget shares', callout.includes(want53) && callout.includes('fewer mean severe-neutropenia days') && callout.includes(A22.BLX.dsn.toFixed(2)) && callout.includes(A22.RULE.dsn.toFixed(2)) && callout.includes(p2(A22.BLX.viol)) && callout.includes(p2(A22.RULE.viol)) && callout.includes(`${Math.round(100 * DATA.s22.derived.viol_reduction_all_rel)}% fewer`), callout.replace(/\s+/g, ' '))
await go(page, '/17?clicks=6')
const sens = DATA.s22.subgroups.sensitive
const sensText = await txt('.sens')
check('slide 17 shows the susceptible-subgroup over-budget shares and their definition', sensText.includes(`${Math.round(100 * sens.arms.RULE.viol)}%`) && sensText.includes(`${Math.round(100 * sens.arms.BLX.viol)}%`) && sensText.includes(String(sens.n)) && sensText.includes('without any learned policy'), sensText.replace(/\s+/g, ' '))
await go(page, '/17?clicks=7')
const stats = await txt('.stats')
const H4 = DATA.s22.contrasts.find(c => c.id === 'BLX-RULE')
check('slide 17 states the lower tumor control and the inconclusive confirmatory tests', stats.includes(A22.BLX.tc.toFixed(3)) && stats.includes(A22.RULE.tc.toFixed(3)) && stats.includes(H4.decision) && stats.includes(`${DATA.s22.confirmatory_established} of 4`), stats.replace(/\s+/g, ' '))
// the population counts (slide 6) come from the cohort ledger, the configuration and the S22 test cohort
await go(page, '/6?clicks=3')
const split = await txt('.split')
const T0 = DATA.training
check('slide 6 shows the verified training, validation and test counts', [T0.training_patients, T0.training_configurations, T0.episodes_per_run, DATA.method.selection.configurations, DATA.s22.cohort.configurations].every(v => split.includes(v.toLocaleString('en-US'))) && split.includes(`${DATA.method.selection.patients}`) && split.includes(`${DATA.s22.cohort.patients}`), split.replace(/\s+/g, ' '))
// the clinical statistic (slide 3) and the three thresholds (slide 7)
await go(page, '/3?clicks=3')
const defs = await txt('.defs')
check('slide 3 shows the verified statistic with its source and separates severe from febrile neutropenia', defs.includes('2.6%') && defs.includes('Pathak et al. 2015') && defs.includes('Severe neutropenia') && defs.includes('Febrile neutropenia'), defs.replace(/\s+/g, ' '))
await go(page, '/7?clicks=4')
const ths = await txt('.ths')
const E = DATA.method.env
check('slide 7 shows the three distinct thresholds from the configuration', ths.includes(`${E.severe_anc} × 10⁹/L`) && ths.includes(`${E.anc_hold_threshold} × 10⁹/L`) && ths.includes(`${DATA.method.lex.budget_days} days`), ths.replace(/\s+/g, ' '))
await go(page, '/9?clicks=4')
const hyp = await txt('.hyp')
check('slide 9 hyperparameter line equals the configuration', hyp.includes(`MLP ${DATA.method.td3.hidden_sizes.join('-')}`) && hyp.includes(`batch ${DATA.method.td3.batch_size}`) && hyp.includes(DATA.method.td3.buffer_size.toLocaleString('en-US')) && hyp.includes(`τ ${DATA.method.td3.tau}`), hyp)
// slide 11: P02's real belief, three visits x four reference doses
await go(page, '/11?clicks=3')
const bel = await page.evaluate(() => ({ dots: document.querySelectorAll('.slidev-page-active .ch-line circle').length, text: [...document.querySelectorAll('.slidev-page-active .ch-line')].map(e => e.textContent).join(' ') }))
const EXV = DATA.demo.belief_example.visits
const bv = d => EXV.find(v => v.day === d)
check('slide 11 plots the cached P02 belief (12 points) with its probabilities and doses', bel.dots === 12 && bel.text.includes(`${Math.round(100 * bv(0).p_tolerant)}%`) && bel.text.includes(`${Math.round(100 * bv(21).p_tolerant)}%`) && bel.text.includes('<1%') && [0, 21, 63].every(d => bel.text.includes(`dose ${Math.round(bv(d).dose)}`)), `${bel.dots} points; ${bel.text}`)
// slide 16: every cell of the 2 x 2 and the rule reference
await go(page, '/16?clicks=4')
const cells = await txt('.cell, .rule')
const cellOk = ['TD3n', 'BTD3', 'LXn', 'BLX', 'RULE'].every(id => cells.includes(A22[id].tc.toFixed(3)) && cells.includes(A22[id].dsn.toFixed(2)) && cells.includes(p2(A22[id].viol)))
check('slide 16 ablation cells equal research.json (tumor control, severe days, over budget)', cellOk, cells.replace(/\s+/g, ' ').slice(0, 200))
// slide 18: one matched-toxicity row per comparator, with the report's call
await go(page, '/18?clicks=3')
const frows = await page.evaluate(() => [...document.querySelectorAll('.slidev-page-active .frow')].map(e => e.textContent.replace(/\s+/g, ' ').trim()))
const callOf = m => (m.claim.startsWith('withheld') ? 'withheld' : m.claim)
check('slide 18 shows the 7 S21 matched-toxicity contrasts with their calls', frows.length === 7 && DATA.s21.matched_toxicity.every(m => frows.some(r => r.endsWith(callOf(m)))), frows.join(' | '))
// the treatment course (slide 14) is the cached P02 episode: every bar height is its dose
await go(page, '/14?clicks=3')
const course = await page.evaluate(() => ({
  bars: [...document.querySelectorAll('.slidev-page-active .bar')].map(g => ({ day: Number(g.dataset.day), dose: Number(g.dataset.dose), h: Number(g.querySelector('rect').getAttribute('height')) })),
  text: document.querySelector('.slidev-page-active .cmp-box')?.innerText || '',
}))
const T = DATA.demo.trajectories
const shrink = o => `${100 - Math.round(100 + o.pct_change_d189)}%`
const barsOk = course.bars.length === T.blx.visits.length && course.bars.every((b, i) => b.day === T.blx.visits[i].day && Math.abs(b.dose - T.blx.visits[i].dose) < 1e-9 && Math.abs(b.h - 78 * b.dose / 100) < 0.01)
check('slide 14 dose bars equal the cached P02 doses', barsOk, JSON.stringify(course.bars.map(b => Math.round(b.dose))))
check('slide 14 outcome lines equal the cached P02 outcomes', course.text.includes(`${T.blx.dsn_days} severe days`) && course.text.includes(`${T.rule_opt.dsn_days} severe days`) && course.text.includes(shrink(T.blx)) && course.text.includes(shrink(T.rule_opt)), course.text.replace(/\s+/g, ' '))
// the belief detail (backup 11)
await go(page, '/31')
const belief = await page.evaluate(() => document.querySelector('.b6')?.innerText || '')
const pv = d => DATA.demo.belief_example.visits.find(v => v.day === d).p_tolerant
check('backup 11 shows the cached belief values of P02 (days 0, 21, 63)', belief.includes(`${Math.round(100 * pv(0))}%`) && belief.includes(`${Math.round(100 * pv(21))}%`) && (pv(63) < 0.005 ? belief.includes('<1%') : belief.includes(`${Math.round(100 * pv(63))}%`)), '')

// ------------------------------------------------------------------------------- 4. presenter, overview, fullscreen
const pres = await newPage({ width: 1600, height: 900 })
await go(pres, '/presenter/10?clicks=1')
const presInfo = await pres.evaluate(() => ({ text: document.body.innerText, frames: document.querySelectorAll('.slidev-page').length }))
check('presenter mode shows speaker notes (slide 10, with the hand-off)', presInfo.text.includes('HANDOFF: So the filter turns noisy blood counts') && presInfo.text.includes('SAMER'), '')
check('presenter mode renders the current slide and the next preview', presInfo.frames >= 2, `${presInfo.frames} slide frames`)
await pres.screenshot({ path: join(OUT, 'presenter-slide10.png') })
await go(pres, '/presenter/17?clicks=5')
const pres17 = await pres.evaluate(() => document.body.innerText)
check('presenter mode shows the timer and the notes of slide 17', pres17.includes('AKASH') && pres17.includes('53% fewer severe-neutropenia days') && /\d+:\d\d/.test(pres17), '')
await pres.screenshot({ path: join(OUT, 'presenter-slide17.png') })
await go(page, '/3')
await page.keyboard.press('o'); await page.waitForTimeout(900)
const overview = await page.evaluate(() => document.querySelectorAll('.slidev-page').length)
check('overview mode (key o) shows every slide', overview >= total, `${overview} slide frames`)
await page.screenshot({ path: join(OUT, 'overview.png') })
await page.keyboard.press('Escape'); await page.waitForTimeout(400)
await go(page, '/1')
await page.keyboard.press('f'); await page.waitForTimeout(600)
const fs = await page.evaluate(() => !!document.fullscreenElement)
check('fullscreen key (f) enters fullscreen', fs)
await page.evaluate(() => document.fullscreenElement && document.exitFullscreen())

// ------------------------------------------------------------------------------- 5. demo link and QR code
await go(page, '/20?clicks=1')
const link = await page.evaluate(() => { const a = document.querySelector('a.cta'); return a && { href: a.href, target: a.target, rel: a.rel } })
check('demo button opens the existing Space in a new tab', link && link.href === DATA.demo.space_url && link.target === '_blank' && link.rel.includes('noopener'), JSON.stringify(link))
const qrBox = await page.evaluate(() => { const r = document.querySelector('img.qr').getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height } })
const qrPng = PNG.sync.read(await page.screenshot({ clip: { x: qrBox.x - 12, y: qrBox.y - 12, width: qrBox.width + 24, height: qrBox.height + 24 } }))
const qr = jsQR(new Uint8ClampedArray(qrPng.data), qrPng.width, qrPng.height)
check('QR code on the rendered slide decodes to the demo URL', qr?.data === DATA.demo.space_url, qr?.data || 'not decoded')
for (const url of [DATA.demo.space_url, DATA.demo.app_url]) {
  try {
    const r = await fetch(url, { method: 'GET', redirect: 'follow' })
    check(`public demo answers: ${url}`, r.ok, `HTTP ${r.status}`)
  }
  catch (e) { check(`public demo answers: ${url}`, false, String(e)) }
}

check('no external requests from the deck (offline-ready)', external.length === 0, [...new Set(external)].slice(0, 5).join(', '))
check('no console errors, page errors or failed requests', errors.length === 0, errors.slice(0, 5).join(' | '))

await browser.close()
server?.close()
writeFileSync(join(OUT, 'check-report.json'), `${JSON.stringify({ base, when: new Date().toISOString(), passed: results.filter(r => r.ok).length, failed: fail.length, results }, null, 1)}\n`)
console.log(`\n${results.length - fail.length}/${results.length} checks passed`)
if (fail.length) { console.log(fail.join('\n')); process.exit(1) }
