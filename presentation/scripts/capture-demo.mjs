// Captures a real screenshot of the deployed demo (default patient, day 189) for the closing slide.
// Uses the installed Google Chrome through playwright-core. Needs internet; the deck itself does not.
//   node scripts/capture-demo.mjs [--url <app url>]   (npm run capture-demo)
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const HERE = dirname(fileURLToPath(import.meta.url))
const data = JSON.parse(readFileSync(join(HERE, '..', 'data', 'research.json'), 'utf8'))
const i = process.argv.indexOf('--url')
const url = i > 0 ? process.argv[i + 1] : data.demo.app_url
const out = join(HERE, '..', 'public', 'demo-screenshot.jpg')

const browser = await chromium.launch({ executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 })
await page.goto(url, { waitUntil: 'networkidle' })
await page.waitForFunction(() => {
  const e = window.__oncorl && window.__oncorl.explorer
  return e && e.panels.length >= 3 && e.panels.every(p => p.state === 'ready') && document.querySelectorAll('.panel .tumour-svg').length >= 3
}, null, { timeout: 30000 })
const state = await page.evaluate(() => { const e = window.__oncorl.explorer; return { patient: e.patient, anc: e.anc, noise: e.noise, seed: e.seed, panels: e.panels.map(p => p.pid) } })
const want = data.demo.defaults
if (state.patient !== want.patient || state.anc !== want.anc || state.noise !== want.noise || state.seed !== want.seed || state.panels.join() !== want.panels.join())
  throw new Error(`live demo defaults differ from the manifest: ${JSON.stringify(state)}`)
await page.click('#btn-end')
await page.waitForTimeout(800)
// place the panels just below the sticky header and player
const top = await page.evaluate(() => {
  const sticky = [...document.querySelectorAll('header, #player')].reduce((h, el) => h + el.getBoundingClientRect().height, 0)
  return document.querySelector('#panels').getBoundingClientRect().top + window.scrollY - sticky - 14
})
await page.evaluate(y => window.scrollTo(0, y), top)
await page.waitForTimeout(400)
await page.screenshot({ path: out, type: 'jpeg', quality: 86, clip: { x: 0, y: 0, width: 1440, height: 860 } })
await browser.close()
console.log(`saved ${out} from ${url} (${JSON.stringify(state)})`)
