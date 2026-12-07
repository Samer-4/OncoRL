// Quick screenshots during development: node scripts/shot.mjs <slide> <clicks...> [--out dir] [--url base]
import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright-core'

const args = process.argv.slice(2)
const opt = (k, d) => { const i = args.indexOf(k); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v }
const out = opt('--out', process.env.SHOT_OUT || 'check-output/dev')
const base = opt('--url', 'http://localhost:3030')
const [slide, ...clicks] = args
mkdirSync(out, { recursive: true })
const browser = await chromium.launch({ executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true })
const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 })
const errs = []
page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') errs.push(`[${m.type()}] ${m.text()}`) })
page.on('pageerror', e => errs.push(`[pageerror] ${e.message}`))
for (const c of (clicks.length ? clicks : ['0'])) {
  await page.goto(`${base}/?r=${Date.now()}#/${slide}?clicks=${c}`, { waitUntil: 'networkidle' }) // full reload: a direct jump, not a click
  await page.waitForTimeout(1200)
  const f = join(out, `s${String(slide).padStart(2, '0')}-c${c}.png`)
  await page.screenshot({ path: f })
  console.log(f)
}
await browser.close()
if (errs.length) console.log(errs.slice(0, 20).join('\n'))
