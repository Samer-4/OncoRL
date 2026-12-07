// Generates public/qr-demo.svg (and a PNG for the decode check) for the existing public demo, then decodes the PNG
// to confirm it encodes exactly the demo URL.   node scripts/make-qr.mjs   (npm run qr)
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import jsQR from 'jsqr'
import { PNG } from 'pngjs'
import QRCode from 'qrcode'

const HERE = dirname(fileURLToPath(import.meta.url))
const data = JSON.parse(readFileSync(join(HERE, '..', 'data', 'research.json'), 'utf8'))
const url = data.demo.space_url
const opts = { errorCorrectionLevel: 'M', margin: 2, color: { dark: '#1D1D1FFF', light: '#FFFFFFFF' } }
const svg = await QRCode.toString(url, { ...opts, type: 'svg' })
writeFileSync(join(HERE, '..', 'public', 'qr-demo.svg'), svg)
const pngPath = join(HERE, '..', 'check-output', 'qr-demo.png')
await import('node:fs').then(fs => fs.mkdirSync(dirname(pngPath), { recursive: true }))
await QRCode.toFile(pngPath, url, { ...opts, width: 600 })
const png = PNG.sync.read(readFileSync(pngPath))
const decoded = jsQR(new Uint8ClampedArray(png.data), png.width, png.height)
if (!decoded || decoded.data !== url) {
  console.error(`QR decode mismatch: ${decoded?.data}`)
  process.exit(1)
}
console.log(`public/qr-demo.svg encodes ${decoded.data} (decoded and verified)`)
