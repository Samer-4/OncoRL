// Serves the production build (dist/) on http://127.0.0.1:4173 with no external dependencies.
//   npm run build && npm run serve        (then open the URL; the deck uses hash routing: /#/1, /#/presenter/1)
import { createReadStream, existsSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = fileURLToPath(new URL('../dist/', import.meta.url))
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.woff2': 'font/woff2', '.json': 'application/json', '.txt': 'text/plain; charset=utf-8', '.ico': 'image/x-icon' }

export function serve(port = Number(process.env.PORT || 4173)) {
  if (!existsSync(join(ROOT, 'index.html'))) throw new Error('dist/index.html missing: run npm run build first')
  const server = createServer((req, res) => {
    const path = normalize(decodeURIComponent((req.url || '/').split('?')[0])).replace(/^(\.\.[/\\])+/, '')
    let file = join(ROOT, path)
    if (!file.startsWith(ROOT) || !existsSync(file) || statSync(file).isDirectory()) file = join(ROOT, 'index.html')
    res.writeHead(200, { 'Content-Type': TYPES[extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' })
    createReadStream(file).pipe(res)
  })
  return new Promise(resolve => server.listen(port, '127.0.0.1', () => resolve(server)))
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const s = await serve()
  console.log(`OncoRL deck: http://127.0.0.1:${s.address().port}/  (presenter: /#/presenter/1)`)
}
