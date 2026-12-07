import { defineConfig } from 'unocss'

// Slidev enables UnoCSS "attributify", which would turn SVG presentation attributes into CSS utilities:
// <text font-size="14"> would become font-size: 3.5rem and <rect width="18"> width: 4.5rem. The charts and
// illustrations are plain SVG, so drop every attributify utility generated from an SVG geometry or paint attribute.
const SVG_ATTRS = /^\[(?:font-size|font-weight|font-style|font-family|letter-spacing|width|height|opacity|fill|fill-opacity|stroke|stroke-width|stroke-opacity|stroke-linecap|stroke-linejoin|stroke-dasharray|text-anchor|transform|x|y|r|rx|ry|cx|cy|d|clip-path|dominant-baseline)[~=]/

export default defineConfig({
  postprocess: [
    (util) => {
      if (SVG_ATTRS.test(util.selector))
        util.entries = []
    },
  ],
})
