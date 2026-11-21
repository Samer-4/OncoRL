#!/usr/bin/env node
/* Render race cases with the static build's own race.js (developer tool; not deployed).
 *   node showcase/dev/static_render.js <static_space_dir> <cases.json> <out.jsonl>
 * Each case {patient, anc, noise, seed, day, prev} becomes one JSON line: {banner, patient, cards[3], figures[3], day}.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const zlib = require("zlib");

const [dir, casesPath, outPath] = process.argv.slice(2);
const OCRace = require(path.resolve(dir, "assets", "race.js"));
const data = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(dir, "data", "demo_data.json.gz"))).toString("utf8"));
const ui = JSON.parse(fs.readFileSync(path.join(dir, "data", "ui.json"), "utf8"));
const race = OCRace.create(data, ui);
const cases = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const fd = fs.openSync(outPath, "w");
for (const c of cases) {
  fs.writeSync(fd, JSON.stringify(race.render(c.patient, c.anc, c.noise, c.seed, c.day, c.prev)) + "\n");
}
fs.closeSync(fd);
