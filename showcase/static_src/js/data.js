// Data loading with integrity checks. The browser never generates trajectories: it only replays cached
// simulator output, and refuses any file whose checksum or identity does not match the manifest.

export class IntegrityError extends Error {}

const GRID_DAYS = 0.25;
const N_GRID = 757;

async function fetchBytes(url) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

async function sha256Hex(bytes) {
  if (!(globalThis.crypto && crypto.subtle)) return null; // insecure context: checksum not verifiable here
  const d = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function gunzipJSON(bytes) {
  // Some hosts send .gz with Content-Encoding: gzip, so fetch has already inflated it: detect the magic bytes.
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(bytes));
  if (typeof DecompressionStream === "undefined") {
    throw new Error("This browser cannot decompress the data (DecompressionStream is unavailable). Please update it.");
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(stream).text());
}

export async function loadJSON(url) {
  const bytes = await fetchBytes(url);
  return JSON.parse(new TextDecoder().decode(bytes));
}

/** Patient-trajectory store: lazily loads one shard per (policy, ANC model, noise) and validates it. */
export class Store {
  constructor(manifest, base = "data/") {
    this.m = manifest;
    this.base = base;
    this.cache = new Map();
    this.checksums = { verified: 0, skipped: 0 };
    this.validateManifest();
  }

  validateManifest() {
    const m = this.m;
    if (m.schema_version !== 2) throw new IntegrityError(`unexpected manifest schema ${m.schema_version}`);
    const ids = new Set();
    for (const p of m.patients) {
      if (ids.has(p.id)) throw new IntegrityError(`duplicate patient ${p.id}`);
      ids.add(p.id);
      if (!p.patient_id.startsWith(`${m.cohort.name}-`)) throw new IntegrityError(`patient ${p.id} is not a showcase draw`);
    }
    if (m.cohort.index !== 10 || m.cohort.name !== "showcase_demo") throw new IntegrityError("unexpected cohort");
    if (m.units.grid_days !== GRID_DAYS) throw new IntegrityError("unexpected time grid");
  }

  available(pid, anc, noise, seed) {
    const p = this.m.policies[pid];
    const s = p && p.shards[`${anc}|${noise}`];
    if (!s) return false;
    return p.seeded ? s.seeds.includes(String(seed)) : s.seeds.includes("-");
  }

  shard(pid, anc, noise) {
    const k = `${pid}|${anc}|${noise}`;
    if (!this.cache.has(k)) {
      const p = this.load(pid, anc, noise);
      p.catch(() => this.cache.delete(k)); // allow a retry after a failure
      this.cache.set(k, p);
    }
    return this.cache.get(k);
  }

  async load(pid, anc, noise) {
    const pol = this.m.policies[pid];
    const meta = pol && pol.shards[`${anc}|${noise}`];
    if (!meta) throw new IntegrityError(`no data for ${pid} under ${anc}, ${noise}`);
    const bytes = await fetchBytes(this.base + meta.file);
    const h = await sha256Hex(bytes);
    if (h === null) this.checksums.skipped++;
    else if (h !== meta.sha256) throw new IntegrityError(`${meta.file}: checksum mismatch`);
    else this.checksums.verified++;
    const sh = await gunzipJSON(bytes);
    this.validateShard(sh, pid, anc, noise, meta);
    return sh;
  }

  validateShard(sh, pid, anc, noise, meta) {
    const m = this.m;
    const fail = (msg) => { throw new IntegrityError(`${meta.file}: ${msg}`); };
    if (sh.policy !== pid || sh.anc_model !== anc || sh.noise !== noise) fail("policy or setting mismatch");
    if (sh.patients_sha256 !== m.patients_sha256) fail("exported for a different patient set");
    if (sh.cohort.name !== m.cohort.name || sh.cohort.index !== m.cohort.index || sh.cohort.master_seed !== m.cohort.master_seed) fail("cohort mismatch");
    if (sh.grid_days !== GRID_DAYS || sh.n_grid !== N_GRID) fail("time grid mismatch");
    const byId = new Map(m.patients.map((p) => [p.id, p]));
    for (const p of sh.patients) {
      const q = byId.get(p.id);
      if (!q || q.patient_id !== p.patient_id || q.index !== p.index) fail(`patient identity mismatch for ${p.id}`);
    }
    let n = 0;
    for (const [key, ep] of Object.entries(sh.episodes)) {
      const [id, a, nz, pp, seed] = key.split("|");
      if (a !== anc || nz !== noise || pp !== pid) fail(`foreign episode ${key}`);
      const q = byId.get(id);
      if (!q || ep.meta.patient_id !== q.patient_id || ep.meta.seed !== seed) fail(`episode identity ${key}`);
      if (ep.anc_true.length !== N_GRID || ep.sld_true.length !== N_GRID) fail(`trajectory length ${key}`);
      if (!ep.anc_true.every(Number.isFinite) || !ep.sld_true.every(Number.isFinite)) fail(`non-finite values ${key}`);
      const sev = ep.severe_intervals.reduce((s, [x, y]) => s + (y - x), 0);
      if (Math.abs(sev - ep.outcome.dsn_days) > 1e-9) fail(`severe days do not match the outcome ${key}`);
      const base = m.baselines && m.baselines[`${q.index}|${anc}|${noise}`];
      if (base && (Math.abs(ep.baseline.anc_true - base[0]) > 1e-12 || Math.abs(ep.baseline.sld_true - base[1]) > 1e-9)) {
        fail(`baseline differs from the other strategies ${key}`);
      }
      n++;
    }
    if (n !== meta.episodes) fail(`expected ${meta.episodes} episodes, found ${n}`);
  }

  async episode(pid, patient, anc, noise, seed) {
    const sh = await this.shard(pid, anc, noise);
    const s = this.m.policies[pid].seeded ? String(seed) : "-";
    const ep = sh.episodes[`${patient}|${anc}|${noise}|${pid}|${s}`];
    if (!ep) throw new IntegrityError(`no episode for ${patient}, ${pid}, seed ${s}`);
    return ep;
  }
}
