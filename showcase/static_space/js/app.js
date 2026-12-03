// OncoRL showcase bootstrap: tabs, data loading and error states. Research simulation only.
import { loadJSON, Store } from "./data.js";
import { Explorer } from "./explorer.js";
import { Population } from "./population.js";
import { h } from "./util.js";

const state = { explorer: null, population: null, popData: null, popError: null, tab: "explorer" };
window.__oncorl = state; // read-only hook for the automated browser checks (showcase/dev/static_ui_check.py)
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------------------------------ tabs
const TABS = { explorer: ["tab-explorer", "view-explorer"], results: ["tab-results", "view-results"] };

function selectTab(name, { focus = false, push = true } = {}) {
  state.tab = name;
  for (const [k, [tab, view]] of Object.entries(TABS)) {
    const on = k === name;
    $(tab).setAttribute("aria-selected", String(on));
    $(tab).tabIndex = on ? 0 : -1;
    $(view).hidden = !on;
  }
  if (name !== "explorer" && state.explorer) state.explorer.pause();
  if (name === "results") ensurePopulation();
  if (focus) $(TABS[name][0]).focus();
  if (push) history.replaceState(null, "", name === "results" ? "#results" : "#explorer");
}

for (const [k, [tab]] of Object.entries(TABS)) {
  $(tab).addEventListener("click", () => { selectTab(k); window.scrollTo({ top: 0 }); });
  $(tab).addEventListener("keydown", (e) => {
    if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) {
      e.preventDefault();
      const other = k === "explorer" ? "results" : "explorer";
      selectTab(e.key === "Home" ? "explorer" : e.key === "End" ? "results" : other, { focus: true });
    }
  });
}
window.addEventListener("hashchange", () => selectTab(location.hash === "#results" ? "results" : "explorer", { push: false }));

// ------------------------------------------------------------------------------------------ explorer
let statusTimer = null;
function explorerStatus(msg, kind = "") {
  const el = $("explorer-status");
  el.className = `status ${kind}`;
  el.textContent = msg;
  clearTimeout(statusTimer);
  if (msg && !kind) statusTimer = setTimeout(() => { el.textContent = ""; }, 3500);
}

async function initExplorer() {
  try {
    const manifest = await loadJSON("data/manifest.json");
    const store = new Store(manifest);
    state.explorer = new Explorer(store, { onStatus: (m) => explorerStatus(m) });
    $("explorer-body").hidden = false;
    if (!manifest.policies.blx) {
      explorerStatus("Bayesian LexTD3 patient trajectories are unavailable in this data release. The other strategies shown are not our final method.", "error");
      return false;
    }
    explorerStatus("");
    return true;
  } catch (err) {
    console.error("[OncoRL] patient data failed to load:", err);
    explorerStatus("The simulated patient trajectories could not be loaded, so no curves are shown. The population results are still available in the other tab.", "error");
    return false;
  }
}

// ------------------------------------------------------------------------------------------ population
const popPromise = loadJSON("data/population.json").then((d) => { state.popData = d; }).catch((e) => { state.popError = e; });

async function ensurePopulation() {
  if (state.population) return;
  await popPromise;
  if (state.population) return;
  if (state.popError || !state.popData) {
    console.error("[OncoRL] population data failed to load:", state.popError);
    const el = $("results-status");
    el.className = "status error";
    el.textContent = "The research results could not be loaded. Please try reloading the page.";
    return;
  }
  $("results-status").textContent = "";
  $("results-body").hidden = false;
  try {
    state.population = new Population(state.popData);
  } catch (err) {
    console.error("[OncoRL] population view failed:", err);
    const el = $("results-status");
    el.className = "status error";
    el.textContent = "The research results could not be displayed in this browser.";
  }
}

// ------------------------------------------------------------------------------------------ references
const REFS = [
  ["Simulator", [
    ["Ozawa K, Minami H, Sato H. 2007. Cancer Science 98(12):1985–1992. Docetaxel pharmacokinetics and a neutrophil model.", "https://doi.org/10.1111/j.1349-7006.2007.00615.x"],
    ["Friberg LE, et al. 2002. Journal of Clinical Oncology 20:4713–4721. Neutrophil (myelosuppression) model structure and docetaxel estimates.", null],
    ["Kloft C, et al. 2006. Clinical Cancer Research 12:5481–5490. Docetaxel neutrophil estimates.", null],
    ["Hansson EK, et al. 2010. Cancer Chemotherapy and Pharmacology 65:839–848. Docetaxel neutrophil estimates.", null],
    ["Krishnan SM, et al. 2021. CPT: Pharmacometrics & Systems Pharmacology 10:511–521. Lesion-level tumor growth inhibition.", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8129720/"],
  ]],
  ["Reinforcement learning", [
    ["Fujimoto S, van Hoof H, Meger D. 2018. Addressing Function Approximation Error in Actor-Critic Methods. ICML 2018.", "https://arxiv.org/abs/1802.09477"],
    ["Skalse J, Hammond L, Griffin C, Abate A. 2022. Lexicographic Multi-Objective Reinforcement Learning. IJCAI 2022.", "https://doi.org/10.24963/ijcai.2022/476"],
  ]],
  ["External benchmarking (adapted, not exact reproductions)", [
    ["Kiram FME, Youkana I, Saouli R, Susto GA, Kahloul L. 2026. Recurrent Deep Reinforcement Learning for Chemotherapy Control under Partial Observability. arXiv preprint.", "https://arxiv.org/abs/2605.02552"],
    ["Eastman B, Przedborski M, Kohandel M. 2021. Reinforcement learning derived chemotherapeutic schedules for robust patient-specific therapy. Scientific Reports 11:17882.", "https://doi.org/10.1038/s41598-021-97028-6"],
    ["Maier C, Hartung N, Kloft C, Huisinga W, de Wiljes J. 2021. Reinforcement learning and Bayesian data assimilation for model-informed precision dosing in oncology. CPT: Pharmacometrics & Systems Pharmacology 10(3):241–254.", "https://doi.org/10.1002/psp4.12588"],
  ]],
  ["Clinical context", [
    ["Kuderer NM, et al. 2006. Mortality, morbidity, and cost associated with febrile neutropenia in adult cancer patients. Cancer 106(10):2258–2266.", "https://doi.org/10.1002/cncr.21847"],
    ["National Cancer Institute. Infection and Neutropenia during Cancer Treatment.", "https://www.cancer.gov/about-cancer/treatment/side-effects/infection"],
  ]],
];

function buildRefs() {
  const body = $("refs-body");
  for (const [title, items] of REFS) {
    body.append(h("h3", { text: title, style: "margin-top:14px;font-size:15px" }));
    body.append(h("ul", { class: "refs-list" }, items.map(([t, url]) => h("li", {}, url ? [t, " ", h("a", { href: url, rel: "noopener", target: "_blank", text: "Link" })] : [t]))));
  }
  body.append(h("p", { class: "note", text: "Friberg 2002, Kloft 2006 and Hansson 2010 parameter values were read from reprints, as documented in the repository (docs/pharmacometric_v2.md). The simulator combines these published models; it is not clinically validated." }));
}

// ------------------------------------------------------------------------------------------ start
buildRefs();
const wantResults = location.hash === "#results";
selectTab(wantResults ? "results" : "explorer", { push: false });
initExplorer().then((ok) => {
  if (!ok && !wantResults && !state.explorer) selectTab("results");
});
