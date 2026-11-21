"""OncoRL — The Chemotherapy Dosing Race.

Research simulation only. Synthetic patients and non-clinically-validated integrated models. Not for medical
decision-making or drug-dosing recommendations.

Every curve, dose and number shown here comes from the cached simulator export in data/demo_data.json.gz (built by
showcase/export_demo_data.py from frozen OncoRL v2 policies and the unchanged simulator). Nothing is simulated,
trained or invented at run time. If the cache is missing, the app stops with an actionable error.

Two tabs:
- Population Overview (default): averages over all cached episodes. population.py computes them at start-up and
  documents the aggregation and its uncertainty.
- Explore One Patient: the synchronised three-strategy race for one scenario.

    python app.py            # http://127.0.0.1:7860
"""

from __future__ import annotations

import gzip
import html
import json
import math
import os
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

import gradio as gr
from gradio.components.plot import PlotData

import population

HERE = Path(__file__).resolve().parent
DATA_PATH = Path(os.environ.get("ONCORL_DEMO_DATA", HERE / "data" / "demo_data.json.gz"))
CSS_PATH = HERE / "assets" / "style.css"

END_DAY = 189
POLICIES = ("rule", "td3s", "matd3")
COLORS = {"rule": "#5a9e2f", "td3s": "#3b82f6", "matd3": "#0aa6b8"}  # validated: all-pairs CVD and contrast
CORAL = "#ff8c7a"  # toxicity warnings and safety thresholds only (always with a dashed line, icon or label)
INK, MUTED, GRID, CARD = "#e6edf6", "#9fb0c8", "rgba(148,163,184,0.16)", "#0f2038"
SPEEDS = {"Slow": 1, "Normal": 3, "Fast": 7}  # simulated days per tick
KIND = {"rule": "Rule-based benchmark · not learned", "td3s": "Reinforcement learning · one actor",
        "matd3": "Multi-agent RL · two coordinated actors"}
TICK_S = 0.5
DISCLAIMER = ("Research simulation only. Synthetic patients and non-clinically-validated integrated models. "
              "Not for medical decision-making or drug-dosing recommendations.")
ANC_LABEL = {"hansson_2010": "Hansson 2010", "friberg_2002": "Friberg 2002", "kloft_2006": "Kloft 2006",
             "ozawa_2007": "Ozawa 2007"}
NOISE_LABEL = {"clean": "Exact labs (training condition)", "medium": "Noisy labs (robustness test)"}


class DemoDataError(RuntimeError):
    """The cached simulation export is missing or invalid. The app never substitutes fabricated traces."""


# ------------------------------------------------------------------------------------------------ data
def load_data(path: Path = DATA_PATH) -> dict:
    if not Path(path).exists():
        raise DemoDataError(
            f"Demo data not found at {path}.\n"
            "The OncoRL showcase only displays cached simulator outputs and never generates fallback traces.\n"
            "Regenerate the cache from the OncoRL repository root (research environment with PyTorch):\n"
            "    .venv/bin/python showcase/export_demo_data.py\n"
            "It writes showcase/huggingface_space/data/demo_data.json.gz, the file this app reads by default "
            "(override the path with ONCORL_DEMO_DATA).")
    try:
        with gzip.open(path, "rb") as fh:
            d = json.loads(fh.read())
    except (OSError, ValueError) as exc:
        raise DemoDataError(f"Demo data at {path} is not a valid gzip JSON export: {exc}") from exc
    if d.get("schema_version") != 1 or "episodes" not in d:
        raise DemoDataError(f"Demo data at {path} has an unsupported schema (expected schema_version 1).")
    if any("test" in p["patient_id"].split("-")[0] for p in d["patients"]):
        raise DemoDataError("Demo data references a test-cohort patient; refusing to display it.")
    return d


DATA = load_data()
DT = float(DATA["units"]["grid_days"])
PATIENTS = {p["id"]: p for p in DATA["patients"]}
FINDINGS = DATA["research_findings"]
try:
    POP = population.aggregate(DATA)  # descriptive population view of the same cached episodes (no simulation)
except population.PopulationError as exc:
    raise DemoDataError(f"The cached demo data cannot be aggregated for the Population Overview: {exc}") from exc
STRATA = {p["id"]: DATA["label_meta"]["patient_stratum"][str(p["index"])]["tumour_sensitivity"]
          for p in DATA["patients"]}  # selection stratum (research label; never a policy input)


@dataclass(frozen=True)
class Episode:
    key: str
    policy: str
    seed: str
    anc: tuple
    sld: tuple
    cum_dsn: tuple  # cumulative severe-neutropenia days at each 6-hour grid point
    severe: tuple
    labs: tuple
    scans: tuple
    visits: tuple
    outcome: dict
    baseline: dict

    def j(self, day: float) -> int:
        return max(0, min(len(self.anc) - 1, int(round(day / DT))))

    def state(self, day: float) -> dict:
        """Everything displayed for this strategy at simulation day ``day`` (events with day <= ``day``)."""
        vis = [v for v in self.visits if v["day"] <= day + 1e-9]
        last = vis[-1] if vis else None
        nxt = next((v["day"] for v in self.visits if v["day"] > day + 1e-9), None)
        j = self.j(day)
        return {"day": day, "visit": last, "visit_no": len(vis), "next_visit": nxt,
                "dose_so_far": sum(v["dose"] for v in vis), "doses_so_far": sum(v["status"] == "given" for v in vis),
                "mandatory_so_far": sum(v["status"] == "mandatory_hold" for v in vis),
                "requested_so_far": sum(v["status"] == "requested_hold" for v in vis),
                "dsn_so_far": self.cum_dsn[j], "anc_now": self.anc[j], "tumour_pct_now": 100 * self.sld[j] / self.sld[0],
                "last_lab": next((lab for lab in reversed(self.labs) if lab[0] <= day + 1e-9), None)}


@lru_cache(maxsize=512)
def episode(patient: str, anc_model: str, noise: str, policy: str, seed: str) -> Episode:
    s = "-" if policy == "rule" else str(seed)
    key = f"{patient}|{anc_model}|{noise}|{policy}|{s}"
    if key not in DATA["episodes"]:
        raise DemoDataError(f"no cached episode {key}")
    e = DATA["episodes"][key]
    n = len(e["anc_true"])
    sev = [False] * (n - 1)  # interval k = (k dt, (k+1) dt]
    for a, b in e["severe_intervals"]:
        for k in range(int(round(a / DT)), int(round(b / DT))):
            sev[k] = True
    cum, acc = [0.0], 0
    for x in sev:
        acc += x
        cum.append(acc * DT)
    return Episode(key, policy, s, tuple(e["anc_true"]), tuple(e["sld_true"]), tuple(cum), tuple(e["severe_intervals"]),
                   tuple(tuple(x) for x in e["labs"]), tuple(tuple(x) for x in e["scans"]), tuple(e["visits"]),
                   e["outcome"], e["baseline"])


def scenario(patient: str, anc_model: str, noise: str, seed: str) -> dict[str, Episode]:
    return {p: episode(patient, anc_model, noise, p, seed) for p in POLICIES}


@lru_cache(maxsize=256)
def axis_ranges(patient: str, anc_model: str, noise: str, seed: str) -> dict:
    """Shared y ranges for the three cards of one scenario (comparable panel heights)."""
    eps = scenario(patient, anc_model, noise, seed).values()
    tum = [100 * x / e.sld[0] for e in eps for x in e.sld]
    tum += [100 * s[2] / e.sld[0] for e in eps for s in e.scans if s[2] is not None]
    lab = [x[1] for e in eps for x in e.labs if x[1] is not None]
    anc = [x for e in eps for x in e.anc] + lab
    lo = min(min(anc) * 0.8, 0.08)
    hi = max(max(anc) * 1.3, 3.0)
    return {"tumour": [0.0, max(110.0, max(tum) * 1.08)], "anc": [math.log10(lo), math.log10(hi)], "anc_lohi": (lo, hi)}


# ------------------------------------------------------------------------------------------------ figures
def _hover(fmt: str, extra: str) -> str:
    return fmt + f"<extra>{extra}</extra>"


def figure(e: Episode, day: float, prev_day: float | None, rng: dict) -> PlotData:
    """Three stacked panels sharing the simulation clock (0-189 days), drawn up to ``day``."""
    color = COLORS[e.policy]
    j = e.j(day)
    t = [k * DT for k in range(j + 1)]
    data = []
    # --- tumour (row 1: x / y)
    tum = [100 * x / e.sld[0] for x in e.sld[: j + 1]]
    data.append({"type": "scatter", "mode": "lines", "x": t, "y": tum, "line": {"color": color, "width": 2.2},
                 "xaxis": "x", "yaxis": "y", "name": "simulated tumour size",
                 "hovertemplate": _hover("Day %{x:.1f}<br>Tumour %{y:.1f}% of baseline", "simulated (true)")})
    sc = [s for s in e.scans if s[0] <= day + 1e-9]
    seen = [s for s in sc if s[2] is not None]
    if seen:
        data.append({"type": "scatter", "mode": "markers", "x": [s[0] for s in seen],
                     "y": [100 * s[2] / e.sld[0] for s in seen], "xaxis": "x", "yaxis": "y", "name": "scan",
                     "marker": {"size": 10, "color": CARD, "line": {"color": INK, "width": 2}},
                     "hovertemplate": _hover("Scan day %{x:.0f}<br>Measured %{y:.1f}% of baseline", "CT scan")})
    missing = [s for s in sc if s[2] is None]
    if missing:
        data.append({"type": "scatter", "mode": "markers", "x": [s[0] for s in missing], "y": [3.0] * len(missing),
                     "xaxis": "x", "yaxis": "y", "name": "missed scan",
                     "marker": {"size": 9, "symbol": "x-thin", "color": MUTED, "line": {"color": MUTED, "width": 2}},
                     "hovertemplate": _hover("Scan day %{x:.0f}: missing", "missed scan")})
    data.append({"type": "scatter", "mode": "markers", "x": [t[-1]], "y": [tum[-1]], "xaxis": "x", "yaxis": "y",
                 "name": "now", "marker": {"size": 11, "color": color, "line": {"color": INK, "width": 2}},
                 "hovertemplate": _hover("Day %{x:.1f}<br>Tumour %{y:.1f}% of baseline", "now (true)")})
    # --- neutrophils (row 2: x2 / y2, log scale); thresholds and severe periods as traces (data units on log axes)
    lo, hi = rng["anc_lohi"]
    for a, b in e.severe:
        if a >= day:
            break
        b = min(b, day)
        data.append({"type": "scatter", "mode": "lines", "x": [a, b, b, a, a], "y": [lo, lo, 0.5, 0.5, lo],
                     "fill": "toself", "fillcolor": "rgba(255,140,122,0.28)", "line": {"width": 0},
                     "xaxis": "x2", "yaxis": "y2", "hoverinfo": "skip", "showlegend": False})
    data.append({"type": "scatter", "mode": "lines", "x": [0, END_DAY], "y": [0.5, 0.5], "xaxis": "x2", "yaxis": "y2",
                 "line": {"color": CORAL, "width": 1.6, "dash": "dash"}, "name": "severe neutropenia threshold",
                 "hovertemplate": _hover("Severe neutropenia below 0.5 ×10⁹/L", "threshold")})
    data.append({"type": "scatter", "mode": "lines", "x": [0, END_DAY], "y": [1.5, 1.5], "xaxis": "x2", "yaxis": "y2",
                 "line": {"color": MUTED, "width": 1.2, "dash": "dot"}, "name": "mandatory hold threshold",
                 "hovertemplate": _hover("Dose withheld if the pre-dose count is below 1.5 ×10⁹/L", "hold rule")})
    data.append({"type": "scatter", "mode": "lines", "x": t, "y": list(e.anc[: j + 1]), "xaxis": "x2", "yaxis": "y2",
                 "line": {"color": color, "width": 2.0}, "name": "simulated ANC",
                 "hovertemplate": _hover("Day %{x:.2f}<br>ANC %{y:.2f} ×10⁹/L", "simulated (true)")})
    labs = [lab for lab in e.labs if lab[0] <= day + 1e-9]
    for interim, name, sym in ((0, "pre-dose lab", "circle"), (1, "interim lab (day 7 / 14)", "circle-open")):
        pts = [lab for lab in labs if lab[2] == interim and lab[1] is not None]
        if pts:
            col = [CORAL if p[1] < 0.5 else INK for p in pts]  # a severe reading the strategy can see
            data.append({"type": "scatter", "mode": "markers", "x": [p[0] for p in pts], "y": [p[1] for p in pts],
                         "xaxis": "x2", "yaxis": "y2", "name": name,
                         "marker": {"size": 8 if interim else 9, "symbol": sym, "color": col,
                                    "line": {"color": col, "width": 1.6}},
                         "hovertemplate": _hover("Lab day %{x:.0f}<br>Measured ANC %{y:.2f} ×10⁹/L", name)})
    held = [v for v in e.visits if v["day"] <= day + 1e-9 and v["status"] != "given"]
    for st, sym, col, label in (("mandatory_hold", "x", CORAL, "mandatory hold: pre-dose ANC below 1.5"),
                                ("requested_hold", "diamond-open", MUTED, "requested hold (one-week delay)")):
        pts = [v for v in held if v["status"] == st]
        if pts:
            data.append({"type": "scatter", "mode": "markers", "x": [v["day"] for v in pts],
                         "y": [v["anc_measured"] for v in pts], "xaxis": "x2", "yaxis": "y2", "name": label,
                         "marker": {"symbol": sym, "size": 15, "color": col, "line": {"color": col, "width": 2}},
                         "hovertemplate": _hover("Day %{x:.0f}<br>Pre-dose ANC %{y:.2f} ×10⁹/L", label)})
    gone = [lab for lab in labs if lab[1] is None]
    if gone:
        data.append({"type": "scatter", "mode": "markers", "x": [p[0] for p in gone], "y": [lo * 1.25] * len(gone),
                     "xaxis": "x2", "yaxis": "y2", "name": "missing lab",
                     "marker": {"size": 8, "symbol": "x-thin", "color": MUTED, "line": {"color": MUTED, "width": 2}},
                     "hovertemplate": _hover("Lab day %{x:.0f}: missing (not measured)", "missing lab")})
    # --- doses (row 3: x3 / y3)
    vis = [v for v in e.visits if v["day"] <= day + 1e-9]
    given = [v for v in vis if v["status"] == "given"]

    def comp(v) -> str:
        if "d_tox" in v:
            return (f"<br>toxicity actor proposed {v['d_tox']:.1f}<br>oncology actor adjusted {v['d_adj']:+.1f}")
        return ""

    if given:
        data.append({"type": "bar", "x": [v["day"] for v in given], "y": [v["dose"] for v in given], "width": 4.2,
                     "xaxis": "x3", "yaxis": "y3", "name": "dose given",
                     "marker": {"color": color, "line": {"color": CARD, "width": 1}},
                     "customdata": [comp(v) for v in given],
                     "hovertemplate": _hover("Day %{x:.0f}<br>Given %{y:.1f} mg/m²%{customdata}", "dose given")})
    mand = [v for v in vis if v["status"] == "mandatory_hold"]
    if mand:
        data.append({"type": "bar", "x": [v["day"] for v in mand], "y": [v["request"] for v in mand], "width": 4.2,
                     "xaxis": "x3", "yaxis": "y3", "name": "withheld (mandatory)",
                     "marker": {"color": "rgba(255,140,122,0.10)", "line": {"color": CORAL, "width": 1.6},
                                "pattern": {"shape": "/", "fgcolor": CORAL, "size": 6}},
                     "customdata": [[v["anc_measured"], comp(v)] for v in mand],
                     "hovertemplate": _hover("Day %{x:.0f}<br>Requested %{y:.1f} mg/m², WITHHELD<br>pre-dose ANC "
                                             "%{customdata[0]:.2f} < 1.5 ×10⁹/L%{customdata[1]}", "mandatory hold")})
        data.append({"type": "scatter", "mode": "markers", "x": [v["day"] for v in mand], "y": [4] * len(mand),
                     "xaxis": "x3", "yaxis": "y3", "name": "mandatory hold", "hoverinfo": "skip",
                     "marker": {"symbol": "x", "size": 10, "color": CORAL, "line": {"color": CORAL, "width": 1}}})
    req = [v for v in vis if v["status"] == "requested_hold"]
    if req:
        data.append({"type": "scatter", "mode": "markers", "x": [v["day"] for v in req], "y": [4] * len(req),
                     "xaxis": "x3", "yaxis": "y3", "name": "requested hold (one-week delay)",
                     "marker": {"symbol": "diamond-open", "size": 10, "color": MUTED, "line": {"color": MUTED, "width": 2}},
                     "customdata": [[v["request"], comp(v)] for v in req],
                     "hovertemplate": _hover("Day %{x:.0f}<br>Strategy requested %{customdata[0]:.1f} mg/m² (< 5)"
                                             "<br>→ treatment delayed one week%{customdata[1]}", "requested hold")})
    # emphasis: the decision made since the previous frame
    if prev_day is not None and vis and prev_day < vis[-1]["day"] <= day + 1e-9 and day - prev_day <= 14:
        v = vis[-1]
        y = v["dose"] if v["status"] == "given" else (v["request"] if v["status"] == "mandatory_hold" else 4)
        data.append({"type": "scatter", "mode": "markers", "x": [v["day"]], "y": [y + 6], "xaxis": "x3", "yaxis": "y3",
                     "hoverinfo": "skip", "name": "new decision",
                     "marker": {"symbol": "triangle-down", "size": 13, "color": INK}})
    ticks = list(range(0, END_DAY + 1, 21))
    ax = {"range": [-3, END_DAY + 3], "tickvals": ticks, "gridcolor": GRID, "zeroline": False, "showline": False,
          "tickfont": {"color": MUTED, "size": 11}, "fixedrange": True}
    ay = {"gridcolor": GRID, "zeroline": False, "tickfont": {"color": MUTED, "size": 11}, "fixedrange": True}
    layout = {
        "height": 576, "margin": {"l": 52, "r": 14, "t": 46, "b": 40}, "showlegend": False,
        "paper_bgcolor": CARD, "plot_bgcolor": CARD, "font": {"color": INK, "family": "Inter, system-ui, sans-serif"},
        "hovermode": "closest", "hoverlabel": {"bgcolor": "#13294a", "bordercolor": MUTED, "font": {"color": INK}},
        "bargap": 0, "barmode": "overlay", "dragmode": False,
        "xaxis": {**ax, "anchor": "y", "showticklabels": False, "domain": [0, 1]},
        "yaxis": {**ay, "domain": [0.70, 1.0], "range": rng["tumour"], "ticksuffix": "%"},
        "xaxis2": {**ax, "anchor": "y2", "showticklabels": False, "domain": [0, 1], "matches": "x"},
        "yaxis2": {**ay, "domain": [0.36, 0.62], "type": "log", "range": rng["anc"],
                   "tickvals": [0.1, 0.2, 0.5, 1, 2, 5, 10], "ticktext": ["0.1", "0.2", "0.5", "1", "2", "5", "10"]},
        "xaxis3": {**ax, "anchor": "y3", "domain": [0, 1], "matches": "x",
                   "title": {"text": "day of treatment", "font": {"color": MUTED, "size": 11}, "standoff": 6}},
        "yaxis3": {**ay, "domain": [0.0, 0.26], "range": [0, 112], "tickvals": [0, 25, 50, 75, 100]},
        "shapes": [
            {"type": "line", "xref": "x", "yref": "y", "x0": -3, "x1": END_DAY + 3, "y0": 100, "y1": 100,
             "line": {"color": MUTED, "width": 1, "dash": "dot"}, "layer": "below"},
            {"type": "line", "xref": "x", "yref": "paper", "x0": day, "x1": day, "y0": 0, "y1": 1,
             "line": {"color": INK, "width": 1.4}, "layer": "above"},
        ],
        "annotations": [
            {"text": "<b>Tumour size</b>  % of baseline", "xref": "paper", "yref": "paper", "x": 0, "y": 1.0,
             "yanchor": "bottom", "xanchor": "left", "showarrow": False, "font": {"size": 12, "color": INK}},
            {"text": "<b>Neutrophils</b>  ×10⁹/L, log", "xref": "paper", "yref": "paper", "x": 0,
             "y": 0.625, "yanchor": "bottom", "xanchor": "left", "showarrow": False, "font": {"size": 12, "color": INK}},
            {"text": "╌ severe &lt; 0.5", "xref": "paper", "yref": "paper", "x": 1, "y": 0.625, "yanchor": "bottom",
             "xanchor": "right", "showarrow": False, "font": {"size": 10.5, "color": CORAL}},
            {"text": "<b>Chemotherapy dose</b>  mg/m²", "xref": "paper", "yref": "paper", "x": 0, "y": 0.265,
             "yanchor": "bottom", "xanchor": "left", "showarrow": False, "font": {"size": 12, "color": INK}},
            {"text": f"<b>day {day:.0f}</b>", "xref": "x", "yref": "paper", "x": day, "y": 1.055, "yanchor": "bottom",
             "xanchor": "left" if day < 20 else ("right" if day > 169 else "center"), "showarrow": False,
             "font": {"size": 11, "color": INK}, "bgcolor": "#13294a", "borderpad": 3},
        ],
    }
    return PlotData(type="plotly", plot=json.dumps({"data": data, "layout": layout}, separators=(",", ":")))


# ------------------------------------------------------------------------------------------------ HTML
def _esc(s) -> str:
    return html.escape(str(s))


def _fmt_mg(x: float) -> str:
    return f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def _fmt_pct(x: float) -> str:
    """Signed percent change; one decimal near -100% so a 99.9% shrinkage is never shown as a complete one."""
    return f"{x:+.1f}%" if abs(x) >= 99.5 or abs(x) < 1 else f"{x:+.0f}%"


def card_html(e: Episode, day: float, prev_day: float | None) -> str:
    meta = DATA["policies"][e.policy]
    st = e.state(day)
    v = st["visit"]
    color = COLORS[e.policy]
    seed = "" if e.policy == "rule" else f" · seed {e.seed}"
    fresh = prev_day is not None and v is not None and prev_day < v["day"] <= day + 1e-9 and day - prev_day <= 14
    parts = [f'<div class="oc-card-head" style="--accent:{color}">'
             f'<div class="oc-card-title"><span class="oc-dot"></span>{_esc(meta["label"])}</div>'
             f'<div class="oc-card-kind">{_esc(KIND[e.policy])}{seed}</div></div>']
    if v is None:
        parts.append('<div class="oc-decision"><div class="oc-day">Day 0 / 189</div>'
                     '<div class="oc-muted">Waiting for the first visit…</div></div>')
    else:
        if v["status"] == "given":
            status = f'<div class="oc-status oc-given">✓ Treatment given on day {v["day"]:.0f}</div>'
        elif v["status"] == "mandatory_hold":
            status = (f'<div class="oc-status oc-mandatory">⚠ Dose withheld on day {v["day"]:.0f}: mandatory hold — '
                      f'pre-dose ANC {v["anc_measured"]:.2f} &lt; 1.5 ×10⁹/L. Re-check in 7 days.</div>')
        else:
            status = (f'<div class="oc-status oc-requested">⏸ Treatment delayed on day {v["day"]:.0f}: the strategy '
                      f'requested {_fmt_mg(v["request"])} mg/m² (&lt; 5), which counts as a hold. Re-check in 7 days.</div>')
        comp = ""
        if "d_tox" in v:
            comp = (f'<div class="oc-comp">Toxicity actor proposed <b>{v["d_tox"]:.1f}</b> → oncology actor adjusted '
                    f'<b>{v["d_adj"]:+.1f}</b> → request <b>{_fmt_mg(v["request"])}</b> mg/m²</div>')
        nxt = f'next visit day {st["next_visit"]:.0f}' if st["next_visit"] is not None else "no further visits"
        parts.append(
            f'<div class="oc-decision{" oc-fresh" if fresh else ""}" style="--accent:{color}">'
            f'<div class="oc-day">Day {day:.0f} / 189 <span class="oc-muted">· visit {st["visit_no"]} · {nxt}</span></div>'
            f'<div class="oc-kv"><div><span>Requested</span><b>{_fmt_mg(v["request"])}<small> mg/m²</small></b></div>'
            f'<div><span>Administered</span><b>{_fmt_mg(v["dose"])}<small> mg/m²</small></b></div></div>'
            f'{status}{comp}</div>')
    holds = st["mandatory_so_far"] + st["requested_so_far"]
    parts.append(
        f'<div class="oc-tally"><div><span>Dose so far</span><b>{st["dose_so_far"]:.0f}<small> mg/m²</small></b>'
        f'<small>{st["doses_so_far"]} dose{"" if st["doses_so_far"] == 1 else "s"}</small></div>'
        f'<div><span>Severe neutropenia</span><b class="{"oc-warn" if st["dsn_so_far"] > 0 else ""}">'
        f'{st["dsn_so_far"]:.2f}<small> d</small></b><small>days with ANC &lt; 0.5</small></div>'
        f'<div><span>Holds / delays</span><b>{holds}</b><small>{st["mandatory_so_far"]} mandatory · '
        f'{st["requested_so_far"]} requested</small></div></div>')
    if day >= END_DAY - 1e-9:
        o = e.outcome
        prolonged = o["prolonged_severe"] > 0.5
        parts.append(
            f'<div class="oc-final" style="--accent:{color}"><div class="oc-final-title">Day-189 result</div>'
            f'<div class="oc-final-grid">'
            f'<span>Tumour change</span><b>{_fmt_pct(o["pct_change_d189"])}</b>'
            f'<span>Log tumour reduction</span><b>{o["tumour_control"]:.2f}</b>'
            f'<span>Total chemotherapy</span><b>{o["cum_dose"]:.0f} mg/m² '
            f'<small>({o["n_doses"]} dose{"" if o["n_doses"] == 1 else "s"})</small></b>'
            f'<span>Days of severe neutropenia</span><b class="{"oc-warn" if o["dsn_days"] > 0 else ""}">'
            f'{o["dsn_days"]:.2f}</b>'
            f'<span>Holds / delays</span><b>{o["forced_holds"] + o["requested_holds"]} '
            f'<small>({o["forced_holds"]} mandatory · {o["requested_holds"]} requested)</small></b>'
            f'<span>Severe run &gt; 7 days</span><b class="{"oc-warn" if prolonged else ""}">'
            f'{"⚠ Yes" if prolonged else "No"} <small>(longest {o["longest_severe_run_days"]:.2f} d)</small></b>'
            f'</div></div>')
    return "".join(parts)


def banner_html(eps: dict[str, Episode], day: float) -> str:
    if day < END_DAY - 1e-9:
        return ('<div class="oc-banner">Press <b>▶ Play</b> or drag the day slider. All three strategies share one '
                'simulation clock; their visit dates can differ because holds re-schedule the next visit.</div>')
    o = {p: e.outcome for p, e in eps.items()}
    name = {p: DATA["policies"][p]["short"] for p in eps}
    best_tc = max(o.values(), key=lambda x: x["tumour_control"])["tumour_control"]
    tc_w = [p for p in o if abs(o[p]["tumour_control"] - best_tc) < 1e-9]
    low_dsn = min(x["dsn_days"] for x in o.values())
    dsn_w = [p for p in o if abs(o[p]["dsn_days"] - low_dsn) < 1e-9]
    prol = [name[p] for p in o if o[p]["prolonged_severe"] > 0.5]
    lead = " and ".join(name[p] for p in tc_w)
    safe = " and ".join(name[p] for p in dsn_w) if len(dsn_w) < 3 else "all three (tie)"
    note = ""
    if not set(tc_w) & set(dsn_w):
        note = '<div class="oc-banner-note">Here the strongest tumour response is not the lowest-toxicity outcome.</div>'
    return (f'<div class="oc-banner oc-banner-final"><div><b>Largest tumour reduction:</b> {lead} '
            f'({_fmt_pct(o[tc_w[0]]["pct_change_d189"])})</div>'
            f'<div><b>Fewest severe-neutropenia days:</b> {safe} ({low_dsn:.2f} d)</div>'
            f'<div><b>Severe run longer than 7 days:</b> {", ".join(prol) if prol else "none"}</div>{note}'
            f'<div class="oc-banner-note">One simulated patient under one ANC model, one lab condition and one '
            f'training seed. Averages over all 12 showcase patients are in the Population Overview tab; the research '
            f'results are in “What did the research find?”.</div></div>')


def patient_html(patient: str, anc_model: str, noise: str) -> str:
    p = PATIENTS[patient]
    lab = p["labels"][anc_model]
    e = episode(patient, anc_model, noise, "rule", "-")
    b = e.baseline
    return (f'<div class="oc-patient"><div><span>Synthetic patient</span><b>{_esc(patient)}</b>'
            f'<small>{_esc(p["patient_id"])}</small></div>'
            f'<div><span>ANC model</span><b>{_esc(ANC_LABEL[anc_model])}</b><small>published neutropenia model · '
            f'{"exact" if noise == "clean" else "noisy"} labs</small></div>'
            f'<div><span>Baseline tumour</span><b>{b["sld_scan"]:.0f} mm</b><small>sum of lesion diameters</small></div>'
            f'<div><span>Baseline ANC</span><b>{b["anc_lab"]:.2f}</b><small>×10⁹/L</small></div>'
            f'<div class="oc-research"><span>Research labels · simulator-derived · never seen by any strategy</span>'
            f'<b>tumour sensitivity: {_esc(lab["tumour_sensitivity"])} · toxicity susceptibility: '
            f'{_esc(lab["toxicity_susceptibility"])}</b><small>from a fixed 100 mg/m² reference schedule '
            f'(DSN {lab["fixed100_dsn_days"]:.1f} d, log tumour reduction {lab["fixed100_tumour_control"]:.2f})</small>'
            f'</div></div>')


# ------------------------------------------------------------------------------------------------ text
def _r(x: float, nd: int, sign: bool = False) -> str:
    """Half-up decimal rounding of a saved value (as in the written report), e.g. 0.1415 -> 14.2 %."""
    q = Decimal(repr(round(float(x), 12))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return f"{q:+}" if sign else f"{q}"


def _ci(c: dict) -> str:
    return (f'{_r(c["point"], 3, True)} (bootstrap 95% {_r(c["boot_lo"], 3, True)} to {_r(c["boot_hi"], 3, True)}; '
            f'seed-level 95% {_r(c["t_lo"], 3, True)} to {_r(c["t_hi"], 3, True)}) — {c["called"]}')


def findings_md() -> str:
    c, a, ps = FINDINGS["contrasts"], FINDINGS["arms"], FINDINGS["prolonged_severe_pct"]
    pc = FINDINGS["prolonged_contrasts"]["A2-A1"]
    return f"""
**Study view:** {FINDINGS["view"]}. *Matched-toxicity tumour control* compares day-189 log tumour reduction with the
tuned titration rules at the same average days of severe neutropenia (DSN). A difference is called only when both a
patient bootstrap and a seed-level interval exclude zero.

- **Structured-critic TD3 improved over the original TD3 at matched average DSN:** {_ci(c["A2-A1"])}.
- **Coordinated MATD3 did not show a comparable detectable gain from the new critic:** {_ci(c["C2-C1"])}.
  *(This race shows the established coordinated MATD3 without the structured critic.)*
- **Neither learner established superiority over the ANC-guided rule:** structured TD3 vs rule {_ci(c["A2-D"])};
  coordinated MATD3 (as shown here) vs rule {_ci(c["C1-D"])}.
- **Structured TD3 showed a higher percentage of patients with prolonged severe neutropenia** (a continuous run longer
  than 7 days): {_r(ps["A2"], 1)}% vs {_r(ps["A1"], 1)}% for the original TD3 and {_r(ps["D"], 1)}% under the rule
  (difference vs original TD3 {_r(pc["point"], 1, True)} points, bootstrap 95% {_r(pc["boot_lo"], 1, True)} to
  {_r(pc["boot_hi"], 1, True)}). The coordinated MATD3 shown here: {_r(ps["C1"], 1)}%.

**Why average matching is not individual safety.** Matching *average* DSN across a population says nothing about how
toxicity is distributed. A strategy can reach the same mean by giving some patients no toxicity and others long runs of
severe neutropenia — which is what the higher share of prolonged runs indicates. Individual risk can differ even when
population averages match.

The Population Overview tab averages over the 12 showcase patients and is illustrative only. The research numbers
above come from 100 validation patients × 4 ANC models × 5 training seeds.
"""


HOW_MD = """
**ANC-guided titration rule (benchmark, not learned).** A fixed, pre-written procedure tuned for the research
toxicity budget: start at 80 mg/m², and after each course lower the dose by 20 mg/m² if any measured neutrophil count
fell below 0.5 ×10⁹/L (never below 25 mg/m²; it never increases).

**TD3 — Structured Critic.** One neural network (the *actor*) reads the same measurements a clinic would have — the
pre-dose and day-7/14 blood counts, scheduled CT scans, and the dosing history — and outputs a dose. It was trained by
trial and error over 3,000 simulated treatment courses to maximise tumour shrinkage under a limit on average severe
neutropenia.

**MATD3 — Coordinated Actors.** Two specialised actors: a *toxicity actor* proposes a dose from blood-count
observations, and an *oncology actor* adjusts that proposal by up to ±20 mg/m² using tumour-scan observations. The
race card shows both contributions at every visit.

**What a critic is.** During training only, a second network (the *critic*) estimates how good a dose is in the long
run, and the actor learns from it. The "structured critic" separately learns how this patient's outcome changes with
the dose. A critic is a training device; it is **not** a clinical approval or safety system, and it plays no part in
the race.

**Rules shared by all three.** A dose is withheld whenever the measured pre-dose count is below 1.5 ×10⁹/L
(*mandatory hold*); a request below 5 mg/m² is a *requested hold* (a voluntary one-week delay). After a dose the next
visit is 21 days later; after a hold, 7 days later. Outcomes are scored on day 189.

**What the strategies can see.** Only the lab dots and scan dots. The continuous lines are the simulator's hidden
"true" state, shown for teaching; no strategy ever observes them, the hidden patient parameters, or the future.
"""


def about_md() -> str:
    pv = DATA["provenance"]
    pol = pv["policies"]
    lm = DATA["label_meta"]
    rows = "\n".join(f"| {pid} | `{pol[pid]['run']}` | " + ", ".join(
        f"{s}: `{v['sha256'][:12]}`" for s, v in pol[pid]["seeds"].items()) + " |" for pid in ("td3s", "matd3"))
    return f"""
**Data.** {len(DATA["episodes"])} cached simulator episodes, exported {pv["exported_at"]} by
`{pv["export_script"]}` (git {pv["git_head"][:7]}, branch {pv["git_branch"]}). Every curve, dose and number in the app
is read from this export, and nothing is simulated or invented. `population.py` computes the Population Overview at
start-up from the same episodes.

**Patients.** {len(PATIENTS)} synthetic patients from a dedicated demo cohort ("{pv["patients"]["cohort"]}", cohort
index {pv["patients"]["cohort_index"]}, master seed {pv["patients"]["master_seed"]}). Selection: {pv["patients"]["selection"]}
The research test cohort is {pv["patients"]["test_cohort"]}. Each patient is simulated under four published ANC
models and two lab-noise conditions.

**Verification.** Before exporting, the pipeline reproduced {pv["verification"]["episodes_reproduced"]} saved research
evaluation episodes exactly ({pv["verification"]["mismatches"]} mismatches), and every exported episode was re-checked
against the simulator's own outcome definitions (DSN, longest severe run, tumour control, doses and holds).

**Strategies.** Rule: `{pol["rule"]["source"]}` → `{pol["rule"]["key"]}` ({pol["rule"]["spec"]["name"]}).

| strategy | run (best.pt per seed) | checkpoint sha256 (first 12) |
|---|---|---|
{rows}

**Research labels.** {lm["definition"]}. They are educational classifications only and never a policy input.

**Definitions.** Log tumour reduction = −ln(SLD day 189 / SLD day 0). DSN = days with simulated ANC below 0.5 ×10⁹/L,
at 6-hour resolution. Severe run > 7 days = the longest continuous severe-neutropenia run exceeds 7 days.
"""


# ------------------------------------------------------------------------------------------------ population overview
SHORT = {p: DATA["policies"][p]["short"] for p in POLICIES}
METRICS = {  # summary metric -> (title, reading hint, decimals, unit)
    "log_reduction": ("Log tumour reduction at day 189",
                      "higher = more shrinkage · 0 = no change · 0.69 = halved · 2.30 = 90% smaller", 2, ""),
    "dsn_days": ("Days of severe neutropenia", "days with ANC below 0.5 ×10⁹/L during the 189 days · lower is safer",
                 1, " days"),
    "prolonged_pct": ("Severe run longer than 7 days",
                      "% of episodes with a continuous severe-neutropenia run longer than 7 days · lower is safer", 1,
                      "%"),
    "total_dose": ("Total chemotherapy given", "mean cumulative administered dose · withheld or delayed doses count 0",
                   0, " mg/m²"),
}
POP_PANELS = {
    "tumour": {"series": "tumour_pct", "nd": 2, "fmt": ".1f", "unit": "%", "shape": "linear", "log": False, "var": True,
               "top": 110.0, "title": "<b>Tumour size</b> · mean % of start",
               "caption": "The simulator's true tumour size, which the strategies never see, as a % of each scenario's "
                          "starting size, averaged over the 96 scenarios. 100% means no change. This averages "
                          "percentages; the summary's log tumour reduction averages logarithms, so the two can differ."},
    "anc": {"series": "anc", "nd": 3, "fmt": ".2f", "unit": " ×10⁹/L", "shape": "linear", "log": True, "var": True,
            "title": "<b>Neutrophils</b> · mean ×10⁹/L, log",
            "caption": "The simulator's true neutrophil count, arithmetic mean over the 96 scenarios. "
                       '<span class="oc-coral">╌ severe neutropenia below 0.5</span> · ┄ a dose is withheld if the '
                       "measured pre-dose count is below 1.5. The average can stay above 0.5 while many scenarios are "
                       "below it; the next chart shows how many."},
    "severe": {"series": "severe_pct", "nd": 2, "fmt": ".1f", "unit": "%", "shape": "vh", "log": False, "var": False,
               "top": 10.0, "title": "<b>Severe neutropenia</b> · % of scenarios",
               "caption": "Share of the 96 scenarios whose true ANC is below 0.5 ×10⁹/L in each 6-hour interval. The "
                          "area under each curve equals that strategy's mean days of severe neutropenia. No "
                          "individual-patient lines are drawn here, because this chart already counts scenarios."},
    "dose": {"series": "cum_dose", "nd": 2, "fmt": ".0f", "unit": " mg/m²", "shape": "hv", "log": False, "var": True,
             "top": 0.0, "title": "<b>Drug given so far</b> · mean mg/m²",
             "caption": "Administered doses only. A withheld or delayed dose counts 0, and MATD3's two actor proposals "
                        "are never averaged. The total changes only on visit days, so it is drawn as steps."},
}
BAND_ALPHA = 0.17


def _rgba(color: str, alpha: float) -> str:
    h = color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _vals(arr, nd: int) -> list[float]:
    return [round(float(v), nd) for v in arr]


def _num(x: float, nd: int) -> str:
    """Fixed decimals with a typographic minus; never shows '-0.0'."""
    s = f"{x:.{nd}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "−")


def _end_labels(ends: dict[str, float], rng: list[float], log: bool) -> list[dict]:
    """Direct labels at the right edge (identity never by colour alone), nudged apart so they never overlap."""
    a, b = rng
    pos = {p: ((math.log10(v) if log else v) - a) / (b - a) for p, v in ends.items()}
    order = sorted(pos, key=pos.get)
    gap, ys = 0.1, []
    for p in order:
        v = min(max(pos[p], 0.04), 0.96)
        ys.append(max(v, ys[-1] + gap) if ys else v)
    for i in range(len(ys) - 1, -1, -1):  # keep the top label inside the plot
        ys[i] = min(ys[i], 0.96 if i == len(ys) - 1 else ys[i + 1] - gap)
    return [{"xref": "paper", "yref": "paper", "x": 1, "xanchor": "left", "xshift": 5, "y": y, "yanchor": "middle",
             "showarrow": False, "text": f'<span style="color:{COLORS[p]}">●</span> {SHORT[p]}',
             "font": {"size": 11.5, "color": INK}} for p, y in zip(order, ys)]


@lru_cache(maxsize=16)
def pop_figure(panel: str, show_var: bool) -> PlotData:
    """Mean trajectory per strategy on the common day axis, 95% bootstrap band, optional per-patient lines."""
    cfg = POP_PANELS[panel]
    name, nd, shape, fmt, unit = cfg["series"], cfg["nd"], cfg["shape"], cfg["fmt"], cfg["unit"]
    grid = {"type": "scatter", "mode": "lines", "x0": 0, "dx": DT}  # the common 6-hour grid, days 0-189
    data, extent = [], []
    if show_var and cfg["var"]:
        for p in POLICIES:  # one faint line per patient: its 8 scenarios (and 5 seeds) averaged
            for pid, row in zip(POP.patients, POP.per_patient(p, name)):
                extent += [float(row.min()), float(row.max())]
                data.append({**grid, "y": _vals(row, nd), "name": f"{SHORT[p]} · {pid}", "hoverinfo": "skip",
                             "line": {"color": _rgba(COLORS[p], 0.38), "width": 1, "shape": shape}, "showlegend": False})
    for p in POLICIES:  # band = lower edge, then upper edge filled down to it ("tonexty")
        lo, hi = POP.lo[p][name], POP.hi[p][name]
        extent += [float(lo.min()), float(hi.max())]
        edge = {**grid, "hoverinfo": "skip", "showlegend": False,  # thin edges tell overlapping bands apart
                "line": {"width": 0.8, "color": _rgba(COLORS[p], 0.55), "shape": shape}}
        data.append({**edge, "y": _vals(lo, nd), "name": f"{SHORT[p]} · 95% interval, lower"})
        data.append({**edge, "y": _vals(hi, nd), "name": f"{SHORT[p]} · 95% interval, upper", "fill": "tonexty",
                     "fillcolor": _rgba(COLORS[p], BAND_ALPHA)})
    if panel == "anc":  # thresholds as traces (data units on the log axis)
        data.append({"type": "scatter", "mode": "lines", "x": [0, END_DAY], "y": [0.5, 0.5], "hoverinfo": "skip",
                     "showlegend": False, "name": "severe neutropenia threshold",
                     "line": {"color": CORAL, "width": 1.6, "dash": "dash"}})
        data.append({"type": "scatter", "mode": "lines", "x": [0, END_DAY], "y": [1.5, 1.5], "hoverinfo": "skip",
                     "showlegend": False, "name": "mandatory hold threshold",
                     "line": {"color": MUTED, "width": 1.2, "dash": "dot"}})
    for p in POLICIES:
        m, lo, hi = POP.mean[p][name], POP.lo[p][name], POP.hi[p][name]
        data.append({**grid, "y": _vals(m, nd), "name": SHORT[p],
                     "line": {"color": COLORS[p], "width": 2.4, "shape": shape},
                     "customdata": [[round(float(a), nd), round(float(b), nd)] for a, b in zip(lo, hi)],
                     "hovertemplate": f"%{{y:{fmt}}}{unit}  <span style='color:{MUTED}'>95% "
                                      f"%{{customdata[0]:{fmt}}}–%{{customdata[1]:{fmt}}}</span>"})
    ymin, ymax = min(extent), max(extent)
    ticks = list(range(0, END_DAY + 1, 21))
    ay = {"gridcolor": GRID, "zeroline": False, "tickfont": {"color": MUTED, "size": 11}, "fixedrange": True,
          "ticklabelstandoff": 4}
    if cfg["log"]:
        lo_v, hi_v = min(ymin * 0.85, 0.4), max(ymax * 1.15, 3.0)
        rng = [math.log10(lo_v), math.log10(hi_v)]
        tv = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if lo_v <= t <= hi_v]
        ay.update({"type": "log", "range": rng, "tickvals": tv, "ticktext": [f"{t:g}" for t in tv]})
    else:
        rng = [0.0, max(cfg["top"], ymax * 1.06)]
        ay.update({"range": rng, "ticksuffix": "%" if unit == "%" else ""})
    shapes = []
    if panel == "tumour":
        shapes.append({"type": "line", "xref": "x", "yref": "y", "x0": -2, "x1": END_DAY + 2, "y0": 100, "y1": 100,
                       "line": {"color": MUTED, "width": 1, "dash": "dot"}, "layer": "below"})
    annotations = [{"text": cfg["title"], "xref": "paper", "yref": "paper", "x": 0, "y": 1, "yanchor": "bottom",
                    "xanchor": "left", "yshift": 6, "showarrow": False, "font": {"size": 12.5, "color": INK}}]
    annotations += _end_labels({p: float(POP.mean[p][name][-1]) for p in POLICIES}, rng, cfg["log"])
    layout = {
        "height": 330, "margin": {"l": 50, "r": 74, "t": 34, "b": 42}, "showlegend": False,
        "paper_bgcolor": CARD, "plot_bgcolor": CARD, "font": {"color": INK, "family": "Inter, system-ui, sans-serif"},
        "hovermode": "x unified", "dragmode": False,
        "hoverlabel": {"bgcolor": "#13294a", "bordercolor": MUTED, "font": {"color": INK, "size": 12}},
        "xaxis": {"range": [-2, END_DAY + 2], "tickvals": ticks, "tickangle": 0,  # grid every 21-day cycle
                  "ticktext": [str(t) if t % 42 == 0 or t == END_DAY else "" for t in ticks],  # fits a phone
                  "gridcolor": GRID, "zeroline": False,
                  "tickfont": {"color": MUTED, "size": 11}, "fixedrange": True, "hoverformat": ".2f",
                  "unifiedhovertitle": {"text": "Day %{x:.2f}"},
                  "title": {"text": "day of treatment", "font": {"color": MUTED, "size": 11}, "standoff": 4}},
        "yaxis": ay, "shapes": shapes, "annotations": annotations,
    }
    return PlotData(type="plotly", plot=json.dumps({"data": data, "layout": layout}, separators=(",", ":")))


def pop_plots(show_var: bool) -> list[PlotData]:
    return [pop_figure(k, bool(show_var)) for k in POP_PANELS]


def pop_caption_html() -> str:
    n = {p: POP.n_episodes(p) for p in POLICIES}
    return (
        '<div class="oc-pop-caption" role="note"><b>Who is in these averages?</b> 12 synthetic patients, a '
        '<b>deliberately selected synthetic showcase cohort</b>: four per tumour-sensitivity group, defined by the '
        "response to a fixed 100 mg/m² reference schedule. No strategy's results were used to choose them. They are "
        "<b>not the held-out test population</b> and not a representative sample. Each patient is simulated under 4 "
        f"published neutrophil (ANC) models, with exact and with noisy labs. That gives {POP.n_scenarios} scenarios, "
        f"but they are repeated views of the same {POP.n_patients} patients, not {POP.n_scenarios} independent "
        f'patients.<div class="oc-pop-counts">'
        f'<span><i class="oc-sw" style="background:{COLORS["rule"]}"></i>{SHORT["rule"]}: {n["rule"]} episodes '
        f"(deterministic, one per scenario)</span>"
        f'<span><i class="oc-sw" style="background:{COLORS["td3s"]}"></i>{SHORT["td3s"]}: {n["td3s"]} episodes</span>'
        f'<span><i class="oc-sw" style="background:{COLORS["matd3"]}"></i>{SHORT["matd3"]}: {n["matd3"]} episodes '
        f"</span><span>TD3 and MATD3: {len(POP.seeds['td3s'])} training seeds × {POP.n_scenarios} scenarios. The seed "
        f"episodes are averaged within each scenario first, so every scenario counts once for every strategy.</span>"
        "</div></div>")


def _names(ps: list[str]) -> str:
    return " and ".join(f"<b>{_esc(SHORT[p])}</b>" for p in ps)


def takeaway_html() -> str:
    """Plain-language reading of the point estimates, generated from the data (never typed by hand)."""
    mean = {m: {p: POP.mean[p][m] for p in POLICIES} for m in METRICS}

    def best(m: str, high: bool) -> list[str]:
        v = mean[m]
        t = max(v.values()) if high else min(v.values())
        return [p for p in POLICIES if abs(v[p] - t) < 1e-12]

    tc, ds, pr = best("log_reduction", True), best("dsn_days", False), best("prolonged_pct", False)
    dsn = f"the fewest average days of severe neutropenia ({_num(mean['dsn_days'][ds[0]], 1)})"
    run = (f"the smallest share of episodes with a severe run longer than 7 days "
           f"({_num(mean['prolonged_pct'][pr[0]], 1)}%)")
    s = (f"In this showcase set, {_names(tc)} had the largest average log tumour reduction "
         f"({_num(mean['log_reduction'][tc[0]], 2)}). ")
    s += (f"{_names(ds)} had both {dsn} and {run}." if ds == pr else f"{_names(ds)} had {dsn}, and {_names(pr)} had {run}.")
    if not set(tc) & set(ds):
        s += " Here the strongest average tumour response was not the lowest-toxicity outcome."
    return (f'<div class="oc-banner oc-pop-takeaway">{s}<div class="oc-banner-note">Each average has a wide 95% '
            "interval. With 12 selected patients, these numbers illustrate trade-offs. They do not show which "
            "strategy is better.</div></div>")


def summary_html() -> str:
    tiles = []
    for m, (title, hint, nd, unit) in METRICS.items():
        lo = min(POP.lo[p][m] for p in POLICIES)
        hi = max(POP.hi[p][m] for p in POLICIES)
        pad = 0.06 * ((hi - lo) or 1.0)
        a, b = lo - pad, hi + pad

        def pos(v: float) -> float:
            return 100.0 * (v - a) / (b - a)

        rows = []
        for p in POLICIES:
            mu, lp, hp = POP.mean[p][m], POP.lo[p][m], POP.hi[p][m]
            if p == "rule":
                sub = "deterministic · one episode per scenario"
            else:
                sm = POP.seed_means[p][m]
                sub = f"{len(sm)} training seeds: {_num(float(sm.min()), nd)} to {_num(float(sm.max()), nd)}"
            if m == "prolonged_pct":
                sub = f"{POP.count(p)} of {POP.n_episodes(p)} episodes · {sub}"
            rows.append(
                f'<div class="oc-sum-row" style="--accent:{COLORS[p]}">'
                f'<div class="oc-sum-name"><i class="oc-sw"></i>{_esc(DATA["policies"][p]["label"])}</div>'
                f'<div class="oc-sum-val"><b>{_num(mu, nd)}</b><small>{unit}</small>'
                f'<span class="oc-sum-ci">95% interval {_num(lp, nd)} to {_num(hp, nd)}</span></div>'
                f'<div class="oc-whisker" aria-hidden="true"><i style="left:{pos(lp):.1f}%;width:'
                f'{max(pos(hp) - pos(lp), 0.6):.1f}%"></i><b style="left:{pos(mu):.1f}%"></b></div>'
                f'<div class="oc-sum-sub">{sub}</div></div>')
        tiles.append(f'<div class="oc-sum-tile"><div class="oc-sum-title">{title}</div>'
                     f'<div class="oc-sum-hint">{hint}</div>{"".join(rows)}</div>')
    return (f'<div class="oc-sum-head">Day-189 summary · averages over {POP.n_scenarios} scenarios</div>'
            f'<div class="oc-sum-grid">{"".join(tiles)}</div>'
            '<div class="oc-sum-note">Bars show 95% bootstrap intervals. Patients are resampled, and for TD3 and MATD3 '
            "so are the training seeds. They describe this showcase set only. They are not significance tests, and "
            "overlap or separation is not evidence for or against a difference.</div>")


POP_LEGEND = f"""
<div class="oc-legend oc-pop-legend">
  <span><i class="oc-sw" style="background:{COLORS['rule']}"></i>ANC-guided titration rule</span>
  <span><i class="oc-sw" style="background:{COLORS['td3s']}"></i>TD3 — Structured Critic</span>
  <span><i class="oc-sw" style="background:{COLORS['matd3']}"></i>MATD3 — Coordinated Actors</span>
  <span><i class="oc-band"></i>shaded: 95% bootstrap interval of the average</span>
  <span><i class="oc-thin"></i>faint lines (Show variability): one per patient</span>
</div>
"""

GROUP_BY = {"anc": "ANC model", "noise": "Lab condition", "sensitivity": "Tumour-sensitivity group",
            "patient": "Patient"}


def breakdown_html(by: str, metric: str) -> str:
    """Descriptive subgroup means of one summary metric; grouping keeps patients, ANC models and labs intact."""
    title, _, nd, unit = METRICS[metric]
    cols = {p: POP.group_means(p, metric, by, STRATA) for p in POLICIES}
    head = "".join(f'<th scope="col"><i class="oc-sw" style="background:{COLORS[p]}"></i>{_esc(SHORT[p])}</th>'
                   for p in POLICIES)
    rows = []
    for i, (g, n, _) in enumerate(cols["rule"]):
        label = {"anc": lambda: ANC_LABEL[g], "noise": lambda: NOISE_LABEL[g].split(" (")[0],
                 "sensitivity": lambda: f"{g} sensitivity ({sum(STRATA[p] == g for p in POP.patients)} patients)",
                 "patient": lambda: f"{g} · {STRATA[g]} sensitivity"}[by]()
        cells = "".join(f"<td>{_num(cols[p][i][2], nd)}</td>" for p in POLICIES)
        rows.append(f'<tr><th scope="row">{_esc(label)}</th><td class="oc-n">{n}</td>{cells}</tr>')
    total = "".join(f"<td>{_num(POP.mean[p][metric], nd)}</td>" for p in POLICIES)
    rows.append(f'<tr class="oc-total"><th scope="row">All patients and conditions</th>'
                f'<td class="oc-n">{POP.n_scenarios}</td>{total}</tr>')
    return (f'<div class="oc-breakdown"><div class="oc-breakdown-title">{_esc(title)}'
            f'{f" ({unit.strip()})" if unit else ""} by {GROUP_BY[by].lower()}</div><div class="oc-table-wrap"><table>'
            f'<thead><tr><th scope="col">{GROUP_BY[by]}</th><th scope="col" class="oc-n">scenarios</th>{head}</tr>'
            f'</thead><tbody>{"".join(rows)}</tbody></table></div><div class="oc-sum-note">Descriptive subgroup means. '
            "The seed episodes of each scenario are averaged first. Subgroups are small, overlapping views of the same "
            "12 patients, so a difference between them is not evidence.</div></div>")


def method_md() -> str:
    s = POP.seeds["td3s"]
    return f"""
**What is averaged**

1. **Scenarios.** {POP.n_patients} patients × 4 ANC models × 2 lab conditions = {POP.n_scenarios} scenarios. The
   same scenarios are used for every strategy.
2. **Training seeds.** TD3 and MATD3 were each trained {len(s)} times (seeds {s[0]}–{s[-1]}), and each trained policy
   treated every scenario. That gives {POP.n_episodes("td3s")} episodes per learned strategy.
   - The {len(s)} seed episodes of a scenario are averaged first, so every scenario counts once for every strategy.
   - The rule is deterministic. It has exactly one cached episode per scenario ({POP.n_episodes("rule")}), and
     nothing is copied to match the seeds.
3. **Average.** The unweighted mean of the {POP.n_scenarios} scenario values.
   - The design is balanced, so every patient, ANC model and lab condition carries equal weight.
   - "Severe run longer than 7 days" is the share of all episodes ({POP.n_episodes("rule")} for the rule,
     {POP.n_episodes("td3s")} for each learned strategy). This equals the mean of the per-scenario shares.

**Trajectories**

- **Common day axis.** Every episode caches the simulator's true state every 6 hours on one grid (days 0, 0.25, …,
  189), so all strategies share one day axis. Averages are taken grid point by grid point, without interpolation; the
  lines simply join consecutive 6-hour points.
- **Tumour size** is normalised to each scenario's own day-0 size before averaging.
- **Mean ANC** is an arithmetic mean.
- **Severe-neutropenia share** uses the simulator's own 6-hour severe intervals, so its area equals the mean days of
  severe neutropenia.
- **Cumulative dose** uses administered doses only. Holds count 0, and MATD3's toxicity-actor proposal and
  oncology-actor adjustment are never averaged. It is a step function that changes only on visit days.

**Uncertainty (shaded bands and 95% intervals)**

A pointwise 95% percentile bootstrap with {POP.n_boot:,} replicates and fixed random seed {POP.boot_seed}. It mirrors
the research study's hierarchical bootstrap:

- the {POP.n_patients} patients are resampled with replacement, each carrying all 8 of its scenarios;
- for TD3 and MATD3, the {len(s)} training seeds are also resampled with replacement, independently for each strategy;
- the rule, which has no training seeds, is resampled over patients only;
- ANC models and lab conditions are fixed design conditions, so they are not resampled.

The bands are pointwise, not simultaneous. They show how much these showcase averages depend on which patients and
training runs happen to be included.

**What the intervals are not**

- They are not significance tests.
- They do not describe the held-out test population or real patients.
- Overlapping or separated intervals are not evidence for or against a difference.

The pre-specified research comparisons are in "What did the research find?".

**Variability.** "Show variability" adds one faint line per patient to the tumour, ANC and dose charts. Each line
averages that patient's 8 scenarios and, for TD3 and MATD3, its {len(s)} seeds. The seed ranges in the summary show
the spread across the training runs.
"""


# ------------------------------------------------------------------------------------------------ callbacks
def render(patient: str, anc_model: str, noise: str, seed: str, day: float, prev_day):
    day = float(max(0.0, min(END_DAY, day)))
    # at day 0 the first visit is the fresh decision; otherwise emphasise decisions made since the last frame
    prev = -1.0 if day == 0 else (None if prev_day is None or prev_day < 0 else float(prev_day))
    eps = scenario(patient, anc_model, noise, str(seed))
    rng = axis_ranges(patient, anc_model, noise, str(seed))
    out = [banner_html(eps, day), patient_html(patient, anc_model, noise)]
    for p in POLICIES:
        out += [card_html(eps[p], day, prev), figure(eps[p], day, prev, rng)]
    return [*out, day]


def tick(day: float, speed: str):
    nxt = min(END_DAY, float(day) + SPEEDS.get(speed, 3))
    return nxt, gr.Timer(active=nxt < END_DAY)


def play(day: float):
    start = 0.0 if float(day) >= END_DAY else float(day)
    return start, gr.Timer(active=True)


def restart():
    return 0.0, gr.Timer(active=True)


def pause():
    return gr.Timer(active=False)


def patient_choices() -> list[tuple[str, str]]:
    out = []
    for p in DATA["patients"]:
        sens = {x["tumour_sensitivity"] for x in p["labels"].values()}
        out.append((f'{p["id"]} · tumour sensitivity {"/".join(sorted(sens))}', p["id"]))
    return out


# ------------------------------------------------------------------------------------------------ UI
HEADER = f"""
<div class="oc-hero">
  <div class="oc-eyebrow">OncoRL · research demo</div>
  <h1>OncoRL — The Chemotherapy Dosing Race</h1>
  <div class="oc-tagline">Three treatment strategies. The same virtual patients. Different decisions.</div>
  <p class="oc-question">Can reinforcement learning personalize chemotherapy dosing in a simulated patient?</p>
  <p class="oc-intro">Docetaxel chemotherapy shrinks tumours but also suppresses neutrophils, the white blood cells
  that fight infection. Too little drug lets the tumour grow; too much causes severe neutropenia. Three dosing
  strategies treat the <b>same synthetic patients</b> over a 189-day course: a hand-written blood-count rule and two
  reinforcement-learning agents trained in a pharmacometric simulator. Start with the <b>Population Overview</b>,
  which averages over 12 showcase patients, four neutrophil models, exact and noisy labs, and every training run.
  Then open <b>Explore One Patient</b> to watch the three strategies decide, visit by visit, for one virtual
  patient.</p>
  <div class="oc-disclaimer" role="note">⚠ {DISCLAIMER}</div>
</div>
"""

LEGEND = f"""
<div class="oc-legend">
  <span><i class="oc-sw" style="background:{COLORS['rule']}"></i>ANC rule</span>
  <span><i class="oc-sw" style="background:{COLORS['td3s']}"></i>TD3 — Structured Critic</span>
  <span><i class="oc-sw" style="background:{COLORS['matd3']}"></i>MATD3 — Coordinated Actors</span>
  <span><i class="oc-line"></i>simulated (true) value — hidden from the strategies</span>
  <span><i class="oc-mk"></i>lab / scan measurement the strategy sees (open = interim lab; coral = below 0.5)</span>
  <span><i class="oc-th"></i>severe neutropenia (ANC &lt; 0.5) and its periods</span>
  <span><i class="oc-th2"></i>dose withheld if the measured pre-dose ANC &lt; 1.5</span>
  <span><b class="oc-x">✕</b>&nbsp;mandatory hold (pre-dose ANC &lt; 1.5)</span>
  <span><b class="oc-d">◇</b>&nbsp;requested one-week delay</span>
  <span>▼&nbsp;new decision</span>
</div>
"""


ADVANCED_MD = """
These settings change the scenario shown in the race. **Defaults:** Hansson 2010 ANC model, exact labs and training
seed 0. Seed 0 is simply the first of the five training runs; it was not chosen for its results, and all five are
cached. The seed applies to TD3 and MATD3 only, because the rule is not trained.
"""


def build() -> gr.Blocks:
    first = DATA["patients"][0]["id"]
    with gr.Blocks(title="OncoRL — The Chemotherapy Dosing Race") as demo:
        gr.HTML(HEADER)
        with gr.Tabs(selected="overview", elem_classes="oc-tabs"):
            # ---------------------------------------------------------------- population overview (default)
            with gr.Tab("Population Overview", id="overview", elem_id="tab-overview") as tab_pop:
                gr.HTML(pop_caption_html())
                gr.HTML(takeaway_html())
                gr.HTML(summary_html(), elem_classes="oc-pop-summary")
                show_var = gr.Checkbox(
                    value=False, label="Show variability", elem_classes="oc-var-toggle",
                    info="Adds one faint line per virtual patient to the tumour, ANC and dose charts. Each line "
                         "averages that patient's 8 scenarios and, for TD3 and MATD3, its 5 training seeds. The "
                         "shaded 95% bands are always shown.")
                gr.HTML(POP_LEGEND)
                pop_outs = []
                with gr.Row(elem_classes="oc-pop-grid", equal_height=False):
                    for k, cfg in POP_PANELS.items():
                        with gr.Column(min_width=300, elem_classes=f"oc-pop-col oc-pop-{k}"):
                            pop_outs.append(gr.Plot(value=pop_figure(k, False), show_label=False, container=False,
                                                    elem_classes="oc-plot oc-pop-plot"))
                            gr.HTML(f'<div class="oc-pop-cap">{cfg["caption"]}</div>')
                with gr.Accordion("Break the averages down by ANC model, lab condition or patient", open=False):
                    with gr.Row(equal_height=True):
                        group_by = gr.Radio([(v, k) for k, v in GROUP_BY.items()], value="anc", label="Group by",
                                            scale=3, min_width=260)
                        measure = gr.Dropdown([(v[0], k) for k, v in METRICS.items()], value="log_reduction",
                                              label="Measure", scale=2, min_width=220)
                    breakdown = gr.HTML(breakdown_html("anc", "log_reduction"))
                with gr.Accordion("How these averages and intervals are calculated", open=False):
                    gr.Markdown(method_md())
            # ---------------------------------------------------------------- one patient: the race
            with gr.Tab("Explore One Patient", id="patient", elem_id="tab-patient") as tab_patient:
                with gr.Group(elem_classes="oc-controls"):
                    with gr.Row(equal_height=True):
                        patient = gr.Dropdown(patient_choices(), value=first, label="Synthetic patient", scale=3,
                                              min_width=220)
                    with gr.Accordion("Advanced Research Settings", open=False, elem_classes="oc-advanced"):
                        gr.Markdown(ADVANCED_MD)
                        with gr.Row(equal_height=True):
                            anc = gr.Dropdown([(v, k) for k, v in ANC_LABEL.items()], value="hansson_2010",
                                              label="ANC (neutropenia) model", scale=2, min_width=180)
                            noise = gr.Dropdown([(v, k) for k, v in NOISE_LABEL.items()], value="clean",
                                                label="Lab measurements", scale=2, min_width=200)
                            seed = gr.Dropdown([(f"seed {s}", str(s)) for s in DATA["seeds"]], value="0",
                                               label="RL training seed (TD3 and MATD3)", scale=2, min_width=180)
                    with gr.Row(equal_height=False, elem_classes="oc-playrow"):
                        play_b = gr.Button("▶ Play", variant="primary", scale=1, min_width=100, elem_classes="oc-btn")
                        pause_b = gr.Button("❚❚ Pause", scale=1, min_width=100, elem_classes="oc-btn")
                        restart_b = gr.Button("↺ Restart", scale=1, min_width=100, elem_classes="oc-btn")
                        speed = gr.Radio(list(SPEEDS), value="Normal", label="Playback speed", scale=3, min_width=260)
                    day = gr.Slider(0, END_DAY, value=0, step=1, label="Simulation day — one shared clock for all three",
                                    elem_classes="oc-day-slider")
                info = gr.HTML()
                banner = gr.HTML()
                gr.HTML(LEGEND)
                outs = []
                with gr.Row(elem_classes="oc-race", equal_height=False):
                    for p in POLICIES:
                        with gr.Column(min_width=330, elem_classes=f"oc-col oc-col-{p}"):
                            h = gr.HTML()
                            f = gr.Plot(show_label=False, container=False, elem_classes="oc-plot")
                            outs += [h, f]
        with gr.Accordion("How do these strategies work?", open=False):
            gr.Markdown(HOW_MD)
        with gr.Accordion("What did the research find?", open=False):
            gr.Markdown(findings_md())
        with gr.Accordion("About this demo: data, provenance and definitions", open=False):
            gr.Markdown(about_md())
        gr.HTML(f'<div class="oc-footer">⚠ {DISCLAIMER}</div>')
        prev = gr.State(-1.0)
        timer = gr.Timer(TICK_S, active=False)

        inputs = [patient, anc, noise, seed, day, prev]
        outputs = [banner, info, *outs, prev]
        common = {"show_progress": "hidden", "trigger_mode": "always_last"}
        day.change(render, inputs, outputs, **common)
        for c in (patient, anc, noise, seed):
            c.change(render, inputs, outputs, **common)
        demo.load(render, inputs, outputs, **common)
        timer.tick(tick, [day, speed], [day, timer], **common)
        play_b.click(play, [day], [day, timer], show_progress="hidden")
        pause_b.click(pause, None, [timer], show_progress="hidden")
        restart_b.click(restart, None, [day, timer], show_progress="hidden")
        tab_pop.select(pause, None, [timer], show_progress="hidden")  # no hidden playback behind the overview
        tab_patient.select(render, inputs, outputs, **common)  # redraw at the visible width
        show_var.change(pop_plots, [show_var], pop_outs, **common)
        for c in (group_by, measure):
            c.change(breakdown_html, [group_by, measure], [breakdown], **common)
    return demo


THEME = gr.themes.Base(primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate,
                       font=[gr.themes.Font("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]).set(
    body_background_fill="#0a1628", body_background_fill_dark="#0a1628",
    body_text_color=INK, body_text_color_dark=INK, body_text_color_subdued=MUTED, body_text_color_subdued_dark=MUTED,
    background_fill_primary=CARD, background_fill_primary_dark=CARD,
    background_fill_secondary="#13294a", background_fill_secondary_dark="#13294a",
    block_background_fill=CARD, block_background_fill_dark=CARD, block_border_color="#1d3557",
    block_border_color_dark="#1d3557", block_label_text_color=MUTED, block_label_text_color_dark=MUTED,
    block_title_text_color=INK, block_title_text_color_dark=INK,
    border_color_primary="#1d3557", border_color_primary_dark="#1d3557",
    input_background_fill="#13294a", input_background_fill_dark="#13294a",
    input_border_color="#24406b", input_border_color_dark="#24406b",
    button_primary_background_fill="#14b8a6", button_primary_background_fill_dark="#14b8a6",
    button_primary_background_fill_hover="#2dd4bf", button_primary_background_fill_hover_dark="#2dd4bf",
    button_primary_text_color="#04201c", button_primary_text_color_dark="#04201c",
    button_secondary_background_fill="#13294a", button_secondary_background_fill_dark="#13294a",
    button_secondary_text_color=INK, button_secondary_text_color_dark=INK,
    button_secondary_background_fill_hover="#1d3557", button_secondary_background_fill_hover_dark="#1d3557",
    button_secondary_text_color_hover=INK, button_secondary_text_color_hover_dark=INK,
    button_secondary_border_color="#24406b", button_secondary_border_color_dark="#24406b",
    button_primary_text_color_hover="#04201c", button_primary_text_color_hover_dark="#04201c",
    slider_color="#14b8a6", slider_color_dark="#14b8a6", color_accent="#14b8a6", color_accent_soft="#13294a",
    color_accent_soft_dark="#13294a", link_text_color="#5eead4", link_text_color_dark="#5eead4",
)
demo = build()

if __name__ == "__main__":
    # host and port follow Gradio's own GRADIO_SERVER_NAME / GRADIO_SERVER_PORT (set by Hugging Face Spaces)
    demo.launch(theme=THEME, css=CSS_PATH.read_text() if CSS_PATH.exists() else None)
