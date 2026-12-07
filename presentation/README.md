# OncoRL showcase presentation

An animated research explainer for **OncoRL: Learning to Personalize Chemotherapy Dosing** (Samer Ahmed and
Akashdeep Madhusudhan; faculty advisor Prof. Yifan Hu; Khoury College of Computer Sciences, Northeastern University).
It accompanies the printed poster and the live demo. Core talk: about 4 minutes 45 seconds, 7 slides, plus 5 backup
slides for technical questions.

Research simulation only. Synthetic patients; not for treatment decisions.

## Run it

```bash
cd presentation
npm install
npm run dev          # opens http://localhost:3031 (another Slidev deck may already use Slidev's default 3030)
```

The deck needs no internet. The only external links are the live demo button and QR code on slide 7.

## Presenting

| action | how |
|---|---|
| next / previous animation step | Right / Left arrow, Space, or click (every reveal is a click; nothing advances by itself) |
| next / previous slide, skipping steps | Down / Up arrow |
| fullscreen | `f` |
| presenter view (notes, timer, next-slide preview) | `/#/presenter/1`, or the presenter icon in the bottom-left toolbar |
| overview of all slides | `o`, then click a slide or press Escape |
| jump to a slide | `g`, type the number, Enter (or open `/#/6?clicks=4`) |

Run presenter view in one window on your laptop and the deck in another window on the projector: they stay in sync.
Going backward replays each step in reverse; jumping or reloading lands directly on the exact state.

Speaker notes (with `[click]` cues and timings) are in `slides.md` and in [`PRESENTER_GUIDE.md`](PRESENTER_GUIDE.md).
The demo walkthrough for after slide 7 is [`DEMO_GUIDE.md`](DEMO_GUIDE.md).

## Production build

```bash
npm run build        # static site in dist/ (hash routing, all fonts and images bundled)
npm run serve        # serves dist/ at http://127.0.0.1:4173 (no other dependency)
```

`dist/` works from any static file server. It is not tracked in git.

## Slides

| # | slide | clicks | evidence |
|---|---|---|---|
| 1 | Same chemotherapy. Different patients. | 4 | concept illustration |
| 2 | Too little. Too much. Somewhere in between. | 4 | concept illustration (conceptual curves) |
| 3 | How do we simulate a patient? | 4 | concept illustration; model sources in the footer |
| 4 | How does the agent learn? | 5 | concept illustration |
| 5 | Understanding the patient. Prioritizing toxicity. | 5 | illustration + the agent's actual cached estimates for demo patient P02 |
| 6 | Reducing toxicity without losing sight of tumor control | 7 | actual S22 and S21 results |
| 7 | From simulated patients to more personalized treatment | 4 | actual results, live-demo screenshot and QR |
| 8 to 12 | Backup: architecture, simulator, full results, subgroups, limitations | 0 | actual documentation and results |

Every slide carries a badge that says whether it shows a concept illustration or actual research data.

## Where the numbers come from

No component hard-codes a research number. They all read `data/research.json`, which
`scripts/build-data.mjs` (`npm run data`) generates from the frozen research outputs, recording the SHA-256 of every
source:

- S22 (final study, test cohort 12, medium noise): `results/studies/bayes_lex/report/{arms,subgroups,contrasts,frontier_points,prediction_error}_test_medium.csv` and `training_summary.csv`;
- S21 (literature benchmark, cohort 11): `results/studies/external_benchmark/report/arms_heldout*_medium.csv`, `contrasts_ext_heldout*_medium.csv`;
- the live demo's data: `showcase/data/{manifest,patients,population}.json` and one cached episode shard
  (`showcase/data/episodes/blx/hansson_2010__medium.json.gz`, checked against the manifest's SHA-256) for the real
  belief values on slide 5.

The build fails if any value disagrees with `showcase/data/population.json`, so the deck, the poster and the live demo
cannot drift apart. Nothing was retrained and no experiment was re-run.

Other generated assets:

- `public/qr-demo.svg`: `npm run qr` generates it for the existing Space URL and decodes it to confirm;
- `public/demo-screenshot.jpg`: `npm run capture-demo` takes a real screenshot of the deployed app (default patient,
  day 189), after checking that the live defaults match the manifest. Needs internet.

## Verification

```bash
npm run verify:data  # source hashes unchanged; values re-derived from raw CSVs; spoken numbers match; no em dashes
npm run build && npm run check
```

`npm run check` (`scripts/check-deck.mjs`) drives the installed Google Chrome through `playwright-core` (no browser
download) with all external network blocked:

- every slide at every click state: no errors, nothing outside the canvas, frontmatter clicks equal animation steps,
  bundled font in use, 1920x1080 screenshots in `check-output/slides/`;
- every animation reached by keyboard (forward, back from the next slide, backward) matches a direct load;
- every plotted point equals its `research.json` value and its pixel position inverts to that value;
- presenter mode shows the notes and next preview; overview and fullscreen keys work;
- the demo button and the QR code decoded from the rendered slide point to the existing Space, which answers.

Set `CHROME=/path/to/chrome` if Chrome is not in `/Applications`. `check-output/` is not tracked in git.

## Layout

```text
presentation/
├── slides.md                 slides, frontmatter (clicks, badges) and speaker notes
├── layouts/stage.vue         the one layout: kicker, heading, evidence badge, footer, section progress
├── components/
│   ├── PatientComparison.vue      slide 1
│   ├── DosingTradeoff.vue         slide 2
│   ├── VirtualPatientSim.vue      slide 3
│   ├── ReinforcementLearningLoop.vue  slide 4
│   ├── BayesLex.vue               slide 5 (Bayesian inference, lexicographic priority, architecture)
│   ├── ResultsStory.vue           slide 6 (S22 trade-off, subgroup dot grids, S21 benchmark, next goal)
│   ├── DemoTransition.vue         slide 7
│   ├── shared/                    PatientFigure, IVBag, Arrow, Icons (one visual language for all slides)
│   └── backup/                    backup slides 8 to 12
├── composables/useSteps.ts   binds a GSAP timeline to Slidev's click counter (reversible, seekable)
├── data/                     research.json (generated) and index.ts (formatting helpers)
├── scripts/                  build-data, verify-data, make-qr, capture-demo, serve-dist, check-deck, shot
├── styles/                   global CSS and the bundled Atkinson Hyperlegible Next font (SIL OFL)
├── theme/tokens.ts           colours and marker shapes
├── utils/                    geometry and chart helpers
└── public/                   favicon, QR code, demo screenshot, font licence
```

## Animation design

`composables/useSteps.ts` builds one paused GSAP timeline per slide with a label per click (`s0`, `s1`, ...). One
click forward plays to the next label; one click back plays in reverse; any jump (reload, overview, presenter preview,
coming back from the next slide) seeks to the label without animating. All animated values are a function of the
timeline position, so every state is reproducible. Two rules keep it correct: use numeric timeline positions (never
concatenated label strings), and give `gsap.set` and the tween the same transform origin; groups that position a mark
are never transformed by GSAP (an inner group is animated instead).

## Fonts and licences

Atkinson Hyperlegible Next (Braille Institute) is bundled under the SIL Open Font License (`public/fonts/OFL.txt`).
No licence has been chosen for the presentation code: like the rest of the repository (see the root README), default
copyright applies until the authors choose one. npm dependencies keep their own licences.
