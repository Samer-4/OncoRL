# OncoRL showcase presentation

An animated research presentation for **OncoRL: Can reinforcement learning personalize chemotherapy dosing?**
(Samer Ahmed and Akashdeep Madhusudhan; faculty advisor Prof. Yifan Hu; Khoury College of Computer Sciences,
Northeastern University). It follows the team's spoken script slide by slide and leads into the live demo. Core talk:
11 slides, about 6 to 6½ minutes as scripted (see [`PRESENTER_GUIDE.md`](PRESENTER_GUIDE.md) for a five-minute cut),
plus 7 backup slides for technical questions.

The first version (seven slides) is preserved at the local tag `presentation-v1` (commit `b395e2f`).

Research simulation only. Synthetic patients; not for treatment decisions.

## Run it

```bash
cd presentation
npm install
npm run dev          # opens http://localhost:3031 (another Slidev deck may already use Slidev's default 3030)
```

The deck needs no internet. The only external links are the live demo button and QR code on slide 11.

## Presenting

| action | how |
|---|---|
| next / previous animation step | Right / Left arrow, Space, or click (every reveal is a click; nothing advances by itself) |
| next / previous slide, skipping steps | Down / Up arrow |
| fullscreen | `f` |
| presenter view (notes, timer, next-slide preview) | `/#/presenter/1`, or the presenter icon in the bottom-left toolbar |
| overview of all slides | `o`, then click a slide or press Escape |
| jump to a slide | `g`, type the number, Enter (or open `/#/10?clicks=3`) |

Run presenter view in one window on your laptop and the deck in another window on the projector: they stay in sync.
Going backward replays each step in reverse; jumping or reloading lands directly on the exact state.

Speaker notes (with `[click]` cues and timings) are in `slides.md` and in [`PRESENTER_GUIDE.md`](PRESENTER_GUIDE.md).
The demo walkthrough for after slide 11 is [`DEMO_GUIDE.md`](DEMO_GUIDE.md).

## Production build

```bash
npm run build        # static site in dist/ (hash routing, all fonts and images bundled)
npm run serve        # serves dist/ at http://127.0.0.1:4173 (no other dependency)
```

`dist/` works from any static file server. It is not tracked in git.

## Slides

| # | slide | clicks | evidence |
|---|---|---|---|
| 1 | OncoRL: Can reinforcement learning personalize chemotherapy dosing? | 1 | title |
| 2 | One cancer. One drug. | 2 | concept illustration |
| 3 | How is a chemotherapy dose decided? | 3 | concept illustration |
| 4 | Too much or too little? | 3 | concept illustration |
| 5 | How do we simulate a human response? | 3 | illustration + the published model equations |
| 6 | From one patient to many | 3 | illustration + actual training and test counts |
| 7 | Observe. Decide. Learn. | 3 | concept illustration |
| 8 | What makes our agent different? | 3 | concept illustration (Bayesian inference, lexicographic priority, the name) |
| 9 | Learning to adapt treatment | 3 | actual cached course of demo patient P02 (Bayesian LexTD3, optimized rule) |
| 10 | Less toxicity. Better understanding of the trade-off. | 6 | actual S22 and S21 results |
| 11 | Toward more personalized chemotherapy | 1 | live-demo screenshot, link and QR |
| 12 to 18 | Backup: architecture, simulator, full results, subgroups, limitations, P02 belief detail, equations | 0 | actual documentation and results |

Every slide carries a badge that says whether it shows a concept illustration or actual research data.

## Where the numbers come from

No component hard-codes a research number. They all read `data/research.json`, which
`scripts/build-data.mjs` (`npm run data`) generates from the frozen research outputs, recording the SHA-256 of every
source:

- S22 (final study, test cohort 12, medium noise): `results/studies/bayes_lex/report/{arms,subgroups,contrasts,frontier_points,prediction_error}_test_medium.csv` and `training_summary.csv`;
- S21 (literature benchmark, cohort 11): `results/studies/external_benchmark/report/arms_heldout*_medium.csv`, `contrasts_ext_heldout*_medium.csv`;
- the live demo's data: `showcase/data/{manifest,patients,population}.json` and one cached episode shard
  per strategy (`showcase/data/episodes/{blx,lxn,rule_opt}/hansson_2010__medium.json.gz`, checked against the
  manifest's SHA-256) for P02's real treatment course (slide 9) and belief values (backup 6);
- the patient counts: the cohort ledger (`src/oncorl/v2rl/cohorts.py`, 1,000 unique training patients) and the
  architecture document (`docs/research/bayes_lex_architecture.md`, the prior of 250 training patients × 4 models).

The build fails if any value disagrees with `showcase/data/population.json`, so the deck, the poster and the live demo
cannot drift apart. Nothing was retrained and no experiment was re-run.

Other generated assets:

- `public/qr-demo.svg`: `npm run qr` generates it for the existing Space URL and decodes it to confirm;
- `public/demo-screenshot.jpg`: `npm run capture-demo` takes a real screenshot of the deployed app (default patient,
  day 189), after checking that the live defaults match the manifest. Needs internet.

## Verification

```bash
npm run verify:data  # source hashes; values re-derived from raw CSVs; final audit of every shown value against the
                     # frozen reports, code and showcase files; spoken numbers match; no em dashes
npm run build && npm run check
```

`npm run check` (`scripts/check-deck.mjs`) drives the installed Google Chrome through `playwright-core` (no browser
download) with all external network blocked:

- every slide at every click state (the active page, never a hidden neighbour): no errors, nothing outside the canvas, frontmatter clicks equal animation steps,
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
│   ├── TitleSlide.vue             slide 1
│   ├── ClinicalFocus.vue          slide 2
│   ├── ClinicalDecision.vue       slide 3
│   ├── DosingDilemma.vue          slide 4
│   ├── VirtualPatientPKPD.vue     slide 5 (KaTeX equations)
│   ├── PatientPopulation.vue      slide 6
│   ├── AgentLoop.vue              slide 7
│   ├── AgentIdeas.vue             slide 8
│   ├── TreatmentTimeline.vue      slide 9 (cached P02 course)
│   ├── ResultsStory.vue           slide 10 (S22 trade-off, S21 benchmark, next goal)
│   ├── DemoTransition.vue         slide 11
│   ├── shared/                    PatientFigure, MiniPatient, AgentFigure, ClinicianFigure, IVBag, Arrow, Icons
│   └── backup/                    backup slides 12 to 18
├── composables/             useSteps.ts binds a GSAP timeline to Slidev's click counter (reversible, seekable);
│                             motion.ts moves markers along paths from the tween's progress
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
concatenated label strings), and give `gsap.set` and the tween the same transform origin; groups that position an
element with a `transform` attribute are never animated by GSAP (an inner group is animated instead), because a GSAP
`x`, `y` or scale tween replaces that attribute.

## Fonts and licences

Atkinson Hyperlegible Next (Braille Institute) is bundled under the SIL Open Font License (`public/fonts/OFL.txt`).
No licence has been chosen for the presentation code: like the rest of the repository (see the root README), default
copyright applies until the authors choose one. npm dependencies keep their own licences.
