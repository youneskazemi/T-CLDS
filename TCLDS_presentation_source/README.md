# T-CLDS presentation source

This folder contains the editable presentation source and all local runtime dependencies. The delivered `F:/Thesis/TCLDS_Premium.html` is generated as a single offline file from these sources.

## Build

From `F:/Thesis`:

```powershell
node .\TCLDS_presentation_source\build.js
```

The builder inlines the locally vendored libraries, fonts, and original template art into `TCLDS_Premium.html`; it also generates `speaker-notes.md` from the slide notes in `index.html`. No CDN or network request is used by the finished deck.

## Edit

- `index.html` — slide order, content, diagrams, and speaker notes.
- `styles.css` — presentation canvas and original-template styling.
- `app.js` — Reveal.js navigation, GSAP fragment timelines, D3 interactions, KaTeX, and Chart.js.
- `vendor/` — exact local runtime distributions.
- `assets/template/` — media extracted from `TCLDS.pptx` and rendered reference slides.

Edit these source files, then run the build command to refresh the standalone HTML.

## Defense controls

- Click the slide canvas, Space, or Right Arrow: next animation step.
- Left Arrow: previous step.
- Page Down / Page Up: move between slides.
- Home / End: first / last slide.
- F: fullscreen.
- N: toggle the current speaker notes.
- O: slide overview; select a slide for direct navigation.
- R: replay the current slide from its first animation step.
- The footer counter shows current slide / total slides and changes only on slide navigation.

Form controls stop click/keyboard navigation while they are focused or used. `Escape` follows browser/Reveal behavior for leaving fullscreen or overview.

## Sources and evidence

See `source-mapping.md`, `speaker-notes.md`, `animation-storyboard.md`, `asset-manifest.md`, `dependency-licenses.md`, and `quality-assurance.md`. The deck corrects unverified temporal implementation claims in older notes: only an optional single-decay interaction path is present in the checked-in code, and the measured result is from the unweighted CLDS chronological baseline.
