# Runtime dependencies and licenses

The finished HTML embeds local distributions. No library is fetched from a CDN at presentation time. Vendored files are in `vendor/`; package versions are pinned in `package.json` and `package-lock.json`.

| Library | Version | Runtime use | License recorded by package |
|---|---:|---|---|
| Reveal.js | 6.0.2 | Slide navigation, fragments, overview | MIT; full text: `licenses/reveal.js-MIT.txt` |
| GSAP | 3.15.1 | Click-triggered reveal timelines and graph edge entrance | Standard “no charge” license; terms: https://gsap.com/standard-license/ |
| D3.js | 7.9.2 | Interactive graph diagrams and normalized teaching calculations | BSD-3-Clause; full text: `licenses/d3-BSD-3-Clause.txt` |
| KaTeX | 0.19.1 | Local mathematical equation rendering and fonts | MIT; full text: `licenses/katex-MIT.txt` |
| Chart.js | 4.6.3 | Interactive temporal-kernel, recency-weight, and measured-metric charts | MIT; full text: `licenses/chart.js-MIT.md` |

GSAP's published package metadata identifies its license as the Standard “no charge” license, rather than MIT. The package distribution does not include a separate license text file; the linked terms are provided for review. The presentation itself does not use a commercial-only GSAP plugin.

## Offline contents

- Scripts: `vendor/reveal.js`, `vendor/gsap.min.js`, `vendor/d3.min.js`, `vendor/katex.min.js`, and `vendor/chart.umd.min.js`.
- Styles: `vendor/reveal.css`, `vendor/katex.min.css`, and project `styles.css`.
- Math fonts: `vendor/fonts/`.
- Template visuals: extracted from the user-supplied `TCLDS.pptx` and rendered locally from that file.
