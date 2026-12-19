# Asset manifest

No image-generation service was available in this workspace. The deck therefore uses assets extracted directly from the supplied PowerPoint plus hand-authored SVG/D3/Chart.js visuals. The prompts below are a future-generation manifest, not a claim that generated files exist. All current technical diagrams are editable vector/code drawings rather than generative substitutes.

## Assets used now

| File / source | Dimensions / role | Placement | Motion |
|---|---|---|---|
| `assets/template/reference-slides/slide-01.png` | 1600×900 original rendered title slide | Opening cover | Static exact template cover |
| `assets/template/reference-slides/slide-02.png` | 1600×900 original TOC reference | Visual reference for original agenda treatment | Agenda lines are recreated as click fragments |
| `assets/template/reference-slides/slide-33.png` | 1600×900 original rendered closing slide | Questions slide | Static exact template closing |
| `assets/template/image1.png`–`image20.png` | Original embedded PowerPoint PNG media, dimensions retained | Source archive; selected native media reused | No generated media |
| Inline SVG: Mina timeline | 1100×390 viewBox | Preference drift story | Click-step reveals; timeline conveys order |
| Inline SVG: CLDS stage 1 | 650×410 viewBox | Original architecture explanation | Graph → propagation → BPR reveal |
| D3 social graph | 660×420 viewBox | Social relationship demonstration | Threshold slider changes active ties |
| D3 user–item graph | 660×430 viewBox | Bipartite graph construction | Button adds an illustrative edge |
| D3 message graph | 660×430 viewBox | GNN neighborhood aggregation | Depth slider activates successive hops |
| D3 contrastive space | 660×430 viewBox | Two-view self-contrast illustration | Perturbation slider moves paired points |
| Chart.js kernel plot | 31 elapsed-day points | KEAT equation slide | τ slider recomputes Laplacian/RBF curves |
| Chart.js MARS weights | 5 history-age bins | MARS equation slide | Long-rate slider recomputes normalized weights |
| Chart.js measured metrics | 2 K values × 3 metric charts | Existing baseline results | Draw-on-entry; exact values also in table |

## Future original editorial illustrations (prompts only)

All prompts: 16:9 or square vector editorial illustration, clean white background, restrained Shiraz blue and university red with small green/orange accents, no text or labels inside artwork, consistent fictional music listener “Mina,” no logos, no watermark. Technical architectures remain hand-drawn from papers.

| Suggested filename | Dimensions | Placement | Prompt | Intended behavior |
|---|---:|---|---|---|
| `mina-listening-scenes.svg` | 1200×560 | Intro story | “A fictional young adult listening to a folk playlist in winter, calm editorial vector, headphones and small music player, pale blue accents.” | Layer reveal shifts from winter to spring scene. |
| `mina-friends.svg` | 1000×700 | Social recommendation | “Mina discovering a new electronic artist through two friends, simple people-and-record icons, readable silhouette, white background.” | Animate one path from friend to artist. |
| `user-item-objects.svg` | 1000×600 | User/item setup | “A set of distinct listener circles and album-square objects, plain academic vector, no embedded labels.” | SVG nodes connect by observed events. |
| `graph-neighborhood.svg` | 1000×650 | Message passing | “One highlighted listener with first and second-hop neighbors, sparse edge diagram, blue nodes and neutral edges.” | Reveal one hop at a time. |
| `preference-drift.svg` | 1200×500 | Time motivation | “A continuous seasonal timeline of music tastes changing from folk to electronic while older interests remain visible.” | Timeline marker follows event order. |
| `contrastive-views.svg` | 1000×700 | Contrastive learning | “Two nearby point clouds representing augmented views, matched users connected by thin lines, minimal 2D embedding illustration.” | Pull matched points together under a parameter control. |
| `bpr-ranking.svg` | 1000×500 | Pairwise ranking | “Two music items on a vertical score rail, positive above unobserved, no numbers or text in image.” | Score bars change from the margin control. |
| `short-long-memory.svg` | 1200×650 | MARS | “A recent listening event with a short fading trace and older durable events with a long faint trace, layered time bands.” | Fast and slow traces reveal at separate clicks. |
| `social-edge-age.svg` | 1000×650 | KEAT caveat | “Static social trust links separated from dated user-item interaction events, two panels, clear academic vector.” | Only event-side edge attributes animate. |
| `temporal-kernels.svg` | 1000×600 | KEAT kernel | “Abstract exponential and Gaussian decay curves on a clean grid, no labels, blue and orange lines.” | Parameter slider redraws curves. |
| `multi-rate-heads.svg` | 1200×650 | MARS heads | “One history branching into several memory rates then recombining through a context gate, diagram-like editorial vector.” | Each head highlights sequentially before fusion. |
| `cold-start.svg` | 1000×650 | Evaluation limitation | “A new listener with almost no history connected to a broad catalog, alongside a mature user with many events.” | Reveal coverage boundary, no performance claim. |
| `chronological-split.svg` | 1200×500 | Data protocol | “A clean time axis divided into train, validation, and test with a cutoff line; no chart values.” | The cutoff advances left-to-right. |
| `research-roadmap.svg` | 1200×500 | Conclusion | “Five restrained research gates, from static baseline to repeated temporal experiments, university-blue palette.” | Gates illuminate one-by-one. |

The manifest is intentionally not an instruction to replace exact scientific SVG/D3/Chart.js diagrams with generated art.
