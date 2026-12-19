# Animation storyboard

The default interaction is click, Space, or Right Arrow for one stage; Left Arrow reverses one stage. Each slide owns a GSAP timeline per reveal fragment. Timelines reset when fragments are hidden or the slide is replayed. Interactive controls stop event bubbling so sliders and buttons do not advance the deck.

| Slide | Story beat and controlled animation |
|---:|---|
| 1 | Original university cover; hold as the opening frame, then advance. |
| 2 | Five agenda lines reveal in reading order. |
| 3 | Mina's winter, spring, summer, then present marker draw attention along the timeline. |
| 4 | Ranking score, score interpretation, and three candidate items reveal sequentially. |
| 5 | Interaction, social, and time evidence appear one at a time. |
| 6 | Social links and their shared-interest evidence reveal; threshold slider filters example ties. |
| 7 | Bipartite user/item graph appears; button adds an interaction edge with a short GSAP draw-in. |
| 8 | Message-passing equation appears; depth slider expands the active neighborhood in D3. |
| 9 | Recent, earlier, and older evidence bands enter in order. |
| 10 | Original-style section divider. |
| 11 | Research timeline milestones reveal left to right. |
| 12 | CLDS inputs, stage 1, transfer, stage 2, output, then objective reveal. |
| 13 | Social preference graph, propagation, and BPR pre-training build left to right. |
| 14 | Transfer, paired perturbed views, contrastive learning, and ranking objective reveal in order. |
| 15 | Two illustrative views and their connectors appear; perturbation slider moves the paired coordinates. |
| 16 | BPR equation, score-gap control, and loss interpretation reveal in order. |
| 17 | Research question appears before the three objectives. |
| 18 | Rating, user, and time facts reveal; static trust boundary follows. |
| 19 | Train, validation, and test blocks reveal; warm-start counts follow. |
| 20 | Original-style proposed-method section divider. |
| 21 | Time intervention points reveal by model layer with implementation/status labels. |
| 22 | KEAT node signal and edge-time signal separate before the transfer limitation. |
| 23 | Kernel equation, attention key/value equation, and τ control; chart recomputes Laplacian/RBF curves. |
| 24 | Static Ciao trust topology and timestamp limitation reveal before the proxy caveat. |
| 25 | MARS history, encoder, decay heads, and adaptive fusion build left to right. |
| 26 | Log compression then normalized weights reveal; slider updates illustrative multi-rate weights. |
| 27 | Fusion equation, context slider, and residual interpretation reveal; gates remain normalized. |
| 28 | Method/task/adaptation comparison rows reveal in order. |
| 29 | EAGLE recent neighbors, temporal PPR, then hybrid score are highlighted. |
| 30 | Verified implementation claims appear separately from absent validation claims. |
| 31 | Narrow implemented-code path builds first; proposed KEAT/MARS/loss extensions appear last. |
| 32 | Chronological training, validation selection, frozen test, and repeated-seed protocol reveal stepwise. |
| 33 | Ranked toy list is present; K slider recomputes precision, recall, and NDCG. |
| 34 | Actual single-run precision, recall, and NDCG charts draw on entry; accessible table retains exact values. |
| 35 | Ablation ladder reveals one intervention at a time. |
| 36 | Four evidence limitations reveal before the interpretation boundary. |
| 37 | Evaluation section divider. |
| 38 | Research gates reveal from baseline to optional complex extensions. |
| 39 | Current contributions appear one at a time. |
| 40 | References section divider. |
| 41 | Six core citations reveal in order. |
| 42 | Related social recommendation and dataset citations reveal in order. |
| 43 | Original university closing slide; leave on questions and discussion. |

## Motion rules

- Corporate/premium motion: 420 ms eased entrance, 14 px maximum travel, no decorative loops.
- Graph and chart animations are interaction-led and expose the underlying data change.
- Reduced-motion preference reduces reveal duration to near zero; no information depends on motion.
- The footer page counter updates only on slide changes, never on fragment changes.
