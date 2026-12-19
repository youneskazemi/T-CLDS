# Scientific source mapping

This deck separates published results, checked-in implementation, proposed adaptation, and illustrative demonstrations. Page references identify the supplied PDF pages; “printed page” is used where the paper's folio differs from the PDF index.

| Deck material | Primary source | Verified material used | Status in this thesis |
|---|---|---|---|
| Recommendation, ranking, graph motivation | Proposal, pp. 2–3; existing `TCLDS_v4.html` | Social recommendation, sparsity, preference drift, future top-K ranking | Research framing |
| CLDS architecture and two-stage learning | Ma et al. (2024), Fig. 1 p. 3; Eqs. 1–15, pp. 4–5; Algorithms 1–2, pp. 3, 5 | Social preference graph, user–item propagation, pre-training BPR, contrastive fine-tuning, final objective | Published baseline |
| BPR | Rendle et al. (2009), cited in proposal and CLDS bibliography | Pairwise positive-over-unobserved ranking objective | Established objective; toy demo is illustrative |
| KEAT mechanism | Waghmare et al., supplied PDF pp. 3–4, Eqs. 1–5, Figs. 1–2 | Separate node and edge-time signals; continuous kernel on the edge contribution before attention | Source method; transfer to CLDS is proposed and unimplemented |
| MARS mechanism | Yu & Zhou, printed pp. 2–6, Eqs. 1–7, Fig. 1; Algorithm A1 p. 12 | Log time compression, user-conditioned decay heads, normalized summaries, adaptive fusion, residual | Source method for sequential recommendation; transfer to CLDS is proposed and unimplemented |
| EAGLE | Li et al. (2025), supplied PDF pp. 4–6, Eqs. 6–11, Fig. 3, Algorithm 1 | Recent-neighbor, temporal PPR, hybrid score | Source method for temporal link prediction; no recommender adaptation implemented |
| Ciao timestamps and trust edges | `research-notes/phase2_ciao_data.md`; `research-notes/PROGRESS.md` §§ Phase 2, Phase 2B | 284,086 raw ratings; Unix-second timestamps; selected trust snapshot has no timestamp; daily time ordering | Verified input properties |
| 85/5/10 chronological split | `research-notes/phase3_baseline.md`, §§ Chronological protocol and Paper versus source; `ciao_temporal_85_5_10/validation_report.json` | 241,513 / 14,160 / 28,413 raw events; 4,714 validation and 4,205 test warm-start events; tied timestamps grouped; train-only mappings | Prepared evaluation protocol, not a model result |
| Implemented interaction decay | `T-CLDS/dataloader.py:39,123,129,264,288`; `T-CLDS/train.py:35,93,123` | Optional single exponential interaction decay path | Code exists; no trained decay result found in inspected artifacts |
| Current model result | `research-notes/PROGRESS.md:144–150`; user-provided Kaggle `results.zip` inspected 2026-12-18 | One unweighted chronological CLDS run, seed 2020, selected epoch 2,130, 409 users; exact P/R/NDCG@10/20 in deck | Preliminary baseline only; no uncertainty estimate or temporal comparison |
| Interactive teaching examples | Deck HTML/JavaScript | Social graph, user–item graph, message passing, contrastive coordinates, BPR, kernels, recency heads, fusion, ranking metrics | Illustrative values; never presented as experiment results |

## Important interpretation boundaries

- The proposal's temporal BPR, temporal contrastive loss, time-varying social similarity, and combined objective are proposals, not components of published CLDS.
- The current `T-CLDS` code offers an optional **single** exponential interaction-decay mode. The inspected configs for the measured run use the unweighted baseline. No trained temporal run, multi-rate MARS module, KEAT integration, or temporal loss result was found.
- The selected Ciao social trust input has no edge timestamp. Any proxy for social-edge age would need a separate definition and leakage analysis.
- KEAT addresses temporal graph prediction/classification; MARS addresses sequential item recommendation; EAGLE addresses temporal link prediction. Their equations are represented as source-method explanations, while each CLDS adaptation is clearly labeled proposed.
- The single-run test metrics are descriptive for that run and population. No claim of superiority, statistical significance, cold-start quality, or temporal-model effectiveness follows from them.

## Citations

1. Ma, G.-P., Yang, X.-H., Long, H., Zhou, Y., & Xu, X.-L. (2024). Robust social recommendation based on contrastive learning and dual-stage graph neural network. *Neurocomputing*, 584, 127597. https://doi.org/10.1016/j.neucom.2024.127597.
2. Waghmare, G., Gujulla Leel, S. R., Tumbde, N., G., S. B., Gupta, S., & Bedathur, S. (2026). Kernelized Edge Attention: Addressing Semantic Attention Blurring in Temporal Graph Neural Networks. arXiv:2602.00596v1. The supplied PDF does not identify a proceedings volume, pages, DOI, or explicit venue.
3. Yu, Z., & Zhou, S. (2026). MARS: Multi-rate Aggregation of Recency Signals for Sequential Recommendation across Sparse and Dense Regimes. arXiv:2606.03718v2. The supplied PDF does not state a journal or conference venue.
4. Li, H., Xu, Y., Li, Y., Liu, H., Li, D., Zhang, C. J., Chen, L., & Li, Q. (2025). When Speed meets Accuracy: an Efficient and Effective Graph Model for Temporal Link Prediction. *Proceedings of the VLDB Endowment*, 18(10), 3396–3405. https://doi.org/10.14778/3748191.3748203.
5. Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. *Proceedings of UAI*, 452–461.
6. He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). LightGCN: Simplifying and powering graph convolution network for recommendation. *Proceedings of SIGIR*, 639–648.
