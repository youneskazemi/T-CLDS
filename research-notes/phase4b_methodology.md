# Phase 4B — MARS + KEAT-inspired temporal interaction graph

**Status:** methodology proposal only; no implementation, training or test evaluation
**Date:** 2026-12-19

## Scope and evidence boundary

This design adapts ideas from the local MARS and KEAT papers to the fixed sparse CLDS interaction graph. It is not a reproduction of either paper: MARS is a sequential post-encoder recency aggregator, while KEAT modulates temporal edge features inside attention/message passing. CLDS has no sequence encoder or learned attention layer; it has a fixed bipartite interaction operator and a fixed social operator. The proposed contribution is a sparse, multi-rate, kernelized interaction adjacency compatible with both existing CLDS stages.

The source-compatible CLDS mode and the Phase 4A aligned-label implementation remain preserved. From Phase 4B onward, CLDS-E (aligned contrastive supervision) is the primary matched baseline; CLDS-Legacy is retained as a secondary source-compatible reference. The label correction is an independent implementation factor, not a temporal contribution. See `research-notes/clds_contrastive_label_correction.md`. Test evaluation remains disabled during candidate runs.

## Paper-grounded ideas

### MARS: directly adopted ideas

MARS identifies time-aware aggregation as separable from the sequence backbone and uses a mixture of K exponential recency rates, user-conditioned rate modulation, a context-adaptive fusion gate and a residual connection. Its equations 1–5 (MARS, pp. 3–5) log-compress elapsed times, define per-head exponential weights, aggregate K recency summaries, and add the aggregate to the last encoder state. MARS motivates mixtures because a finite mixture of exponentials approximates monotone decay kernels (Proposition 1, p. 4), and regularizes head diversity with a Jensen–Shannon term (p. 5).

### MARS: not directly transplantable

CLDS does not have ordered hidden states, a last-position state, a Transformer/Mamba encoder, a learned user context vector, or MARS's gate. Therefore this design does not insert a MARS module after an encoder, does not use a sequence-length backbone selector, and does not introduce MARS's JS or gate losses in the first experiment.

### KEAT: directly adopted ideas

KEAT identifies semantic attention blurring when node and edge temporal dynamics differ and modulates **edge features only** with a continuous temporal kernel. Its methodology (KEAT, pp. 3–5) defines elapsed time Δt, applies a kernel ψ(Δt) to edge features, and uses the modulated edge term in attention/message passing while leaving node features unchanged. It presents Laplacian, RBF and learned-MLP kernels; the Laplacian and RBF are lightweight, differentiable and monotone, while MLP is more expressive and more variable. KEAT emphasizes that kernel choice should match the temporal pattern (pp. 6–7).

### KEAT: not directly transplantable

CLDS has no Transformer softmax attention and no raw edge feature vector beyond interaction support and timestamp. The adaptation therefore applies ψ to scalar interaction weights before sparse graph normalization, not to a concatenated attention key/value vector. This preserves sparse matrix multiplication and avoids adding an attention mechanism.

## Proposed formulation

For every training event e=(u,i,t), define age in days. The default Phase 4B reference is global training cutoff:

\[
a_e=(T_{train}-t_e)/86400.
\]

A user-relative diagnostic may replace it with:

\[
a_e^{(u)}=(T_u-t_e)/86400,
\]

where T_u is that user's latest training timestamp. This is not the default because it removes absolute inactivity information and can assign weight one to an old event for a dormant user.

### Kernel family

Use positive, monotone, bounded kernels:

\[
\psi_k(a)=\exp(-\lambda_k a)=2^{-a/h_k},\qquad \lambda_k=\ln(2)/h_k.
\]

For a KEAT-inspired alternative, use a normalized RBF around zero:

\[
\psi^{RBF}_k(a)=\exp[-(a/\sigma_k)^2/2].
\]

The first experiment should use exponentials, because they are the direct MARS multi-rate kernel and preserve the existing half-life interpretation. RBF and learned MLP kernels should remain later ablations; an unconstrained MLP could become non-monotone and is not scientifically minimal.

### Multi-scale aggregation

MARS's paper formulation first log-compresses elapsed time, \(\tilde a=\log(1+a/\tau_0)\), with \(\tau_0\) fixed to one hour, then uses head-specific rates and temperatures followed by per-head softmax normalization over valid sequence positions (MARS, Eq. 1–3, pp. 3–4). CLDS does not have a sequence-position softmax or a per-user hidden state at graph construction time. The minimal CLDS adaptation therefore uses the equivalent monotone exponential family directly in day units, without claiming to reproduce MARS's log-compression or user-conditioned modulation.

Let K=3 and h=(365,730,1460) days. Define the raw event weight:

\[
w_e^{multi}=\sum_{k=1}^{K}\pi_k\psi_k(a_e),
\qquad \pi_k\ge 0,\quad \sum_k\pi_k=1.
\]

The minimal controlled version fixes π=(1/3,1/3,1/3), rather than learning mixture weights or adding a new loss. This isolates whether multiple temporal rates help. A later user-conditioned extension could set:

\[
\pi_u=softmax(g(h_u^{prior})),
\]

but this is outside the first experiment because it introduces trainable feedback into a graph that is currently precomputed.

For a residual structural-preservation variant, define:

\[
w_e^{res}=(1-\alpha)+\alpha w_e^{multi},\quad \alpha\in[0,1].
\]

Use α=.5 only in a later ablation. α=0 is the original graph; α=1 is full multi-scale weighting. This is a proposed CLDS adaptation, not a formula adopted from either paper.

### Optional KEAT kernel modulation

KEAT applies the kernel to edge-time features in both attention scores and messages while leaving node features unchanged (KEAT, Eqs. 4–5, pp. 3–4). CLDS has no attention score, so the faithful sparse adaptation is limited to edge-value modulation before P_w/Q_w; it must not be described as implementing KEAT attention.

A kernelized edge weight can combine recency with a bounded structural edge value s_e:

\[
\tilde w_e = w_e^{res}\,s_e.
\]

The first CLDS experiment has s_e=1 for every training event. This is deliberate: there is no validated edge semantic feature in the current data, and multiplying by rating/helpfulness would change the question and the original support semantics.

## Sparse graph construction and normalization

Let R_w be the coalesced user-item CSR matrix with value \(w_e\) at (u,i), summing repeated events. Keep the binary `UserItemNet` separate for positive sampling, training-positive masking and social similarity. Form:

\[
A_w=\begin{bmatrix}0&R_w\\R_w^T&0\end{bmatrix}.
\]

Compute weighted degrees:

\[
d=A_w\mathbf1,\qquad q=A_w d.
\]

Retain CLDS's source-compatible asymmetric factors:

\[
D_1=diag(d^{-1/2}),\qquad D_2=diag(q^{-1/2}),
\]

with zero inverse factors for zero degree. The first-order operator is:

\[
P_w=D_1A_wD_1.
\]

The second-order operator remains factored and is never materialized:

\[
Q_w x=D_1[A_w(A_w(D_2x))].
\]

This is the existing CLDS convention, not a new symmetric correction. The factored form costs sparse matrix-vector products and preserves memory feasibility.

### Why residual preservation is useful

Under uniform A→cA, P is invariant but Q scales by √c under the asymmetric source-compatible normalization. This was observed in Phase 4A-D and can attenuate deep interaction propagation. A residual floor prevents old edges from becoming arbitrarily small before normalization, but it does not guarantee a linear change in normalized coefficients. Therefore graph statistics must be reported for every candidate: weight quantiles, ESS, user/item weighted degrees, zero D2 factors, P/Q row norms and embedding norms.

## Integration into CLDS stages

### Stage one

Use P_w for layer zero and Q_w for later interaction layers exactly as current CLDS does. SocialGraph1 remains built from binary `UserItemNet` and static trust. The stage-one forward remains:

\[
H^{(0)}=[E_u;E_i],\quad
H^{(l+1)}_{int}=P_wH^{(l)}\ (l=0),\quad
H^{(l+1)}_{int}=Q_wH^{(l)}\ (l>0).
\]

The existing social propagation, nonlinear transformations and fusion remain unchanged.

### Stage two

Use the same P_w/Q_w interaction operators. SocialGraph2, shuffled user views, BPR, attribute loss and aligned contrastive labels remain unchanged. No temporal weight is used for negative sampling and no future timestamps enter the graph. This tests temporal interaction propagation without confounding the social objective.

## Complexity and implementation feasibility

Let E be the number of coalesced directed nonzero entries in A_w and d=64. Building weights is O(number of training events), CSR coalescing is O(E) after coordinate sorting, and storing the graph is O(E). A first-order propagation costs O(E d); a factored second-order propagation costs two sparse products, O(2Ed), without O(|V|²) storage. For K fixed kernels, naïvely storing K graphs costs O(KEd); the minimal design computes the mixture before CSR construction and stores one graph, retaining O(Ed) propagation cost. This is preferable for the current 83,352-item graph.

The first design does not learn π, does not add MARS gates, does not add KEAT attention projections and does not modify social graphs. It is therefore compatible with the current cache and GPU memory strategy after cache fingerprints include kernel family, horizons, mixture coefficients, reference and residual α.

## Minimal controlled experiment

Do not implement or train until this design is approved. When approved, use the aligned contrastive foundation and validation-only evaluation:

1. **Control:** aligned labels, no temporal weighting.
2. **Full single-scale:** aligned labels, 365-day exponential, already observed Phase 4A-E.
3. **Multi-scale:** aligned labels, fixed equal mixture of 365/730/1460-day exponentials.
4. **Residual multi-scale:** aligned labels, α=.5, same mixture — only if the first three indicate attenuation is relevant.

Keep split, seed, dimension, layers, batch, optimizer, stage boundary, patience and test-disabled setting fixed. Start from scratch. Select only by validation NDCG@10. Log kernel weight distributions, ESS, weighted degrees, D1/D2 diagnostics, P/Q row norms, user/item embedding norms, BPR, aligned contrastive and total losses, validation curves and runtime. Do not test-score candidates.

The primary endpoint for the first comparison is:

\[
NDCG_{multi}-NDCG_{control},
\]

with the single-scale 365-day result as a secondary reference. A positive result is only exploratory at one seed. If the multi-scale graph helps while residual does not, the result supports multi-rate structure rather than simple preservation. If residual helps but full decay does not, the result supports attenuation mitigation rather than temporal specificity. If both fail, do not add user-relative or learned kernels without revisiting the graph operator.

## Implementation status — 2026-12-19

The approved implementation adds two modes without changing model propagation or social graphs:

- `multi_scale`: equal mixture of 365/730/1460-day global training-cutoff exponentials.
- `multi_scale_residual`: the same mixture with `alpha=0.5` and a 0.5 raw-weight floor.

Both construct one coalesced sparse CSR graph before the existing source-compatible normalization. Cache identity includes mode, all half-lives and alpha. `UserItemNet` remains the unweighted support. New configurations are `fast_tclds_m.json` and `fast_tclds_mr.json`; both use aligned labels, fast settings and disabled test scoring. The notebook is configured for fresh Kaggle runs only. Release archive: `kaggle_upload_phase4b_20261219/tclds_phase4b_release1.zip` (27 entries, SHA-256 `51f415472646a6b6c4cf636562d04127b610d461b9b45d92513c712041df7dba`).

Read-only numerical checks passed: alpha=1 residual weights equal multi-scale weights; repeated identical half-lives equal the corresponding single-scale weights; alpha=.5 lies between the unweighted and multi-scale values; sparse weighted matrices are finite and explicit small-graph construction matches the intended event formula. Python compilation and notebook code-cell compilation passed. No full training or test evaluation has been run. A small CPU fixture subsequently verified alpha=0 CSR equality and finite losses/gradients for unweighted, alpha=0, M and MR in both CLDS stages. The existing 12-test suite passed in 8.279 seconds, including aligned-control and single-scale regression coverage. These fixture losses are not performance results.

## Explicit hypotheses and limitations

- **H1:** A fixed multi-rate mixture may preserve both recent and long-term signal better than a single half-life. Untested.
- **H2:** A residual floor may reduce asymmetric second-order attenuation. Mathematically motivated, untested for ranking.
- **H3:** User-relative decay may improve representation of inactive users but may erase meaningful absolute recency. Training-only distribution evidence supports the trade-off; ranking effect is untested.
- **H4:** Kernel modulation can be inserted without changing node features or architecture, as in KEAT, but CLDS's sparse graph is not an attention model. Compatibility is proposed, not paper-validated.

The papers' reported benchmark gains do not transfer to Ciao or CLDS. MARS's five-seed results and KEAT's temporal graph benchmark results are not evidence for this proposed method. Phase 4B remains a design proposal until controlled validation experiments are run.

## Paper references

- MARS: *MARS: Multi-rate Aggregation of Recency Signals for Sequential Recommendation across Sparse and Dense Regimes*, local `papers/MARS.pdf`, pp. 1–8, especially §§3.2–3.6 and equations 1–7.
- KEAT: *Kernelized Edge Attention: Addressing Semantic Attention Blurring in Temporal Graph Neural Networks*, local `papers/KEAT.pdf`, pp. 1–8, especially “Design Criteria for Temporal Kernels,” equations 1–5, Theorem 1, kernel ablation and limitations.
