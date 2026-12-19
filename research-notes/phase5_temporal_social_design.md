# Phase 5 — Temporal Social Similarity Design

## Status and scope

This document revises the Phase 5 mathematical design before implementation. It does not modify model code, launch training, perform additional hyperparameter searches or evaluate the test set. T-CLDS-MR remains the matched temporal-interaction control with validation NDCG@10 = `0.0115913` from the Phase 4B fast-profile run. CLDS-E remains the primary aligned baseline.

The Phase 5 objective is to modulate the existing trust-edge values using temporally weighted user preference similarity while preserving the original social normalization order. The design also retains an optional social-time factor for future datasets with suitable timestamps. Ciao uses static two-column trust data, so its social-time factor is fixed to one for the planned initial experiments.

## Data scenarios and limits

The design supports two scenarios.

1. User-item interactions have timestamps and social connections are static.
2. User-item interactions and social relationships or social events have timestamps.

Ciao currently belongs to the first scenario. Training interaction timestamps can define temporal preference vectors. The selected Ciao trust file has no friendship-creation timestamp or repeated social-event timestamp. The static trust network therefore cannot be verified as historically available at the training cutoff. It is retained as the compatible static topology, with this limitation stated explicitly.

## Notation

Let users be indexed by `u,v ∈ U` and items by `i ∈ I`.

- `C_uv ∈ {0,1}` is the observed directed trust indicator.
- `R_ui ∈ {0,1}` is binary training interaction support.
- `τ_ui` is a training interaction timestamp.
- `T_train = max{τ_ui}` over training interactions.
- `age_ui = (T_train − τ_ui) / 86400` in days.
- `b_k ∈ {365,730,1460}` are frozen half-lives.
- `α = 0.5` is the frozen T-CLDS-MR residual coefficient.
- `m_uv` is the existing Stage 1 common-item count.

Use training events and cutoff-eligible metadata for graph values, normalization and cache keys, subject to the static Ciao limitation above. Use validation NDCG@10 for checkpoint selection only. Keep test evaluation deferred.

## 1. Temporal preference vectors

Use the same MR kernel in both proposed social candidates.

```text
g_MR(age) = (1 − α) + α/3 *
            [2^(−age/365) + 2^(−age/730) + 2^(−age/1460)],
α = 0.5.
```

For the social preference calculation, define one coordinate per user-item pair as

```text
p_ui = R_ui * g_MR(age_ui).
```

Repeated user-item events use the maximum temporal event weight for that coordinate,

```text
p_ui = max_{e: (u,i,e)} g_MR(age_uie),
```

while the existing interaction-propagation aggregation remains unchanged and continues to sum repeated event contributions in its weighted interaction matrix. This separation prevents the social preference vector from being dominated by repeated records while preserving the established interaction path.

The original binary support is retained independently. It is used for `|I_u|`, positive-item masking and any existing training logic.

## 2. Temporal similarity alternatives

### 2.1 Proposed count-normalized temporal similarity

The primary Phase 5 social similarity candidate is

```text
s_temporal(u,v) =
    sum_i p_ui p_vi / sqrt(|I_u| |I_v|),
```

where `|I_u| = sum_i R_ui` is the original binary training-support count. The sum can be computed only over the sparse intersection of the two supports. If either support count is zero, define `s_temporal(u,v) = 0`.

Because `0 ≤ p_ui ≤ 1` and `p_ui = 0` outside the binary support,

```text
sum_i p_ui p_vi ≤ sqrt((sum_i R_ui)(sum_i R_vi))
                    = sqrt(|I_u| |I_v|),
```

by Cauchy–Schwarz and `p_ui² ≤ R_ui`. Therefore `s_temporal ∈ [0,1]`. Zero-history users are safe because the zero denominator case is handled before division.

When every temporal event weight equals one, `p_ui = R_ui`, so the formula becomes binary cosine similarity,

```text
|I_u ∩ I_v| / sqrt(|I_u| |I_v|).
```

This formulation is intentionally different from weighted cosine,

```text
s_weighted(u,v) = (p_u · p_v) / (||p_u||_2 ||p_v||_2).
```

Weighted cosine is invariant to uniform positive scaling of a whole preference vector. If `p_u` and `p_v` are identical historical vectors, multiplying both by a common positive factor leaves the cosine unchanged. The count-normalized alternative keeps the binary support counts in the denominator, so recency changes the numerator while the denominator remains tied to the original interaction support. It can therefore distinguish identical shared preferences observed recently from identical shared preferences observed historically.

Its limitation is that it is not a normalized cosine of the weighted vectors. A user with many old interactions can receive a lower score than a user with fewer recent interactions, and the score is sensitive to absolute coordinate weights. That sensitivity is intentional for the temporal-similarity hypothesis. The bound above applies because the denominator uses binary support counts and all weights lie in `[0,1]`.

### 2.2 Small numerical example

Suppose users `u` and `v` each have two binary training items, so `|I_u|=|I_v|=2`, and both share both items.

- At the cutoff both vectors equal `(1,1)`. Both scores equal one.
- At age 1460 days each coordinate equals `w = 1/2 + (1/16 + 1/4 + 1/2)/6 = 61/96`. Weighted cosine remains one. The proposed score falls to `w² = 3721/9216 ≈ 0.403754`.

For nonempty histories the proposed score equals weighted cosine times each user's root mean square weight over their support. Each MR weight lies in `[0.5,1]`, so the score lies between one quarter of binary cosine and binary cosine. With fixed supports, making all shared events strictly more recent increases every shared product for nonempty overlap. Ages of unshared items have no direct effect. Even self-similarity can fall below one. Stage 1 counts overlap twice through `m_uv` and the numerator, so comparisons against MR combine overlap and recency effects. Only the SP versus SR contrast isolates β.

For items `(a,b,c,d)` use `p_u=(1,1,w,0)` and `p_v=(0,w,w,1)`. A repeat on `(u,b)` at ages 1460 and 0 gives social weight `max(w,1)=1` and interaction sum `1+w`. Only b and c contribute products, but both counts are three. The hand reference is `(w+w²)/3 = 9577/27648 ≈ 0.346390`. With unit weights it becomes `2/3`.

An isolated SciPy CSR check using rowwise elementwise products and distinct nonzero counts matched these references within `1e−14` in float64. Empty and disjoint rows gave zero. This checks the arithmetic only.

## 3. Residual social multiplier

Map similarity to a bounded edge multiplier with

```text
q_uv = (1 − β) + β * s_temporal(u,v),    β ∈ [0,1].
```

The two proposed candidates use the same MR preference-vector kernel and differ only in `β`.

- **T-CLDS-MR-SP** uses `β=1`, so `q_uv=s_temporal(u,v)`.
- **T-CLDS-MR-SR** uses `β=0.5`, so `q_uv=0.5+0.5*s_temporal(u,v)`.

Thus `q_uv ∈ [0,1]`. At zero similarity, the residual multiplier is `1−β`, not one. For `β=0.5`, it equals `0.5`. This is the mechanism that prevents a sparse history from fully deleting an observed trust edge.

## 4. Optional social-time factor

When social timestamps are unavailable, define

```text
h_uv = 1.
```

This is the default and preserves the static social data exactly with respect to time. No timestamp is fabricated.

If a friendship creation timestamp `τ^create_uv` is available, use

```text
age^social_uv = (T_train − τ^create_uv) / 86400
```

and an explicitly optional kernel such as

```text
h_uv = (1 − γ) + γ/3 *
       [2^(−age^social_uv/365) + 2^(−age^social_uv/730)
        + 2^(−age^social_uv/1460)].
```

Friendship creation measures when the relationship began. It does not measure repeated activity after creation.

If repeated social interaction events are available, keep them separate from creation records and aggregate their event weights according to a declared dataset policy. A possible future condition is the normalized mean of `g_MR(age^social_uve)` over events. An observed trust edge without event history receives `h_uv=1`, with missingness reported. Creation records must not be duplicated as activity events.

Future-created relationships and future social events are excluded when timestamps are available. A static edge with a creation timestamp after `T_train` cannot enter the training graph through future metadata. The current static Ciao trust network has no timestamp semantics that permit this historical check.

## 5. Exact social normalization order

The initial controlled experiments preserve the existing social normalization order. Let `B1` be the existing Stage 1 social matrix before the identity addition, including the original trust normalization and the original common-item multiplication. Let `B2` be the existing Stage 2 social matrix. The loader adds the identity inline, so B1 denotes the intermediate product. In `T-CLDS/dataloader.py:219–221,238–240,327–360`, let X be the stored UserItemNet, A the directed socialNet and M the original sim_net of common positive item counts on trust records. Retain the loader's CSR duplicate handling. Filter future relationships before building A and M or computing degrees, even with weighting off. Filter future activity before taking the mean. Use γ in [0,1] and the neutral fallback only for eligible edges.

```text
R_ui = 1[X_ui > 0]                 |I_u| = sum_i R_ui
d1_u = sum_i X_ui                   d2_u = sum_v A_uv
Dk_uu = 1/sqrt(dk_u) if dk_u > 0, else 0
B1 = (D1 A D1) ⊙ M                 B2 = D2 A D2
```

Stage 1 scales trust by interaction row sums, including repeated events. Stage 2 uses outgoing trust sums on both sides. Neither stage symmetrizes A. For a single trust entry with d1 values 4 and 9, two common items and Q=0.5, the Stage 1 off-diagonal becomes `(1/6)·2·0.5 = 1/6`. With both d2 values equal to one, Stage 2 gives 0.5. The added unit diagonal stays untouched. SR preserves half of an existing coefficient at zero similarity, so a zero common count still leaves Stage 1 at zero.

Define the temporal multiplier matrix on the existing trust support as

```text
Q_uv = q_uv * h_uv.
```

For Ciao, `h_uv=1`.

The default Phase 5 graphs are constructed exactly as follows.

```text
Stage 1: S1_temporal = (B1 ⊙ Q) + I
Stage 2: S2_temporal =  B2 ⊙ Q
```

Here `⊙` is elementwise multiplication and `I` is the same Stage 1 identity matrix used by the existing implementation. No degree matrix is recomputed after applying `Q` in the initial controlled experiments. The original Stage 1 common-item mechanism remains inside `B1`, and Stage 2 remains the existing Stage 2 graph multiplied by the same temporal social factor.

With temporal social weighting disabled, `Q_uv=1` on every existing trust edge. Therefore

```text
S1_temporal = B1 + I
S2_temporal = B2,
```

which must reproduce the original Stage 1 and Stage 2 social graphs within justified numerical tolerance. This is the compatibility condition for the experiment.

Normalizing the newly weighted adjacency after applying `Q` would produce a different graph and is not the default. It is a separate optional ablation, for example

```text
D_Q = diag((sum_v (B ⊙ Q)_uv)^(−1/2)),
S_Q = D_Q (B ⊙ Q) D_Q,
```

with zero inverse degree for zero-degree rows. This ablation must not be mixed into the initial comparison.

Interaction propagation remains unchanged. No dense adjacency, dense all-user similarity matrix or dense `A²` is introduced.

## 6. Leakage and cache policy

Use `T_train` for interaction ages and any available social timestamps. Exclude validation and test events, future-created relationships, future social events and future-derived statistics from training graph construction. The static Ciao trust network remains usable as a compatibility input, but its historical availability cannot be verified.

Cache identity must include the split fingerprint, training cutoff policy, social weighting mode, preference kernel, half-lives, `β`, social-time mode and any social-time parameters. A cache generated with different temporal settings or future-aware metadata cannot be reused.

## 7. Computational design

Let `E` be the number of directed trust edges, `I_u` the number of binary training-support items for user `u`, `J_uv = |I_u ∩ I_v|`, and `P` the total number of nonzero binary user-item coordinates.

- Processing N training events and retaining maxima in hash maps takes expected `O(NK)` time for `K=3` and `O(P)` storage. With sorted CSR rows instead, a two-pointer intersection scans up to `O(|I_u|+|I_v|)` entries per edge.
- For each trust edge, scanning the smaller user support and checking membership in the other support is `O(min(|I_u|,|I_v|))` with hash or equivalent sparse membership. The numerator work is `O(J_uv)` after the supports are intersected.
- Total sparse similarity cost is `O(sum_(u,v) min(|I_u|,|I_v|))` for support scans, plus `O(sum_(u,v) J_uv)` for products. It is incorrect to describe the cost only as shared-item scanning because support traversal is also required.
- Applying `Q` to existing sparse matrices is `O(E)` and stores the original trust support.
- Optional social-event aggregation is `O(QK)` for `Q` event records.
- Each social propagation remains sparse matrix multiplication proportional to stored social nonzeros and embedding dimension.

## 8. Proposed experiment configurations

All conditions use aligned supervision, the frozen T-CLDS-MR interaction configuration, the selected chronological split, and source-compatible normalization. `T-CLDS-MR` is the matched control with validation NDCG@10 `0.0115913`.

| ID | Configuration | Stage 1 graph | Stage 2 graph | Purpose |
|---|---|---|---|---|
| C0 | Matched T-CLDS-MR control | Existing `B1 + I` | Existing `B2` | Preserve the validated control |
| C1 | T-CLDS-MR-SP, `β=1` | `B1 ⊙ Q + I` | `B2 ⊙ Q` | Pure count-normalized temporal social similarity |
| C2 | T-CLDS-MR-SR, `β=0.5` | `B1 ⊙ Q + I` | `B2 ⊙ Q` | Residual count-normalized temporal social similarity |

Reuse C0 from `PROGRESS.md:270–275` and match its fast profile, seed 2020, split `0579c7e2eefb68cc` (global 85/5/10), optimizer, schedule and stopping rule. Report each candidate's validation delta against the unrounded `0.0115912730` and SR minus SP. A1 denotes only the deferred normalization ablation in §5. Social-time creation and repeated-event conditions are future optional experiments and are unavailable for Ciao under the selected static trust input. Redundant conditions with identical graphs are removed. In particular, a separate `h_uv=1` condition is unnecessary because it is exactly the default in C0–C2.

## 9. Verification plan before implementation

1. **Static graph compatibility.** With `Q=1` on the existing trust support, compare generated Stage 1 and Stage 2 sparse values, indices and shapes with the original graphs. Canonicalize CSR ordering and require exact support and values for the unchanged path. For reordered float32 arithmetic only, allow relative error up to `1e−6` (about eight machine epsilons for a short product chain), zero absolute tolerance, and report maximum errors. Unit preference weights alone recover binary cosine and generally do not disable social weighting.
2. **Normalization-order test.** Verify that the default path computes `B1 ⊙ Q + I` and `B2 ⊙ Q` without recomputing degrees after `Q`. Verify that A1 is isolated as a separate optional path.
3. **Similarity bounds.** Assert `0 ≤ s_temporal ≤ 1` and `0 ≤ q_uv ≤ 1` on a fixture and on sampled real edges.
4. **Zero-history safety.** Users with zero binary history produce `s_temporal=0`, no NaN or infinity, and `q_uv=0` for SP or `q_uv=0.5` for SR.
5. **All-one recovery.** Set all temporal weights to one and recover binary cosine exactly on a hand-built fixture.
6. **Recent-versus-historical test.** Use the two-item example above and verify `1 > 3721/9216` for the proposed similarity while weighted cosine gives one for both identical-direction pairs.
7. **Sparse-reference equivalence.** Compare sparse intersection results with a manually calculated dense reference for every edge in a small fixture, including disjoint supports and zero-history users.
8. **Repeated-event rule.** Verify that the preference vector uses the maximum event weight per coordinate while the interaction propagation matrix still uses its existing summation aggregation.
9. **Leakage test.** Changing validation or test timestamps, adding post-cutoff social events, or adding a future-created relationship cannot change the training graph under the declared policy.
10. **Social timestamp semantics.** A fixture with one creation record and multiple activity records confirms independent handling and no duplicate creation-as-activity event.
11. **Sparsity and finiteness.** Confirm that social nonzeros remain tied to the trust topology, zero-degree handling is finite, and both propagation stages produce finite outputs, losses and gradients on a small fixture.
12. **Cache separation.** Different kernels, `β`, social-time modes, half-lives and cutoffs produce different cache identities.

## Decision boundary

Phase 5 remains at the design stage. The initial implementation requires approval of C0–C2, the exact static Ciao limitation, the training-cutoff policy and the verification plan. No result is claimed for any proposed social condition. T-CLDS-MR remains frozen as the matched control with validation NDCG@10 `0.0115913`.
