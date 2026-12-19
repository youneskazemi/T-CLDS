# Inherited CLDS contrastive label mismatch

**Status:** documented implementation correction; not a temporal contribution
**Date:** 2026-12-19

## Baseline policy

From Phase 4B onward, **CLDS-E** (aligned contrastive supervision) is the primary controlled baseline for temporal experiments. CLDS-Legacy remains preserved as a source-compatible secondary reference. Temporal claims must compare matched supervision conditions and must not attribute the effect of label correction to temporal weighting.

## Original source provenance

- Repository: https://github.com/mgf9505/CLDS-master
- Inspected commit: `5dd936e16450e7513f109d0826d13b2e46714ce9`
- Original source: `model.py`
- Relevant source regions: `CLDS-original/model.py:167–171,196–220,242–277`
- Local paper: `papers/CLDS.pdf`, §3.5 p. 4 and §3.6 p. 5, especially Eqs. (9)–(10), (14)–(15). The paper describes genuine representation views as positive and disrupted/corrupted views as negative; PDF text extraction can lose some math glyphs, so polarity is stated from the surrounding text and source construction.

## Inherited implementation issue

For three graph layers, the source constructs score blocks in this order:

```text
Direction 1: Real L1, Real L2, Real L3, Shuffled L1, Shuffled L2, Shuffled L3
Direction 2: Real L1, Real L2, Real L3, Shuffled L1, Shuffled L2, Shuffled L3
```

The source code computes `sc_1` and `sc_2` from real social views, and `sc_3` and `sc_4` from shuffled views (`model.py:205–210`). It then stacks the direction and layer axes and flattens the tensor (`model.py:214–225`). The legacy BCE target is constructed as:

```python
lbl_1 = torch.ones((1, logits.detach().shape[1] // 2))
lbl_2 = torch.zeros(lbl_1.shape)
lbl = torch.cat((lbl_1, lbl_2), 1)
```

For three layers this yields:

```text
Direction 1 legacy: [1, 1, 1, 1, 1, 1]
Direction 2 legacy: [0, 0, 0, 0, 0, 0]
```

The intended real-versus-shuffled labels are:

```text
Direction 1 aligned: [1, 1, 1, 0, 0, 0]
Direction 2 aligned: [1, 1, 1, 0, 0, 0]
```

Therefore exactly half of the `4UL` label assignments disagree with the real/shuffled convention for any number of users `U` and graph layers `L`.

## Tensor shape and flattening

At each graph layer, the source appends two real score vectors and two shuffled score vectors. Stacking along the final axis produces a tensor with shape:

```text
(1, 2U, 2L)
```

The first axis after flattening indexes the two scoring directions and users; the last axis indexes real/shuffled blocks and graph layers. The aligned target for each direction/user row is:

\[
[\underbrace{1,\ldots,1}_{L},\underbrace{0,\ldots,0}_{L}].
\]

The corrected implementation exposes:

```json
"contrastive_label_mode": "legacy"
```

and:

```json
"contrastive_label_mode": "aligned"
```

`legacy` remains the default for source compatibility. `aligned` changes only the BCE target layout. It does not alter graph construction, propagation, sampling, social graphs, BPR, regularization, attribute loss or optimizer settings.

## Supporting evidence

### Checkpoint replay

Frozen checkpoint replay showed the legacy logits separate the two scoring directions rather than simply separating real from shuffled blocks. The corrected labels are therefore a supervision correction, not a claim that the learned representations were otherwise invalid.

| Run | Implemented legacy BCE | BCE using aligned labels on frozen logits |
|---|---:|---:|
| CLDS-Legacy | 0.505638 | 13.9138 |
| T-CLDS-S Legacy, 365 days | 0.505657 | 6.5281 |
| S2 Legacy, 730 days | 0.506109 | 3.3897 |
| S3 Legacy, 1,460 days | 0.506248 | 3.5658 |

The offline values are computed on frozen logits. They are diagnostic measurements, not new training results.

### Tests and regression verification

`T-CLDS/tests/test_contrastive_alignment.py` covers graph depths 1, 2, 3 and 4, both scoring directions, default/legacy/aligned modes, exact logit ordering, exact target tensors, BCE equality, finite losses and finite gradients. The legacy path was replayed against the Phase 4A release-3 source for both training stages and depths 1–4; losses, output tensors and populated gradients matched exactly.

The broader Phase 4A-E fixture suite passed. Existing aligned-control and single-scale behavior remained regression-compatible. No source-compatible results were overwritten.

## Experimental findings

All values are fast-profile validation NDCG@10 from one seed, using the same split and matched fast settings. Test evaluation was deferred.

| Run | Supervision | Temporal weighting | Best validation NDCG@10 |
|---|---|---|---:|
| CLDS-Legacy | Legacy | None | 0.0117053 |
| T-CLDS-S Legacy | Legacy | 365 days | 0.0106154 |
| CLDS-E | Aligned | None | 0.0109381 |
| T-CLDS-S Aligned | Aligned | 365 days | 0.0109600 |

The temporal candidate's relative comparison changes from approximately **−9.31%** versus CLDS-Legacy to approximately **+0.20%** versus CLDS-E. The absolute aligned gap is only `+0.0000218960` NDCG@10.

## Scientific interpretation

The correction aligns the BCE labels with the intended real-versus-shuffled contrastive polarity described by the paper and score construction. It does not guarantee better recommendation accuracy. The aligned control itself scored lower than the legacy control, while the aligned temporal run scored slightly higher than its legacy counterpart. The correction therefore changes the experimental baseline and must be treated as an independent implementation factor.

These findings are preliminary, based on one seed and one fast profile. They do not establish that the mismatch explains all performance differences, nor do they establish a general temporal improvement. Test results have not been used and must remain deferred until the evaluation protocol permits them.

## Methodological decision

1. **CLDS-E is the primary baseline** for Phase 4B and later temporal experiments.
2. All controlled temporal comparisons must use aligned supervision in both baseline and temporal runs.
3. **CLDS-Legacy remains preserved** as the source-compatible reproducibility reference and secondary overall comparison.
4. The label correction is not counted as one of the four temporal contributions.
5. Future reports, tables, plots and methodology documents must use the terms `CLDS-Legacy`, `CLDS-E`, `T-CLDS-S`, `T-CLDS-M` and `T-CLDS-MR` consistently.
6. A full-profile CLDS-E baseline is required for the final matched evaluation stage before a final T-CLDS claim is made.
7. No current implementation, result archive or existing experiment is modified by this documentation decision.

## References

- `CLDS-original/model.py:167–171,196–220,242–277`
- `T-CLDS/model.py:98–100,281–291`
- `T-CLDS/tests/test_contrastive_alignment.py:31–90`
- `research-notes/phase4a_diagnostic.md`
- `research-notes/phase4ae_contrastive_alignment.md`
