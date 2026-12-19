# Phase 4A-E — Controlled contrastive supervision correction

18 December 2026 · Prepared for Kaggle · No aligned ranking results yet

## Question and evidence

Does matching BCE targets to score origin change validation NDCG@10, and does it change the gap between 365-day decay and unweighted interactions? This is a separate supervision factor. The temporal contribution remains the interaction weighting rule.

`papers/CLDS.pdf` p. 4 §3.5 describes both pre-trained and Gaussian-initialized node representations as positive samples, with random disruption producing the negative view after equations 9–10. On p. 5 §3.6 equation 14 contrasts real and corrupted cross-view terms in both directions. Equation 15 combines ranking and contrastive objectives. These establish the polarity. We retain the source BCE formulation without claiming algebraic identity to every term in the paper. Shuffled indices can include fixed points.

`CLDS-original/model.py:167–171,196–210,218–220,272–276` computes sc_1 (view 2 with summary 1), sc_2 (view 1 with summary 2) and the corresponding shuffled sc_3 and sc_4. Stacking along the final dimension before flattening produces [1, 2U, 2L] for U users and L layers. For direction d ∈ {0,1}, user u, corruption flag c ∈ {0,1} and zero-based layer ℓ, the flat offset is ((dU+u)2+c)L+ℓ. Legacy y = 1−d. Aligned y = 1−c. Thus half the targets differ. With three layers each row receives 111000. Logits, sampling, permutation order, normalization, loss coefficients and optimizer remain unchanged. The BCE derivative with respect to each score remains (sigmoid(z)−y)/(4UL).

`T-CLDS/model.py:98–100,281–291` defaults to legacy when the field is absent. Only aligned mode broadcasts class labels over directions, users and layers. `train.py:158–162,196,208–209` separates aligned output paths and rejects resume, prior best checkpoints and test scoring. `smoke.py:89–92,208–213` propagates the mode and reports the split. Original source and prior archives remain intact.

## Controlled design

| Weighting | Frozen legacy best validation NDCG@10 | Aligned config | Status |
|---|---:|---|---|
| None | 0.011705309340749636 | fast_clds_e.json | Pending |
| 365 days | 0.010615430864589902 | fast_tclds_e.json | Pending |

Each config adds only `contrastive_label_mode = aligned` to its legacy counterpart. Use split 0579c7e2eefb68cc, seed 2020, dimension 64, three layers, batch 4096, evaluation batch 100, Adam lr .001, regularization .0001, epochs 0–499, stage two at 200, evaluation and checkpoint intervals 10, patience 10 and minimum 100 fine-tuning epochs. Start both from scratch. Use the same T4 environment when available and record any runtime differences from Torch 2.11.0+cu130 and Python 3.13.16.

The primary contrast is (aligned temporal − aligned control) − (−0.001089878476159734). A positive value means the gap shifted toward decay. Report both absolute scores, the two within-weighting changes and the actual aligned gap. Narrowing a deficit can reflect a weaker control. A positive interaction alone does not demonstrate a temporal gain. Compare epochs 200, 210, 260 and 310 where observed, best and final scores, stopping epochs and elapsed times. Do not extrapolate past stopping. One seed limits inference. Keep test deferred and Phase 4B on hold until both result archives have been analyzed.

## Diagnostics and verification

- `training.jsonl` records mean minibatch total `loss`, stage, epoch time and unweighted components (`bpr`, `regularization`, `attribute`, `contrastive`). Total = BPR + .0001 × regularization + 9 × attribute + contrastive. Stage-one contrastive loss is zero. `components.first_batch_logits` summarizes the first training forward of each stage-two epoch by direction and real/shuffled origin, pooling users and layers. Mean, population standard deviation and p05/p50/p95 are raw logits, not probabilities or full-epoch distributions (`utils.py:18–49`).
- `pretrain_validation` runs after epochs 0,10,…,190 and 199. `train.py:79–91,270–293` restores the stage-one user1 table written by `computer`, model mode and RNG states. Only `validation` from epoch 200 onward feeds the existing curve CSV, checkpoint selection and patience. Epoch 200 follows its training steps. Diagnostic overhead enters session runtime. `results.json` contains best epoch, NDCG@10 and training seconds. Keep `best_validation.pt`, `last_checkpoint.pt`, config, logs and environment together.
- Ran CPU unittest discovery with `T-CLDS/.venv/Scripts/python.exe -I -B`, one Torch thread and synthetic fixtures, excluding the existing manual-ranking and resume/test-evaluator cases. Ten tests passed in 6.682 s. `tests/test_contrastive_alignment.py:31–89` covers 12 depth/mode subcases at L = 1–4 with both scoring directions, exact logits, targets and BCE, finite component losses and gradients, and nonzero scorer gradient. `tests/test_phase4a.py:195–240` exercised each E config with four tiny epochs with/without diagnostics. Final model tensors and Python/NumPy/Torch CPU RNG states matched exactly, as did selected epoch and stale count. Existing sparse CSR beta and zero-degree social warnings appeared. No Ciao test evaluation occurred.
- Independently replayed the saved local release 3 model and explicit legacy mode with identical synthetic weights, IDs and seeded permutations. Total losses, final user/item tensors and all populated gradients matched bitwise in both stages at all four depths. `dataloader.py` matched release 3 byte-for-byte. This checks CPU behavior, not full GPU reproducibility.

## Baseline terminology for later phases

From Phase 4B onward, **CLDS-E** is the primary matched baseline for temporal comparisons. **CLDS-Legacy** remains preserved as the source-compatible reference. The label correction is an independent implementation factor and is not counted as a temporal contribution. See `research-notes/clds_contrastive_label_correction.md`.

## Kaggle results — 2026-12-19

Inspected `F:/Users/ParadoX/Downloads/fast_clds_e.zip` and `fast_tclds_e.zip` as ZIP data only; no archive contents were executed. Both use split `0579c7e2eefb68cc`, Tesla T4, Python 3.13.16, Torch 2.11.0+cu130, batch 4,096, dimension 64, three layers, seed 2020, stage transition 200, aligned labels, and deferred test evaluation. Both archives contain the expected aligned output path.

| Run | Best epoch | Best validation NDCG@10 | Runtime | Peak allocated | Test |
|---|---:|---:|---:|---:|---|
| FAST-CLDS-E, no decay | 370 | 0.0109380882 | 4,082.76 s | 516,648,960 bytes | Deferred |
| FAST-TCLDS-E, 365 days | 250 | 0.0109599842 | 3,017.21 s | 516,648,960 bytes | Deferred |

The aligned temporal-minus-control gap is **+0.0000218960** NDCG@10 (+0.20% relative to the aligned control). The legacy gap was −0.0010898785. The gap interaction is therefore +0.0011117744. Relative to the earlier legacy runs, aligned control fell 6.55% while aligned 365-day temporal rose 3.25%. This is a one-seed fast-profile result: it is evidence that label mode changes the comparison, not proof of a general improvement.

The aligned control's pre-training diagnostic validation rose from approximately .00 at epoch 0 to .01 by epoch 10 and was about .01 at epoch 199; aligned temporal showed the same rounded pattern. No pre-training values feed selection. At epoch 200 the total-loss jump was 6.23→7.31 for control and 6.24→7.45 for temporal. By epoch 210 total loss fell to 6.98/.7.04 while contrastive loss was about .51 in both. BPR fell from .49/.62 at epoch 200 to .28/.35 at 210. The logs support a stage-transition loss discontinuity and subsequent optimization, but not a causal claim that BCE causes validation changes. Aligned control selected epoch 370; aligned temporal selected 250, so both outlast the legacy S1 peak and neither was stopped at epoch 210.

**Decision status:** do not claim a general temporal improvement from this single seed. The corrected pair makes 365 days validation-preferred by a very small margin, while the original source-compatible pair preferred no decay by a much larger margin. A paired-seed replication is scientifically necessary before Phase 4B. Test evaluation remains deferred until that decision; do not test-score either run yet. The implementation, graph normalization and original archives remain unchanged.


1. Create a new private code dataset `t-clds-phase4ae` using `kaggle_upload_phase4ae_20261218/tclds_phase4ae_release1.zip`. Keep the prior datasets. Attach the new release and existing `ciao-temporal-85-5-10` only. Import `T-CLDS/notebooks/phase3_baseline_kaggle.ipynb` into a fresh GPU notebook.
2. In setup use the Kaggle input browser's Copy Path for `CODE_INPUT` and `DATA_INPUT`. Set each to `Path('…')` pointing at the directory containing `train.py` or `train.csv`, respectively, or at the actual ZIP. Leave all overrides, checkpoint and prior artifact inputs unset. Use `CONFIG_NAME = 'fast_clds_e.json'` first. Run All. Smoke is a separate process. The training cell checks CUDA, fingerprint, aligned mode and deferred test before launch.
3. Download the printed `fast_clds_e_artifacts.zip`. Repeat in a fresh session with `CONFIG_NAME = 'fast_tclds_e.json'` and download `fast_tclds_e_artifacts.zip`. No test cell action is needed. Retain both archives.

Release 1 has 25 members and 47,304 bytes. SHA-256 `7df4f082bc0623cec84746985b1a85809027d3d76810e1010a56435f99b86081`. ZIP integrity, exact file contents, Python compilation, notebook cell compilation, JSON parsing and both packaged setup/config paths with placeholder data files passed. No remote execution or performance conclusion yet.
