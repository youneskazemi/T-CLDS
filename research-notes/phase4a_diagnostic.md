# Phase 4A-D — Why did the temporal runs peak early?

18 December 2026 · Ciao chronological 85/5/10 · fast profile · seed 2020

**Decision.** Keep the original runs as the source-compatible comparison. Before adding temporal kernels, isolate an inherited mismatch between contrastive scores and labels. The mismatch is verified. Its effect on the ordering of half-lives is unknown. A second verified mechanism is that the two-hop operator changes scale under decay even when every edge is scaled uniformly.

## 1. Evidence and learning curves

Read `fast_clds_chrono85.zip` and `fast_tclds_s1.zip` through `fast_tclds_s3.zip` in `F:/Users/ParadoX/Downloads/`. Within each ZIP use `tclds/outputs/ciao-temporal-85-5-10/0579c7e2eefb68cc/fast/` plus `single_decay_{365,730,1460}d/` for the temporal runs. Checked `config.json`, `results.json`, `training.jsonl`, `validation_curve.csv`, `best_validation.pt`, `last_checkpoint.pt` and the three sparse matrices in `tclds/cache/`. The resolved configs matched after removing mode and half-life from both weighting locations. Kaggle used a Tesla T4, Torch 2.11.0+cu130, dimension 64, three layers, batch 4,096 and 59 optimizer steps per epoch. Epochs 0–499 allow **500 epochs**, or up to 29,500 optimizer steps. Earlier notes calling this 500 updates used the wrong unit.

All epoch logs were contiguous from zero. Each CSV NDCG@10 matched its log entry. Each maximum matched the selected epoch and best checkpoint. The four results defer test evaluation. Only the training CSV was used for fresh data calculations.

| Run | 200 | 210 | 220 | 260 | 300 | 310 | Peak (epoch) | Last (epoch) | Stale checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | .005154 | .005912 | .005918 | .008687 | .009753 | .009953 | .011705 (420) | .010104 (499) | 8 |
| S1 · 365 d | .005405 | .007213 | .008341 | .010615 | .007758 | .007001 | .010615 (260) | .008087 (360) | 10 |
| S2 · 730 d | .004671 | .010081 | .009236 | .007557 | .005578 | .005368 | .010081 (210) | .005368 (310) | 10 |
| S3 · 1,460 d | .008233 | .008743 | .007205 | .006955 | .007223 | .006442 | .008743 (210) | .006442 (310) | 10 |

**No pre-training validation exists.** `T-CLDS/train.py:242–265` trains first and validates from epoch 200 every ten epochs and at the horizon. Only best and last checkpoints survive in the output directories. Epoch 200 already includes 59 stage-two steps. Epoch 210 is the second observation, after 649 such steps. We cannot recover the ranking at 199, the immediate ranking change across the switch, or the exact peak between checks.

All four improve from 200 to 210. S2 more than doubles, while S3 starts highest and gains only .000510. Both lead the control at 210. By 310 S2 and S3 have lost 46.7% and 26.3% of their own peaks. S1 leads at 260 and finishes 23.8% below its peak. At the common horizon of 310 the best observed scores rank S1, S2, control, S3. The control first beats S1's peak at 340. Thus the temporal disadvantage depends partly on when comparison ends. Using the specified stopping rule, all temporal runs hit ten stale checks after satisfying the 100-epoch fine-tuning minimum. The control reached the horizon (`train.py:50–56,269–282`). Later recovery after stopping is unknown. Best-score deficits versus control were 9.31%, 13.87% and 25.31%.

### Loss evidence

| Mean total loss | 0 | 100 | 199 | 200 | 201 | 210 | 220 | Best validation epoch | Last |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 6.8223 | 6.2722 | 6.2328 | 7.2880 | 7.1490 | 6.9628 | 6.8718 | 6.7301 | 6.7264 |
| S1 | 6.8525 | 6.2748 | 6.2362 | 7.4225 | 7.2770 | 7.0180 | 6.8867 | 6.7649 | 6.7350 |
| S2 | 6.8496 | 6.2701 | 6.2349 | 7.4080 | 7.2411 | 6.9729 | 6.8560 | 6.9729 | 6.7412 |
| S3 | 6.8451 | 6.2708 | 6.2349 | 7.3870 | 7.2138 | 6.9564 | 6.8534 | 6.9564 | 6.7423 |

`Procedure.py:9–22` averages minibatch totals. `utils.py:16–24` sums BPR, 0.0001 × regularization, 9 × attribute loss and stage-two BCE. BCE is zero before 200 by construction. The switch also replaces the user input with the average of two tables, changes social propagation and introduces shuffled negatives (`model.py:118–204`). The last stage-one social output is copied into user1, while user2 has no equivalent copy. The regularizer still references the original user table (`model.py:234–253`). The loss jump cannot be assigned solely to BCE. Full component trajectories were never logged.

For two component snapshots per run, replayed `model.bpr_loss` on CPU under `torch.inference_mode()` with no optimizer. Used 4,096 common training triples, NumPy `default_rng(2020)` drawing all users uniformly with replacement, then one uniformly chosen unique positive per draw in CSV encounter order, then uniform rejection-sampled unseen training items. Reset `np.random.seed(2020)` before each forward for the social shuffles. These are fixed probes, distinct from historical minibatches.

| Run | Probe BPR best → last | Implemented BCE best → last | Best BCE with labels aligned offline |
|---|---:|---:|---:|
| Control | .02539 → .02224 | .505638 → .505636 | 13.9138 |
| S1 | .06416 → .03132 | .505657 → .505798 | 6.5281 |
| S2 | .27099 → .03776 | .506109 → .505643 | 3.3897 |
| S3 | .25864 → .03728 | .506248 → .505645 | 3.5658 |

The training-pair margins improved on this probe even as validation declined. That is consistent with increasing specialization to training pairs. The snapshots cannot establish overfitting, a monotonic component trajectory or a causal role for BCE.

## 2. Contrastive supervision audit

`T-CLDS/model.py:206–225,275–281` and `CLDS-original/model.py:201–220,270–276` share the same ordering. Each layer concatenates two blocks of U real scores and separately two blocks of U shuffled scores. Stacking along dimension 2 produces shape `(1, 2U, 2L)`. Flattening makes each row read `[real1, real2, real3, shuffled1, shuffled2, shuffled3]` for L = 3. The target instead assigns ones to the first half of the flattened vector and zeros to the second half.

| Score block | Implemented target per row | Target by real/shuffled origin |
|---|---|---|
| First U rows, sc_1 and sc_3 | 111111 | 111000 |
| Second U rows, sc_2 and sc_4 | 000000 | 111000 |

**42,318 of 84,636 assignments disagree** with the real/shuffled convention in every run. The current target separates the two scoring directions. A one-layer, one-user example gives `[sc_1, sc_3, sc_2, sc_4]` with `[1,1,0,0]`. This conflicts with the code's true/false grouping even without multiple layers.

At the control's best checkpoint the first block's mean real/shuffled logits were +27.93/+34.17, versus −19.46/−22.32 in the second. S2 gave +5.94/+7.21 and −4.32/−4.78. All four had the same sign pattern. The last column above recalculates BCE on identical frozen logits with repeated `111000` targets. It measures disagreement with those labels, not corrected training performance. This inherited issue affects the control too. Neither the mismatch nor its magnitude explains the relative ranking by itself.

## 3. Graph and embedding checks

`dataloader.py:39–44,69–75,264–302` uses training ages in days and sums float32 event weights at repeated pairs. Rebuilt CSR from `ciao_temporal_85_5_10/train.csv` using the loader's decay helper and independently assembled the bipartite block matrix. All four caches matched the rebuilt row pointers, column indices and values exactly (maximum absolute error 0). Each had 480,312 directed entries for 240,156 pairs from 241,513 events. Both social matrices were numerically identical across runs (`dataloader.py:304–338`). Positive sampling remains uniform over training support (`utils.py:27–42`). These checks establish cache consistency. The comparison shares the weight helper, whose formula was also inspected directly.

Let A have off-diagonal blocks R and Rᵀ, d = A1, q = Ad, D₁ = diag(d⁻¹ᐟ²), D₂ = diag(q⁻¹ᐟ²). Layer 1 uses P = D₁AD₁. Layers 2 and 3 use Q = D₁A²D₂ through two sparse products (`model.py:80–85,182–192`). This matches `CLDS-original/dataloader.py:302–319`. Q differs from both P² and symmetric D₂A²D₂. A two-hop path contributes the product of its edge weights divided by √(d_source q_destination) in row/column order.

Under A → cA, d → cd and q → c²q. Hence P is unchanged, while Q → √c Q. The untransformed item branch traversing Q twice therefore scales by c for its deepest term, holding input fixed. The skip term and first layer stay fixed. Symmetric two-hop normalization would cancel uniform scaling but would change the reference model. With real decay, edge weights also change relative to neighbors.

**Numerical check.** One user with two item weights 1 and .25 gives first-hop coefficients .89443 and .44721. Scaling both by .25 leaves them unchanged and halves Q's user diagonal from .92195 to .46098. Explicit and factored Q on `[1,2,3]` agreed within relative tolerance 1e−6. No full-size A² was materialized.

| Run | Mean event weight | Median P row sum U / I | Median Q row sum U / I | Max Q row sum |
|---|---:|---:|---:|---:|
| Control | 1 | 1.997 / .164 | 3.177 / 6.325 | 88.36 |
| S1 | .131 | 1.835 / .157 | .505 / 1.525 | 38.64 |
| S2 | .262 | 1.951 / .164 | 1.220 / 3.053 | 44.80 |
| S3 | .459 | 1.985 / .165 | 1.997 / 4.446 | 58.24 |

P1 and Q1 measure response to constant input. No zero D₁ or D₂ factors occurred. This rules out the previously observed 30-day underflow for these candidates. S1 changed Q most and ranked highest among temporal runs. A simple explanation that greater attenuation always hurts is inconsistent with this ordering.

### Representation magnitudes

Replayed each best checkpoint in stage two through unchanged `CLDS.computer` on the cached matrices. Measured median row L2 norms across all 7,053 users and 83,352 items. Split the bias-free `social_s` projection into its interaction and social input blocks, verified their sum against its output, and measured the ratio of projected Frobenius norms before joint normalization. Layer ratios quantify magnitude, not shares of prediction utility.

| Run | Raw user1 / user2 | Raw item | Final user / item | Interaction ÷ social by layer | Final item with fixed control parameters |
|---|---:|---:|---:|---:|---:|
| Control | 5.650 / 4.403 | 4.616 | 1.207 / 4.547 | 7.60 / 3.05 / 3.90 | 4.547 |
| S1 | 5.556 / 4.423 | 5.322 | 1.224 / 2.588 | 25.60 / 8.18 / 6.49 | 2.103 |
| S2 | 3.431 / 1.729 | 3.958 | .592 / 2.084 | 31.83 / 12.19 / 9.34 | 2.702 |
| S3 | 3.209 / 1.618 | 3.661 | .558 / 2.566 | 19.47 / 8.74 / 7.35 | 3.298 |

`model.py:195–231` reuses the positive social input tables each layer, normalizes each entire fused user matrix to unit Frobenius norm and averages it with the unnormalized input across layers. Items lack that normalization. At different best epochs the learned parameters confound comparisons. Holding the epoch-420 control parameters fixed and swapping only the cached interaction graph left median user norms near 1.207 in every case. The last column isolates the item magnitude change. With those fixed parameters the layer-three interaction/social ratio fell from 3.90 to 1.27/2.18/2.71. The larger ratios at temporal runs' own peaks cannot be attributed to graph scaling alone. No rankings were computed for these swaps.

## 4. Training-only reference comparison

Let T be the latest training time, Tᵤ the user's latest training time, and all differences in days. Global g = 2^(-(T−t)/h), personal p = 2^(-(Tᵤ−t)/h). Then g = cᵤp with cᵤ = 2^(-(T−Tᵤ)/h). Within-user event ratios are identical. Global decay additionally discounts inactive users. If dᵖᵢ and dᵍᵢ are item degrees, Pᵍᵤᵢ/Pᵖᵤᵢ = √(cᵤ dᵖᵢ/dᵍᵢ). Thus user scaling can survive normalization for shared items. For an item exclusive to one user the first-order factor cancels.

Median training age falls from 1,961 to 392 days. Median inactivity across users is 1,456 days. At h = 365 this gives a global multiplier of about .063 for that inactivity. The share of events at weight one rises from .033% to 3.74% including ties. Computed directly in float64 using training timestamps grouped by user, without a new graph variant.

| Days | Global p10 / p50 / p90 | User-relative p10 / p50 / p90 | Mean global / user | Event ESS global / user |
|---:|---|---|---|---|
| 365 | .00271 / .02414 / .44700 | .04459 / .47501 / .97007 | .13058 / .49114 | 64,425 / 164,066 |
| 730 | .05204 / .15536 / .66858 | .21116 / .68921 / .98492 | .26191 / .64090 | 126,865 / 201,984 |
| 1,460 | .22811 / .39416 / .81767 | .45953 / .83019 / .99243 | .45931 / .77454 | 194,537 / 226,070 |

ESS = (Σw)²/Σw² measures concentration. Neither reference yields weights below .001 for these horizons. For the earlier 30/180-day probes the fraction below .001 drops from 93.14%/55.20% globally to 56.81%/7.96% personally. Personal time can give a years-old last event full weight. Larger ESS alone says nothing about ranking quality.

## Baseline terminology for later phases

From Phase 4B onward, use **CLDS-E** (aligned contrastive supervision) as the primary controlled baseline. Preserve **CLDS-Legacy** for source-compatible reproducibility and secondary overall comparisons. Do not attribute the label-correction effect to temporal weighting. The permanent provenance and evidence record is `research-notes/clds_contrastive_label_correction.md`.

## 5. Options and decision for Phase 4B

All three proposed event rules can be aggregated into one sparse R before normalization while retaining binary sampling support and static social graphs. Mixing raw weights generally differs from mixing normalized operators.

| Option | Mathematical effect | Limitation |
|---|---|---|
| A · λ2^(−a/hₛ) + (1−λ)2^(−a/hₗ), hₛ < hₗ, λ ∈ [0,1] | Fast initial decay and a slower tail. A² includes cross-kernel paths. | Both terms vanish with age. Adds a mixing choice and two horizons without isolating supervision or scale. |
| B · (1−α) + α2^(−a/h), α ∈ [0,1] | Special case of A with infinite long horizon. Preserves at least 1−α per event. α = 0 recovers the control and α = 1 recovers S1 at 365 days. | The floor bounds raw mass, with no guarantee that normalized coefficients or rankings interpolate linearly. |
| C · 2^(−(Tᵤ−t)/h) | Removes between-user inactivity discount without changing within-user ordering. No extra scalar beyond h. | Loses absolute freshness and changes shared-item degree and two-hop scale together. |

**Smallest next experiment, proposed only.** First add a synthetic score-order assertion in a separate experimental branch. Then run one matched pair of additional validation-only fast runs, control and S1, changing only the BCE target layout to repeated `[1,1,1,0,0,0]` per score row. Compare with the corresponding two frozen runs. Retain the original implementation and results as a named source-compatible condition. Keep split, seed, optimizer, social paths, graph normalization, epoch cap and patience fixed. Record BPR, BCE, regularization and attribute loss separately. Capture a stage-one snapshot at 199 for offline validation, then inspect 200, 210 and the existing evaluation schedule. Use copies and isolated RNG for extra diagnostics because the forward path copies user weights or shuffles users. Keep selection eligibility unchanged from epoch 200.

Primary endpoint is the difference of gaps `(S1 − control)aligned − (S1 − control)original` in best validation NDCG@10. The original gap is −.0010898785. A nonpositive change gives no support for the hypothesis that alignment narrows this deficit. A positive change warrants paired-seed replication, especially if driven by a weaker control. Report absolute scores and common-epoch curves too. This pair cannot resolve the full S2/S3 ordering. If the specific question is the epoch-210 collapse, repeat the same alignment contrast for S2 next. No performance guarantee follows from fixing the labels.

**First temporal follow-up after the audit.** Prefer B at h = 365 days and one prespecified α = .5 as a midpoint probe against α = 0 and 1 under the same label convention. Its mean raw training weight would be .56529 and its floor .5. This directly tests partial retention with one extra setting. Defer a kernel sweep. A one-seed result is exploratory and should not guide a general improvement claim without replication.

## Reproduction limits

Local read-only diagnostic used `T-CLDS/.venv/Scripts/python.exe -I` on CPU with Torch 2.6.0+cu126, SciPy 1.14.1 and three Torch threads. Read ZIP members in memory. Restricted `weights_only=True` loading initially rejected the NumPy 2 RNG reconstruction path in last checkpoints. Explicit mapping to the local NumPy reconstruction function and array/dtype types allowed all four to load without unrestricted pickle. PyTorch emitted its sparse CSR beta warning. CPU probes are reproducible snapshots under the described sampling scheme, without claiming exact GPU replay. No training, test evaluation, model edits, archive changes or Phase 4B implementation occurred.
