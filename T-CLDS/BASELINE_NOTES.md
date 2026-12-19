# T-CLDS baseline implementation notes

## Normalization behavior

Verified against `CLDS-original/dataloader.py` lines 302–319: the first interaction adjacency uses `d_mat @ adj_mat @ d_mat`. The second adjacency is constructed from user-user and item-item co-occurrence and the source computes `d_mat @ adj2_mat @ d2_mat`. T-CLDS preserves that second formula exactly for baseline reproduction. Freshly built and loaded graph matrices use the same per-split cache location and format.

The local copy of the CLDS paper (`papers/CLDS.pdf`), §3.3, Eqs. (4)–(5), p. 4, defines the higher-order aggregation with a degree matrix computed from the selected higher-order adjacency on both sides. For the second-order graph this corresponds to `d2_mat @ adj2_mat @ d2_mat`. This differs from the source formula above. The symmetric paper-equation form is documented as a proposed correction only and is not applied to the reproduction; retain `d_mat @ adj2_mat @ d2_mat` until a separate corrected-baseline experiment is explicitly designed.

## Sparse social similarity

The reference implementation materializes the full user-item matrix as a dense array, then assigns each trust edge the count of coordinates where `R[user] + R[friend] == 2`. T-CLDS preserves that rule using sparse row addition and counts stored values equal to two. This avoids allocating a dense user-item matrix while retaining behavior for repeated interaction counts, including the original rule's exclusion of sums greater than two.

`smoke.py` invokes `assert_sparse_similarity_equivalence()`, comparing sparse and original dense calculations for three edge pairs on a small graph with both binary and repeated interaction values. Runtime assertion execution is recorded separately from general CUDA/PyTorch smoke validation.

## Data, evaluation, and caches

- CSV inputs retain the original pandas split dataframes and timestamp columns; timestamps are not used in graph construction or weighting.
- Original `train_set.txt`, `test_set.txt`, and `trust.txt` sources remain supported. Validation is optional for the original two-way split.
- Chronological ranking candidates and training negatives come from the training item mapping. The original-split control uses the reference full item catalog. Training positives are masked in evaluation and excluded from that user's negatives. The original split has no chronological guarantee or validation split; it uses the final scheduled epoch. Chronological validation and test are evaluated separately; test metrics do not select checkpoints.
- Graph caches live below the configured T-CLDS cache root and include dataset, split label/content fingerprint, and graph-configuration fingerprint.

## Runtime status

Both full-data CUDA smokes passed (original and chronological split), with two BPR updates per branch, finite losses and gradients, and contrastive activation only at epoch 2000. Explicitly materializing the two-hop graph failed under local allocation limits; the equivalent factored form applies `A` twice with the same outer degree scaling. Its peak graph storage was about 5.2 MiB for chronological Ciao. No full training was run. See `../research-notes/phase3_baseline.md` for measured resource use and the limits of the timing extrapolation.
