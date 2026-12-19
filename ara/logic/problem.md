# Problem

## Scope

T-CLDS extends CLDS-Chrono on a strict global chronological Ciao 85/5/10 split. The interaction graph can optionally assign training-event weights by age relative to the maximum timestamp in the training split. The initial evaluation question is whether a single exponential half-life preserves useful historical interaction evidence while changing graph propagation meaningfully.

## Constraints

- Weight timestamps and graph values are derived from training events only.
- Keep sampling support, evaluation masking, and social graphs unchanged.
- Select half-life by validation NDCG@10; do not score test candidates.
- Preserve the frozen baseline and CLDS-original.
- This record does not include Phase 4B or a temporal performance claim.
