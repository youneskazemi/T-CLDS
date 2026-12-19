# Constraints

- The age reference timestamp is the training-split maximum only.
- Validation and test rows never contribute to temporal weights, cache identity for weighted training graph values, or half-life diagnostics.
- The unweighted interaction support continues to control positive sampling and training-positive evaluation masks.
- Social similarity and social propagation remain unweighted by event age.
- Candidate half-lives are selected on validation NDCG@10; test is deferred until one candidate is chosen.
- Fast-profile scores are not directly comparable to the full-profile baseline.
- Existing baseline outputs/checkpoints and `CLDS-original/` remain preserved.
- No Phase 4B work is in scope.
