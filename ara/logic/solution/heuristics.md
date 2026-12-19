# Heuristics

## H01: Measure normalization in the implementation dtype
- **Rationale**: Very small event weights can appear representable in float64 but underflow in float32 products used by `A @ degree(A)`. Degree factors can then become zero and change factored second-order propagation.
- **Provenance**: ai-executed
- **Sensitivity**: high
- **Code ref**: [`T-CLDS/dataloader.py`, `_interaction_degrees`, `_event_decay_weights`]
