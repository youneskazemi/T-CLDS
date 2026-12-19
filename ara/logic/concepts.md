# Concepts

- **Event age:** `(max_training_timestamp - event_timestamp) / 86400`, in days, with the maximum calculated from training rows only.
- **Single exponential half-life:** `w = exp(-ln(2) * age_days / half_life_days)`; an event one half-life old has weight 0.5.
- **Event ESS:** `(sum(w) ** 2) / sum(w ** 2)` over event rows; a concentration diagnostic, not an independent-sample count.
- **Coalesced-pair ESS:** the same calculation after repeated user-item event weights are summed into graph edges.
- **Validation selection:** choose a checkpoint by validation NDCG@10; defer test evaluation until the half-life is chosen.
