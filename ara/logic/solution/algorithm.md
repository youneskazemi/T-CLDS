# Algorithm

For each training event `(u, i, t)`, calculate `age_days = (max(train_timestamp) - t) / 86400` and `w = 2 ** (-age_days / half_life_days)`. Coalesce duplicate `(u,i)` entries by summing weights. Form `A = [[0, Rw], [Rw.T, 0]]`. The existing normalization computes `D1 = diag(degree(A)^-1/2)` and `D2 = diag((A @ degree(A))^-1/2)`, with zero inverse factors for zero degrees. Propagation remains `D1 A D1` and factored `D1 A^2 D2`.
