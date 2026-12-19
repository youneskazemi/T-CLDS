# Architecture

`SocialGraphDataset` keeps `UserItemNet` as the unweighted support for sampling, evaluation masking, and social similarity. In `single_decay` mode it builds a separate weighted user-item CSR matrix from training events, sums repeated coordinates, and constructs the bipartite block adjacency from that matrix. Both interaction propagation scales use this adjacency and its weighted degree factors. Existing factored two-hop propagation remains in `model.py`; social graphs are unchanged. Cache identity includes split, weighting mode, and half-life.
