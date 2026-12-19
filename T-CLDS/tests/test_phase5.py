"""CPU-only Phase 5 fixtures. No optimizer steps or ranking evaluation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloader import SocialGraphDataset
from model import CLDS


T = 1_250_000_000
OLD = T - 1460 * 86400
W = 61 / 96
EDGES = [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0), (4, 5), (6, 7)]
MR = dict(interaction_weight_mode='multi_scale_residual',
          interaction_half_lives=[365, 730, 1460], interaction_residual_alpha=0.5)


def graphs(data):
    return tuple(g.to_dense().numpy() for g in (data.getSocialGraph1(), data.getSocialGraph2()))


class SocialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # User 2 has no history. Users 5 and 7 have zero outgoing degree.
        self.rows = [(0, 0, T), (0, 1, T), (0, 1, OLD), (0, 2, OLD),
                     (1, 1, OLD), (1, 2, OLD), (1, 3, T), (3, 3, T)]
        self.rows += [(u, i, T if u < 6 else OLD) for u in range(4, 8) for i in (0, 1)]
        self.write('train.csv', self.rows)
        self.write('validation.csv', [(0, 3, T + 1)])
        self.write('test.csv', [(1, 0, T + 2)])
        self.write('trust.txt', EDGES, 'user,friend')

    def write(self, name, rows, header='user,item,timestamp'):
        path = self.root / name
        path.write_text(header + '\n' + ''.join(','.join(map(str, row)) + '\n' for row in rows),
                        encoding='utf-8')
        return path

    def load(self, mode='disabled', **changes):
        return SocialGraphDataset(self.root, cache_root=self.root / 'cache',
                                  social_weighting=mode, **(MR | changes))

    def test_static_and_zero_beta(self):
        ref = graphs(SocialGraphDataset(self.root, cache_root=self.root / 'default', **MR))
        for data in (self.load(), self.load('pure', social_beta=0)):
            for actual, expected in zip(graphs(data), ref):
                np.testing.assert_array_equal(actual, expected)

    def test_original_normalization_then_multiplier_then_identity(self):
        x = np.zeros((8, 4), dtype=np.float32)
        for u, i, _ in self.rows:
            x[u, i] += 1
        trust = np.zeros((8, 8), dtype=np.float32)
        trust[tuple(zip(*EDGES))] = 1
        # Legacy CLDS counts sums exactly equal to two, including duplicate-only hits.
        common = ((x[:, None, :] + x[None, :, :]) == 2).sum(axis=2)
        for mode in ('disabled', 'pure', 'residual'):
            data = self.load(mode)
            q = np.ones_like(trust)
            if mode != 'disabled':
                q[tuple(zip(*EDGES))] = data.social_scores()[1]
            for index, (matrix, source) in enumerate(zip(graphs(data), (x, trust))):
                degree = source.sum(axis=1)
                inv = np.power(degree, -0.5, where=degree > 0, out=np.zeros_like(degree))
                expected = inv[:, None] * trust * inv[None, :]
                if index == 0:
                    expected *= common
                    np.testing.assert_array_equal(matrix.diagonal(), np.ones(8))
                expected *= q
                if index == 0:
                    expected += np.eye(8)
                np.testing.assert_allclose(matrix, expected, rtol=1e-6, atol=0)

    def test_bounds_and_neutral_missing_times(self):
        binary = np.array([2/3, 0, 0, 2/3, 0, 0, 1, 1])
        for mode, beta in [('pure', 1), ('residual', 0.5)]:
            s, q = map(np.asarray, self.load(mode).social_scores())
            self.assertTrue(((s >= binary/4) & (s <= binary + 1e-7)).all())
            np.testing.assert_allclose(q, 1 - beta + beta*s, rtol=1e-6)
            self.assertTrue(((q >= 1-beta) & (q <= 1)).all())

    def test_zero_history_and_disjoint(self):
        for mode, floor in [('pure', 0), ('residual', 0.5)]:
            s, q = self.load(mode).social_scores()
            for k in (1, 2, 4, 5):
                self.assertEqual(s[k], 0)
                self.assertEqual(q[k], floor)

    def test_unit_weights_recover_binary_cosine(self):
        self.write('train.csv', [(u, i, T) for u, i, _ in self.rows])
        s, _ = self.load('pure').social_scores()
        np.testing.assert_allclose(s, [2/3, 0, 0, 2/3, 0, 0, 1, 1])

    def test_recent_and_historical(self):
        s, _ = self.load('pure').social_scores()
        np.testing.assert_allclose(s[-2:], [1, W**2])
        self.assertGreater(s[-2], s[-1])
        for weight in (1, W):
            p = np.array([weight, weight])
            self.assertAlmostEqual(p @ p / np.linalg.norm(p)**2, 1)

    def test_sparse_reference(self):
        data = self.load('pure')
        with patch.object(csr_matrix, 'toarray', side_effect=AssertionError('unexpected dense conversion')):
            s, _ = data.social_scores()
        expected = 9577 / 27648
        np.testing.assert_allclose(s, [expected, 0, 0, expected, 0, 0, 1, W*W], rtol=1e-6)

    def test_max_vs_sum_and_phase4b(self):
        for mode, alpha in [('multi_scale', 1), ('multi_scale_residual', 0.5)]:
            control = self.load(interaction_weight_mode=mode, interaction_residual_alpha=alpha)
            x = control._interaction_user_item_matrix().toarray()
            self.assertAlmostEqual(float(x[0, 1]), 1 + (1-alpha) + alpha*13/48, places=6)
            for candidate in ('pure', 'residual'):
                data = self.load(candidate, interaction_weight_mode=mode, interaction_residual_alpha=alpha)
                np.testing.assert_array_equal(data._interaction_user_item_matrix().toarray(), x)
                self.assertAlmostEqual(data.social_scores()[0][0], (W + W**2)/3, places=6)

    def test_future_exclusion_and_heldout_invariance(self):
        for mode in ('disabled', 'residual'):
            self.write('trust.txt', EDGES, 'user,friend')
            original = graphs(self.load(mode))
            self.write('trust.txt', [(u, v, T) for u, v in EDGES] + [(1, 3, T+1)],
                       'user,friend,created_at')
            self.write('validation.csv', [(0, 3, T + 100)])
            self.write('test.csv', [(1, 0, T + 200)])
            changed = self.load(mode)
            self.assertEqual(changed.socialNet[1, 3], 0)
            for a, b in zip(original, graphs(changed)):
                np.testing.assert_array_equal(a, b)

    def test_creation_and_activity_are_separate(self):
        self.write('trust.txt', [(0, 1, OLD), (1, 0, T)], 'user,friend,created_at')
        created = self.load('pure', social_time_mode='creation')
        s, q = created.social_scores()
        np.testing.assert_allclose(q, np.asarray(s)*[W, 1], rtol=1e-6)
        events = [(0, 1, T), (0, 1, OLD)]
        for rows in (events, events + [(0, 1, T+1), (1, 0, T+10)]):
            path = self.write('activity.csv', rows, 'user,friend,timestamp')
            active = self.load('pure', social_time_mode='activity', social_events_path=path)
            _, q = active.social_scores()
            np.testing.assert_allclose(q, np.asarray(s)*[(1+W)/2, 1], rtol=1e-6)
            for graph in graphs(active):
                self.assertTrue(np.isfinite(graph).all())

    def test_sparse_finite_both_stages(self):
        torch.manual_seed(2020)
        for mode in ('disabled', 'pure', 'residual'):
            data = self.load(mode)
            for graph, loops in [(data.getSocialGraph1(), 8), (data.getSocialGraph2(), 0)]:
                self.assertEqual(graph.layout, torch.sparse_csr)
                self.assertLessEqual(graph._nnz(), len(EDGES) + loops)
                self.assertTrue(torch.isfinite(torch.sparse.mm(graph, torch.ones(8, 4))).all())
            model = CLDS(dict(latent_dim_rec=4, layer=3, stage2_start_epoch=200,
                              contrastive_label_mode='aligned'), data)
            for epoch in (0, 200):
                model.zero_grad(set_to_none=True)
                bpr, reg, attr, cl, tag = model.bpr_loss(
                    torch.tensor([0, 1]), torch.tensor([0, 3]), torch.tensor([3, 0]), epoch)
                self.assertEqual(tag, int(epoch == 200))
                total = bpr + 1e-4*reg + 9*attr + (cl if tag else 0)
                self.assertTrue(torch.isfinite(total).all())
                total.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_cache_separation(self):
        cases = [self.load(), self.load('pure'), self.load('residual'),
                 self.load('pure', social_beta=0),
                 self.load('pure', interaction_half_lives=[365, 730, 730])]
        path = self.write('events.csv', [(0, 1, OLD)], 'user,friend,timestamp')
        cases.append(self.load('pure', social_time_mode='activity', social_events_path=path))
        self.write('events.csv', [(0, 1, T)], 'user,friend,timestamp')
        cases.append(self.load('pure', social_time_mode='activity', social_events_path=path))
        self.write('train.csv', self.rows + [(4, 1, T+1)])
        cases.append(self.load('pure'))
        self.assertEqual(len({case._cache_dir() for case in cases}), len(cases))
        self.write('train.csv', self.rows)
        for mode in ('pure', 'residual', 'disabled'):
            for a, b in zip(graphs(self.load(mode)), graphs(self.load(mode))):
                np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
