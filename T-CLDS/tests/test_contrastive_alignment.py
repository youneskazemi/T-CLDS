import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import CLDS


class TinyGraph:
    n_users = m_items = 3

    def getInteractionGraph(self):
        adjacency = torch.eye(6).roll(3, 0).to_sparse()
        scale = torch.ones(6, 1)
        return (adjacency, scale, scale, 1), (adjacency, scale, scale, 2)

    def getSocialGraph1(self):
        return torch.eye(3).to_sparse()

    getSocialGraph2 = getSocialGraph1


def rotate(indices):
    indices[:] = indices[1:] + indices[:1]


class ContrastiveAlignmentTests(unittest.TestCase):
    def test_stage_two_scores_and_targets(self):
        with torch.random.fork_rng(devices=[]), patch('model.np.random.shuffle', rotate):
            for layers in (1, 2, 3, 4):
                for mode in (None, 'legacy', 'aligned'):
                    with self.subTest(layers=layers, mode=mode):
                        torch.random.default_generator.manual_seed(17)
                        self.check_alignment(layers, mode)

    def check_alignment(self, layers, mode):
        config = dict(layer=layers, latent_dim_rec=4, stage2_start_epoch=1)
        if mode is not None:
            config['contrastive_label_mode'] = mode
        model = CLDS(config, TinyGraph())
        calls = []
        model.f_k.register_forward_hook(lambda _, args, out: calls.append((*args, out)))
        ids = torch.arange(3)
        with patch.object(F, 'binary_cross_entropy_with_logits',
                          wraps=F.binary_cross_entropy_with_logits) as bce:
            rank, reg, attr, contrast, tag = model.bpr_loss(ids, ids, ids.roll(1), epoch=1)
        self.assertEqual(tag, 1)
        self.assertEqual(len(calls), 4 * layers)
        bce.assert_called_once()
        logits, targets = bce.call_args.args[:2]

        # Identity social edges let us reconstruct each direction and corruption independently.
        with torch.no_grad():
            real = [torch.tanh(model.social_c(e.weight))
                    for e in (model.embedding_user1, model.embedding_user2)]
            shuffled = [x.roll(-1, 0) for x in real]
            for layer in range(layers):
                if layer:
                    shuffled = [torch.tanh(model.social_c(x)) for x in shuffled]
                for direction in (0, 1):
                    summary = real[direction].mean(0).expand_as(real[direction])
                    for offset, views in ((0, real), (2, shuffled)):
                        features, context, _ = calls[4 * layer + offset + direction]
                        torch.testing.assert_close(features, views[1 - direction])
                        torch.testing.assert_close(context, summary)

        # Read the hook outputs in flattened source order, without using the model's stack/view.
        expected = torch.stack([
            calls[4 * layer + offset + direction][2][user, 0]
            for direction in (0, 1) for user in range(3)
            for offset in (0, 2) for layer in range(layers)
        ]).unsqueeze(0)
        labels = torch.tensor([[1.] * layers + [0.] * layers]).repeat(1, 6)
        if mode != 'aligned':
            labels = torch.tensor([[1.] * (6 * layers) + [0.] * (6 * layers)])
        self.assertTrue(torch.equal(logits, expected))
        self.assertTrue(torch.equal(targets, labels))
        self.assertTrue(torch.equal(contrast, F.binary_cross_entropy_with_logits(expected, labels)))
        self.assertTrue(torch.isfinite(torch.stack([rank, reg, attr, contrast])).all())
        (rank + .0001 * reg + 9 * attr + contrast).backward()
        self.assertIsNotNone(model.f_k.weight.grad)
        self.assertGreater(model.f_k.weight.grad.abs().sum().item(), 0)
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
