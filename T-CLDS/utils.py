"""Training helpers that preserve the reference CLDS BPR objective."""

import random

import numpy as np
import torch
from torch import optim


class BPRLoss:
    def __init__(self, recmodel, config):
        self.model = recmodel
        self.weight_decay = config["decay"]
        self.opt = optim.Adam(recmodel.parameters(), lr=config["lr"])
        self.components = []
        self.scores = None

    def epoch_diagnostics(self):
        if not self.components:
            return {}
        means = torch.stack(self.components).mean(0).tolist()
        self.components.clear()
        result = dict(zip(('bpr', 'regularization', 'attribute', 'contrastive'), means))
        if self.scores is not None:
            stats = {}
            for direction, block in enumerate(self.scores.cpu().numpy(), start=1):
                for index, name in enumerate(('real', 'shuffled')):
                    values = block[:, index, :].ravel()
                    stats[f'd{direction}_{name}'] = dict(zip(
                        ('mean', 'std', 'p05', 'p50', 'p95'),
                        map(float, [values.mean(), values.std(), *np.percentile(values, [5, 50, 95])])))
            result['first_batch_logits'] = stats
            self.scores = None
        return result

    def stageOne(self, users, pos, neg, epoch):
        loss, reg_loss, attr_loss, lbl_loss, tag = self.model.bpr_loss(users, pos, neg, epoch)
        total = loss + reg_loss * self.weight_decay + attr_loss * 9
        if tag == 1:
            total = total + lbl_loss
        if getattr(self.model, 'contrastive_label_mode', 'legacy') == 'aligned':
            if tag and not self.components:
                self.scores = self.model.score_rows
            self.components.append(torch.stack((loss.detach(), reg_loss.detach(), attr_loss.detach(),
                                                lbl_loss.detach() if tag else loss.new_zeros(()))))
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        self.opt.step()
        return total.detach().item()


def UniformSample_original(users, dataset):
    """Keep the source sampler: random users, train positives, unseen-by-train negatives."""
    samples = []
    candidates = dataset.sampling_items
    for user in np.random.randint(0, dataset.n_users, dataset.trainDataSize):
        positives = dataset.allPos[int(user)]
        if not len(positives) or len(positives) == len(candidates):
            continue
        positem = int(np.random.choice(positives))
        while True:
            negitem = int(np.random.choice(candidates))
            pos_idx = np.searchsorted(positives, negitem)
            if pos_idx == len(positives) or positives[pos_idx] != negitem:
                break
        samples.append((int(user), positem, negitem))
    return np.asarray(samples, dtype=np.int64).reshape(-1, 3), [0., 0., 0.]


def minibatch(*tensors, batch_size):
    for start in range(0, len(tensors[0]), batch_size):
        yield tuple(tensor[start:start + batch_size] for tensor in tensors)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
