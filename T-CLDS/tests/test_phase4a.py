import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy.sparse import bmat, csr_matrix

import Procedure
import evaluate_checkpoint
import train
import utils
from dataloader import (
    SocialGraphDataset,
    _event_decay_weights,
    _interaction_degrees,
)
from model import CLDS


class Phase4ATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "ciao-temporal-85-5-10"
        self.data.mkdir()
        self.max_timestamp = 1_250_000_000
        self.half_life = 30
        self.half_seconds = self.half_life * 86400
        self._write_csv("train.csv", [
            (0, 0, self.max_timestamp),
            (0, 1, self.max_timestamp - self.half_seconds),
            (0, 1, self.max_timestamp - self.half_seconds),
            (1, 2, self.max_timestamp - 2 * self.half_seconds),
        ])
        self._write_csv("validation.csv", [
            (0, 2, self.max_timestamp + 100_000),
            (1, 0, self.max_timestamp + 200_000),
        ])
        self._write_csv("test.csv", [
            (0, 2, self.max_timestamp + 300_000),
            (1, 0, self.max_timestamp + 400_000),
        ])
        self._write_csv("trust.txt", [(0, 1)], columns=("user", "friend"))

    def tearDown(self):
        self.temp.cleanup()

    def _write_csv(self, name, rows, columns=("user", "item", "timestamp")):
        with (self.data / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows)

    def _dataset(self, mode="none", half_life=None, data=None, cache="cache"):
        return SocialGraphDataset(
            data or self.data,
            cache_root=self.root / cache,
            interaction_weight_mode=mode,
            interaction_half_life_days=half_life,
        )

    def test_decay_values_are_finite_monotone_and_event_multiplicity_is_summed(self):
        timestamps = np.asarray([
            self.max_timestamp,
            self.max_timestamp - self.half_seconds,
            self.max_timestamp - 2 * self.half_seconds,
            self.max_timestamp - 10 * self.half_seconds,
        ])
        weights = _event_decay_weights(timestamps, self.half_life)
        np.testing.assert_allclose(weights[:3], [1.0, 0.5, 0.25])
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights >= 0).all())
        self.assertTrue((np.diff(weights) < 0).all())

        dataset = self._dataset("single_decay", self.half_life)
        weighted = dataset._interaction_user_item_matrix()
        self.assertAlmostEqual(float(weighted[0, 0]), 1.0)
        self.assertAlmostEqual(float(weighted[0, 1]), 1.0)  # two half-weight events
        self.assertAlmostEqual(float(weighted[1, 2]), 0.25)
        self.assertEqual(dataset.allPos[0].tolist(), [0, 1])
        self.assertEqual(dataset.candidate_items.tolist(), [0, 1, 2])

    def test_weights_use_training_timestamps_only(self):
        original = self._dataset("single_decay", 180)
        original_adj = original._load_or_build_interaction_graphs().toarray()
        altered = self.root / "heldout-times-changed"
        altered.mkdir()
        for name in ("train.csv", "trust.txt"):
            (altered / name).write_bytes((self.data / name).read_bytes())
        for name in ("validation.csv", "test.csv"):
            with (self.data / name).open(encoding="utf-8") as source:
                rows = list(csv.reader(source))
            rows[1][2] = str(self.max_timestamp + 9_000_000_000)
            rows[2][2] = str(self.max_timestamp + 10_000_000_000)
            with (altered / name).open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerows(rows)
        changed = self._dataset("single_decay", 180, data=altered, cache="other-cache")
        np.testing.assert_allclose(
            changed._load_or_build_interaction_graphs().toarray(), original_adj
        )

    def test_none_and_infinite_half_life_reproduce_original_adjacency(self):
        baseline = self._dataset()
        decay_inf = self._dataset("single_decay", "inf")
        decay_30 = self._dataset("single_decay", 30)
        decay_180 = self._dataset("single_decay", 180)
        self.assertEqual(len({baseline._cache_dir(), decay_inf._cache_dir(),
                              decay_30._cache_dir(), decay_180._cache_dir()}), 4)
        expected_r = baseline.UserItemNet
        np.testing.assert_array_equal(
            decay_inf._interaction_user_item_matrix().toarray(), expected_r.toarray()
        )
        expected_adj = bmat([[None, expected_r], [expected_r.T, None]], format="csr").toarray()
        np.testing.assert_array_equal(
            baseline._load_or_build_interaction_graphs().toarray(), expected_adj
        )
        np.testing.assert_array_equal(
            decay_inf._load_or_build_interaction_graphs().toarray(), expected_adj
        )
        self.assertNotEqual(baseline._cache_dir(), decay_inf._cache_dir())

    def test_weighted_factored_propagation_matches_explicit_weighted_operator(self):
        dataset = self._dataset("single_decay", self.half_life)
        adjacency = dataset._load_or_build_interaction_graphs()
        d1, d2 = _interaction_degrees(adjacency)
        embeddings = np.random.default_rng(2020).normal(
            size=(adjacency.shape[0], 5)
        ).astype(np.float32)
        first, second = dataset.getInteractionGraph()
        factored_first = CLDS._propagate_interaction(
            None, first, torch.from_numpy(embeddings)
        ).numpy()
        expected_first = d1[:, None] * (adjacency @ (d1[:, None] * embeddings))
        np.testing.assert_allclose(factored_first, expected_first, rtol=1e-5, atol=1e-6)

        factored_second = CLDS._propagate_interaction(
            None, second, torch.from_numpy(embeddings)
        ).numpy()
        expected_second = d1[:, None] * (
            adjacency @ (adjacency @ (d2[:, None] * embeddings))
        )
        np.testing.assert_allclose(factored_second, expected_second, rtol=1e-5, atol=1e-6)

    def test_social_graph_and_sampling_support_do_not_change(self):
        baseline = self._dataset()
        decay = self._dataset("single_decay", 180, cache="decay-cache")
        self.assertEqual(baseline.allPos[0].tolist(), decay.allPos[0].tolist())
        self.assertEqual(baseline.training_items.tolist(), decay.training_items.tolist())
        for left, right in zip(
            (baseline.getSocialGraph1(), baseline.getSocialGraph2()),
            (decay.getSocialGraph1(), decay.getSocialGraph2()),
        ):
            torch.testing.assert_close(left.to_dense(), right.to_dense())

    def test_both_clds_stages_have_finite_losses_and_gradients(self):
        dataset = self._dataset("single_decay", 180)
        model_config = {"latent_dim_rec": 4, "layer": 1, "stage2_start_epoch": 2000}
        model = CLDS(model_config, dataset)
        optimizer = utils.BPRLoss(model, {"lr": 0.001, "decay": 1e-4}).opt
        for epoch, expected_tag in ((0, 0), (2000, 1)):
            optimizer.zero_grad(set_to_none=True)
            bpr, reg, attr, contrastive, tag = model.bpr_loss(
                torch.tensor([0, 1]), torch.tensor([0, 2]), torch.tensor([2, 0]), epoch
            )
            total = bpr + 1e-4 * reg + 9 * attr + (contrastive if tag else 0)
            total.backward()
            self.assertEqual(tag, expected_tag)
            self.assertTrue(all(torch.isfinite(term).all() for term in (bpr, reg, attr, total)))
            grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))

    def test_fast_experiments_match_except_for_interaction_weighting(self):
        config_dir = Path(__file__).resolve().parents[1] / "configs"
        names = ("fast_clds_chrono85.json", "fast_tclds_s1.json",
                 "fast_tclds_s2.json", "fast_tclds_s3.json")
        configs = [json.loads((config_dir / name).read_text(encoding="utf-8")) for name in names]
        comparable = lambda config: {key: value for key, value in config.items()
                                     if key not in ("interaction_weight_mode", "interaction_half_life_days")}
        for config in configs[1:]:
            self.assertEqual(comparable(config), comparable(configs[0]))
        self.assertEqual([config["recdim"] for config in configs], [64] * 4)
        self.assertEqual([config["interaction_half_life_days"] for config in configs],
                         [None, 365, 730, 1460])

    def test_aligned_diagnostics_preserve_training_and_selection(self):
        configs = Path(train.__file__).parent / 'configs'
        for original, aligned in [('fast_clds_chrono85', 'fast_clds_e'), ('fast_tclds_s1', 'fast_tclds_e')]:
            path = configs / (aligned + '.json')
            prior = json.loads((configs / (original + '.json')).read_text())
            self.assertEqual(json.loads(path.read_text()), {**prior, 'contrastive_label_mode': 'aligned'})
            args = ['--config', str(path), '--data-dir', str(self.data), '--cache-root', str(self.root / 'cache'),
                    '--device', 'cpu', '--epochs', '3', '--stage2-start-epoch', '2', '--min-finetune-epochs', '1',
                    '--eval-interval', '1', '--recdim', '4', '--batch-size', '2']
            with self.assertRaisesRegex(ValueError, 'fresh'):
                train.main(args + ['--output-dir', str(self.root), '--resume', 'old.pt'])
            runs = []
            for enabled in (True, False):
                out = self.root / aligned / str(enabled)
                guard = contextlib.nullcontext() if enabled else patch.object(train, 'pretrain_validation', return_value=None)
                with guard, contextlib.redirect_stdout(io.StringIO()):
                    train.main(args + ['--output-dir', str(out)])
                folder = next(out.rglob('last_checkpoint.pt')).parent
                self.assertIn('aligned', folder.parts)
                rows = [json.loads(line) for line in (folder / 'training.jsonl').read_text().splitlines()]
                if enabled:
                    self.assertTrue(all(r['pretrain_validation']['split'] == 'validation' for r in rows[:2]))
                self.assertEqual([r['epoch'] for r in rows if 'validation' in r], [2, 3])
                for r in rows:
                    c = r['components']
                    self.assertAlmostEqual(r['loss'], c['bpr'] + 9*c['attribute'] + .0001*c['regularization'] + c['contrastive'], places=5)
                    if r['stage'] == 2:
                        self.assertEqual(set(c['first_batch_logits']), {'d1_real','d2_real','d1_shuffled','d2_shuffled'})
                    else:
                        self.assertEqual(c['contrastive'], 0)
                self.assertEqual(json.loads((folder / 'results.json').read_text())['test_evaluation'], 'deferred')
                runs.append(torch.load(folder / 'last_checkpoint.pt', map_location='cpu', weights_only=False))
            a, b = runs
            self.assertEqual((a['best_epoch'], a['stale_evaluations']), (b['best_epoch'], b['stale_evaluations']))
            self.assertGreaterEqual(a['best_epoch'], 2)
            for key, tensor in a['model'].items():
                self.assertTrue(torch.equal(tensor, b['model'][key]), key)
            self.assertTrue(torch.equal(a['rng']['torch_cpu'], b['rng']['torch_cpu']))
            self.assertEqual(a['rng']['python'], b['rng']['python'])
            np.testing.assert_equal(a['rng']['numpy'], b['rng']['numpy'])

    def test_fast_early_stopping_waits_for_minimum_finetuning(self):
        config = {"stage2_start_epoch": 200, "min_finetune_epochs": 100, "patience": 10}
        self.assertFalse(train.should_stop_for_patience(config, 298, 10, True))
        self.assertFalse(train.should_stop_for_patience(config, 299, 9, True))
        self.assertTrue(train.should_stop_for_patience(config, 299, 10, True))

    def test_manual_ranking_metrics_mask_train_items_and_use_requested_split(self):
        class Dataset:
            candidate_items = np.asarray([0, 1, 2, 3])
            m_items = 4
            allPos = [np.asarray([0]), np.asarray([1])]
            validationDict = {0: [1, 2], 1: [3]}
            testDict = {0: [3], 1: [0]}

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.scores = torch.tensor([[10., 9., 8., 7.], [10., 9., 8., 7.]])

            def computer(self, epoch):
                return None

            def getUsersRating(self, users):
                return self.scores[users] + self.anchor * 0

        dataset, model = Dataset(), Model()
        validation = Procedure.evaluate(dataset, model, "validation", ks=(1, 2))
        self.assertEqual(validation["users"], 2)
        np.testing.assert_allclose(validation["precision"], [0.5, 0.5])
        np.testing.assert_allclose(validation["recall"], [0.25, 0.5])
        np.testing.assert_allclose(validation["ndcg"], [0.5, 0.5])
        test = Procedure.evaluate(dataset, model, "test", ks=(1, 2))
        self.assertEqual(test["users"], 2)
        self.assertNotEqual(validation["recall"], test["recall"])
        self.assertEqual(train.validation_selection_score(validation), 0.5)
        self.assertEqual(train.validation_selection_score({"users": 0, "ndcg": []}), float("-inf"))

    def test_resume_matches_uninterrupted_run_and_defers_test_until_selected(self):
        config = {
            "mode": "chrono", "epochs": 2, "batch_size": 4, "eval_batch_size": 100,
            "recdim": 4, "layers": 1, "lr": 0.001, "decay": 0.0001,
            "seed": 2020, "device": "cpu", "eval_interval": 1,
            "checkpoint_interval": 1, "patience": 0, "stage2_start_epoch": 1,
            "training_profile": "fast", "min_finetune_epochs": 1,
            "interaction_weight_mode": "single_decay",
            "interaction_half_life_days": 30, "test_evaluation": False,
        }
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        resumed_root, continuous_root = self.root / "resumed", self.root / "continuous"
        common = [
            "--config", str(config_path), "--data-dir", str(self.data),
            "--cache-root", str(self.root / "resume-cache"),
            "--device", "cpu",
        ]
        real_evaluate = Procedure.evaluate

        def no_test_during_tuning(dataset, model, split="validation", **kwargs):
            if split == "test":
                raise AssertionError("test evaluation occurred during half-life selection")
            return real_evaluate(dataset, model, split, **kwargs)

        with patch("train.Procedure.evaluate", side_effect=no_test_during_tuning):
            with contextlib.redirect_stdout(io.StringIO()):
                train.main(common + ["--output-dir", str(resumed_root), "--stop-after-epoch", "0"])
                run_dir = next(resumed_root.rglob("last_checkpoint.pt")).parent
                train.main(common + [
                    "--output-dir", str(resumed_root),
                    "--resume", str(run_dir / "last_checkpoint.pt"),
                    "--best-checkpoint", str(run_dir / "best_validation.pt"),
                ])
                train.main(common + ["--output-dir", str(continuous_root)])

        resumed_dir = next(resumed_root.rglob("last_checkpoint.pt")).parent
        continuous_dir = next(continuous_root.rglob("last_checkpoint.pt")).parent
        resumed_state = torch.load(resumed_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
        continuous_state = torch.load(continuous_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
        for name, value in resumed_state["model"].items():
            torch.testing.assert_close(value, continuous_state["model"][name], rtol=0, atol=0)
        self.assertIsNone(json.loads((resumed_dir / "results.json").read_text())["test"])
        curve = list(csv.DictReader(io.StringIO((resumed_dir / "validation_curve.csv").read_text())))
        self.assertEqual([int(row["epoch"]) for row in curve], [1, 2])

        test_output = self.root / "final-test.json"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_checkpoint.main([
                "--config", str(config_path), "--data-dir", str(self.data),
                "--cache-root", str(self.root / "resume-cache"),
                "--checkpoint", str(resumed_dir / "best_validation.pt"),
                "--output", str(test_output), "--device", "cpu",
            ])
        result = json.loads(test_output.read_text(encoding="utf-8"))
        self.assertEqual(result["selection_rule"], "validation_ndcg_at_10")
        self.assertEqual(result["test"]["split"], "test")


if __name__ == "__main__":
    unittest.main()
