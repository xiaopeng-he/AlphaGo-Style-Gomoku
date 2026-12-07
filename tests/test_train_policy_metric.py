import importlib.util
import json
import os
import unittest

import numpy as np

from train import _epoch


OLD = 'policy_top1_target_argmax_accuracy'
ANY_MAX = 'policy_top1_any_target_max_accuracy'


def evaluate_logits(policy, targets, legal, sizes, *, training=False, wdl=None, outcomes=None):
    import torch

    class FixedOutputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.zeros(()))
            self.policy = torch.from_numpy(policy)
            self.wdl = torch.zeros((len(policy), 3)) if wdl is None else torch.from_numpy(wdl)
            self.cursor = 0

        def forward(self, inputs):
            end = self.cursor + len(inputs)
            batch = slice(self.cursor, end)
            self.cursor = end
            return self.policy[batch] + self.offset, self.wdl[batch] + self.offset

    class NoRotation:
        def integers(self, _):
            return 0

    batches = []
    offset = 0
    if outcomes is None:
        outcomes = np.zeros(len(policy), dtype=np.int64)
    for size in sizes:
        indices = slice(offset, offset + size)
        batches.append({'boards': np.zeros((size, 15, 15), dtype=np.int8), 'players': np.ones(size, dtype=np.int8),
                        'legal_masks': legal[indices], 'last_moves': np.full((size, 2), -1, dtype=np.int8),
                        'policies': targets[indices], 'outcomes': outcomes[indices]})
        offset += size
    model = FixedOutputs()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0) if training else None
    return _epoch(torch, model, optimizer, batches, torch.device('cpu'), NoRotation(), peak=0.0)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
class PolicyMetricTests(unittest.TestCase):
    def test_equal_maxima_unique_and_wrong_choices_in_training_and_validation(self):
        targets = np.zeros((3, 225), dtype=np.float32)
        targets[:, :3] = [[0.5, 0.5, 0.0], [0.0, 0.75, 0.25], [0.0, 0.75, 0.25]]
        legal = np.zeros_like(targets, dtype=bool)
        legal[:, :3] = True
        logits = np.zeros_like(targets)
        logits[np.arange(3), [1, 1, 2]] = 2.0
        logits[:, 9] = 100.0  # A high illegal logit must never be scored as the prediction.
        for training in (False, True):
            with self.subTest(training=training):
                whole, updates = evaluate_logits(logits, targets, legal, [2, 1], training=training)
                single, _ = evaluate_logits(logits, targets, legal, [3], training=training)
                self.assertEqual(whole['positions'], 3)
                self.assertEqual(updates, 2 if training else 0)
                self.assertEqual(whole[OLD], 1/3)
                self.assertEqual(whole[ANY_MAX], 2/3)
                self.assertEqual(whole[OLD], single[OLD])
                self.assertEqual(whole[ANY_MAX], single[ANY_MAX])

    @unittest.skipUnless(os.environ.get('GOMOKU_FROZEN_POLICY_FIXTURE'), 'optional sealed Ultra predictions')
    def test_sealed_ultra_predictions_match_independent_reference(self):
        with np.load(os.environ['GOMOKU_FROZEN_POLICY_FIXTURE'], allow_pickle=False) as archive:
            variant = archive['variants'].tolist().index('full')
            policy = archive['policies'][variant]
            wdl = archive['wdl'][variant]
            targets = archive['teacher_policy']
            legal = archive['legal_masks']
            outcomes = archive['outcomes']
        self.assertEqual(len(policy), 288)
        logits = np.log(np.maximum(policy, 1e-30)).astype(np.float32)
        top = np.where(legal, policy, -np.inf).argmax(1)
        np.testing.assert_array_equal(np.where(legal, logits, -np.inf).argmax(1), top)
        maxima = targets.max(1)
        old_count = int(np.count_nonzero(top == targets.argmax(1)))
        any_max_count = int(np.count_nonzero(targets[np.arange(len(top)), top] == maxima))
        tie_count = int(np.count_nonzero((targets == maxima[:, None]).sum(1) > 1))
        stats, _ = evaluate_logits(logits, targets, legal, [64, 64, 64, 64, 32],
                                   wdl=np.log(np.maximum(wdl, 1e-30)).astype(np.float32), outcomes=outcomes)
        self.assertEqual(stats['positions'], len(top))
        self.assertEqual(stats[OLD], old_count / len(top))
        self.assertEqual(stats[ANY_MAX], any_max_count / len(top))
        self.assertEqual(stats['wdl_accuracy'], np.count_nonzero(wdl.argmax(1) == outcomes) / len(top))
        print(json.dumps({'frozen_positions': len(top), 'target_max_ties': tie_count,
                          'legacy_hits': old_count, 'any_max_hits': any_max_count,
                          'legacy_accuracy': stats[OLD], 'any_max_accuracy': stats[ANY_MAX]}), flush=True)


if __name__ == '__main__':
    unittest.main()
