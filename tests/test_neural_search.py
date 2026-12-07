from itertools import count
import threading
import unittest
from unittest.mock import patch

import numpy as np

import engine
from env import RENJU


class Predictor:
    def __init__(self, policy=None, value=None):
        self.policy = policy
        self.value = value
        self.calls = []

    def predict(self, board, player, legal_mask, last_move):
        self.calls.append((board.copy(), player, legal_mask.copy(), last_move))
        policy = legal_mask.astype(float) if self.policy is None else self.policy(board)
        value = 0 if self.value is None else self.value(board, player)
        return policy, ((1, 0, 0) if value > 0 else (0, 0, 1) if value < 0 else (0, 1, 0))


def prior(*moves):
    weights = np.zeros(225)
    for x, y in moves:
        weights[x * 15 + y] = 1
    return weights


class NeuralSearchTests(unittest.TestCase):
    def setUp(self):
        self.board = np.zeros((15, 15), dtype=np.int8)

    def search(self, model, **settings):
        return engine.get_neural_analysis(self.board, 1, model, time_limit=None, **settings)

    def test_mover_perspective_changes_sign_at_each_parent(self):
        def value(board, player):
            return player * (int(board[7, 7] == 1) - int(board[7, 8] == 1))

        model = Predictor(policy=lambda board: prior((7, 7), (7, 8)) if not board.any()
                          else (board == 0).reshape(-1).astype(float), value=value)
        stats = {}
        results = self.search(model, simulations=32, stats=stats, use_tactics=False)
        self.assertEqual(results[0]['move'], (7, 7))
        self.assertGreater(results[0]['value'], 0.8)
        self.assertGreater(results[0]['visits'], 16)
        self.assertEqual(stats['completed_simulations'], 32)
        self.assertAlmostEqual(stats['policy'].sum(), 1)
        self.assertEqual((model.calls[1][1], model.calls[1][3]), (-1, (7, 7)))
        self.assertFalse(self.board.any())

    def test_immediate_win_and_mandatory_block_override_prior(self):
        model = Predictor(policy=lambda _: prior((0, 0)))
        self.board[7, 5:9] = 1
        self.board[7, 4] = -1
        won = self.search(model, simulations=5)
        self.assertEqual((won[0]['move'], won[0]['tactic']), ((7, 9), 'win_now'))
        self.assertEqual(model.calls, [])
        self.board *= -1
        stats = {}
        blocked = self.search(model, simulations=5, stats=stats)
        self.assertEqual((blocked[0]['move'], blocked[0]['tactic']), ((7, 9), 'mandatory_block'))
        self.assertEqual(stats['policy'][7 * 15 + 9], 1)

    def test_exact_terminal_leaf_is_backed_up_without_inference(self):
        model = Predictor(policy=lambda _: prior((7, 9)))
        self.board[7, 5:9] = 1
        self.board[7, 4] = -1
        results = self.search(model, simulations=1, use_tactics=False)
        self.assertEqual(results[0]['move'], (7, 9))
        self.assertEqual(results[0]['value'], 1)
        self.assertEqual(len(model.calls), 1)

    def test_renju_mask_excludes_forbidden_stone_even_if_model_prefers_it(self):
        for cell in ((7, 6), (7, 8), (6, 7), (8, 7)):
            self.board[cell] = 1
        model = Predictor(policy=lambda _: prior((7, 7), (10, 10)))
        stats = {}
        results = self.search(model, simulations=1, rules=RENJU, stats=stats)
        self.assertFalse(model.calls[0][2][7 * 15 + 7])
        self.assertEqual(stats['policy'][7 * 15 + 7], 0)
        self.assertEqual(results[0]['move'], (10, 10))

    def test_deadline_and_mid_forward_cancellation_report_completed_work(self):
        model = Predictor()
        stats = {}
        result = engine.get_neural_analysis(self.board, 1, model, time_limit=0, simulations=7, stats=stats)
        self.assertEqual(len(model.calls), 0)
        self.assertTrue(result)
        self.assertEqual(stats['completed_simulations'], 0)
        self.assertEqual(result[0]['source'], 'neural_timeout_fallback')

        cancelled = threading.Event()

        class CancelAfterCompletedRollout(Predictor):
            def predict(self, *args):
                result = super().predict(*args)
                if len(self.calls) == 3:
                    cancelled.set()
                return result

        stats = {}
        result = self.search(CancelAfterCompletedRollout(), cancel_event=cancelled, simulations=7, stats=stats)
        self.assertEqual(result, [])
        self.assertEqual(stats['completed_simulations'], 1)
        self.assertTrue(stats['cancelled'])

    def test_batch_expands_distinct_leaves_and_counts_each_rollout(self):
        class BatchPredictor(Predictor):
            def __init__(self):
                super().__init__()
                self.batches = []

            def predict_batch(self, boards, players, legal_masks, last_moves):
                self.batches.append(tuple(board.tobytes() for board in boards))
                self_test.assertEqual(boards.shape[1:], (15, 15))
                self_test.assertGreaterEqual(len(boards), 2)
                self_test.assertEqual(len(boards), len(set(self.batches[-1])))
                self_test.assertEqual(last_moves.shape, (len(boards), 2))
                return legal_masks.astype(float), np.repeat([[0., 1., 0.]], len(boards), axis=0)

        self_test = self
        model = BatchPredictor()
        stats = {}
        results = self.search(model, simulations=11, batch_size=4, use_tactics=False, stats=stats)
        self.assertTrue(results)
        self.assertEqual(stats['completed_simulations'], 11)
        self.assertEqual(stats['forward_calls'], len(model.batches) + len(model.calls))
        self.assertEqual(stats['predicted_positions'], 12)
        self.assertLess(stats['forward_calls'], stats['predicted_positions'])
        self.assertEqual([len(batch) for batch in model.batches], [4, 4, 3])

    def test_depth_limit_uses_the_horizon_value_without_traversing_further(self):
        def first_free(board):
            weights = np.zeros(board.size)
            weights[np.flatnonzero(board.ravel() == 0)[0]] = 1
            return weights

        predictor = Predictor(policy=first_free, value=lambda board, player: -1 if board.any() else 0)
        stats = {}
        results = self.search(predictor, simulations=12, max_tree_depth=1, use_tactics=False, stats=stats)
        self.assertEqual((stats['depth'], stats['max_tree_depth'], stats['completed_simulations']), (1, 1, 12))
        self.assertEqual((results[0]['move'], results[0]['value']), ((0, 0), 1.0))
        self.assertEqual(results[0]['pv'], [(0, 0)])
        # The fixed policy always selects (0, 0). Its exact horizon is one stone after the root.
        self.assertEqual([np.count_nonzero(call[0]) for call in predictor.calls], [0, 1])
        deeper = self.search(Predictor(policy=first_free), simulations=12, max_tree_depth=3, use_tactics=False)
        # In this deterministic full-width policy, each visited continuation places the first empty point.
        self.assertEqual(deeper[0]['pv'], [(0, 0), (0, 1), (0, 2)])
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            self.search(predictor, max_tree_depth=0)

    def test_live_search_reports_partial_visits_before_final_result(self):
        ticks = count(step=0.05)
        updates = []
        with patch.object(engine.time, 'perf_counter', side_effect=lambda: next(ticks)):
            self.search(Predictor(), simulations=12, max_tree_depth=2, use_tactics=False,
                        progress_callback=lambda rows, depth, target, focus, done:
                        updates.append((rows[0]['simulations'], depth, target, done)))
        self.assertGreater(len(updates), 1)
        for visits, depth, target, done in updates[:-1]:
            self.assertGreater(visits, 0)
            self.assertLess(visits, 12)
            self.assertLessEqual(depth, target)
            self.assertFalse(done)
        self.assertEqual(updates[-1], (12, 1, 2, True))

    def test_seeded_root_noise_stays_on_legal_moves(self):
        self.board[7, 7] = -1
        legal_index = 7 * 15 + 8
        policies = []
        for seed in (42, 42, 43):
            stats = {}
            self.search(Predictor(policy=lambda _: prior((7, 8))), simulations=0, stats=stats,
                        root_rng=np.random.default_rng(seed), root_noise_fraction=0.25)
            policies.append(stats['policy'])
        self.assertEqual(policies[0][7 * 15 + 7], 0)
        self.assertGreater(policies[0][legal_index], 0.75)
        self.assertAlmostEqual(policies[0].sum(), 1)
        np.testing.assert_array_equal(policies[0], policies[1])
        self.assertFalse(np.array_equal(policies[0], policies[2]))
