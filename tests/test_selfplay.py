import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from env import FREESTYLE, RENJU, GomokuEnv


class OpeningAndMaskTests(unittest.TestCase):
    def test_shared_puct_inference_routes_each_game_and_propagates_model_errors(self):
        from concurrent.futures import ThreadPoolExecutor
        from selfplay import _SharedInference

        class Predictor:
            def predict_batch(self, boards, players, masks, last_moves):
                if np.any(players == 0):
                    raise ValueError('invalid player')
                return boards.reshape(-1, 225), np.repeat(players[:, None], 3, axis=1)

        mask = np.ones(225, dtype=bool)
        with _SharedInference(Predictor(), 4) as shared, ThreadPoolExecutor(4) as callers:
            jobs = [callers.submit(shared.predict, np.full((15, 15), i), (-1) ** i, mask)
                    for i in range(8)]
            for i, job in enumerate(jobs):
                policy, wdl = job.result(timeout=3)
                np.testing.assert_array_equal(policy, np.full(225, i))
                np.testing.assert_array_equal(wdl, np.full(3, (-1) ** i))
            with self.assertRaisesRegex(ValueError, 'invalid player'):
                callers.submit(shared.predict, np.zeros((15, 15)), 0, mask).result(timeout=3)
        self.assertEqual(shared.stats['positions'], 8)

    def test_classical_training_never_softens_a_fail_low_bound_into_a_policy(self):
        from unittest.mock import patch
        from engine import get_alphago_analysis_live
        from selfplay import _teacher_policy, SearchSettings, legal_mask

        game = GomokuEnv(rules=FREESTYLE)
        for move in ((7, 7), (7, 8), (8, 7), (6, 7)):
            self.assertTrue(game.apply_action({'kind': 'move', 'move': move}))
        settings = SearchSettings(FREESTYLE, depth=2, seconds=0)
        mask = legal_mask(game.board, game.current_player, game.rules)
        rows = get_alphago_analysis_live(game.board, 2, game.current_player, full_root_scores=True,
                                         rules=game.rules, time_limit=None)
        self.assertGreater(len(rows), 1)
        self.assertTrue(all(r['depth'] == 2 and r['bound'] == 'exact' for r in rows))
        rng = np.random.default_rng(17)
        policy = _teacher_policy(game, mask, settings, None, rng, collect_targets=True)
        expected = np.asarray([r['score'] for r in rows], dtype=float)
        expected = np.exp((expected - expected.max()) / 5000)
        np.testing.assert_allclose([policy[x*15+y] for x, y in (r['move'] for r in rows)],
                                   expected / expected.sum())
        with patch('selfplay.get_alphago_analysis_live', return_value=[dict(rows[0], bound='upper')]):
            with self.assertRaisesRegex(RuntimeError, 'bound'):
                _teacher_policy(game, mask, settings, None, rng, collect_targets=True)

    def test_historical_generation_swaps_models_by_absolute_game_id(self):
        from unittest.mock import patch
        from selfplay import _generate_game, SearchSettings

        settings = SearchSettings(RENJU)
        with patch('selfplay._play_game') as play:
            for index in (23, 24):
                _generate_game(settings, 71, index, ('primary', 'previous'))
        self.assertEqual(play.call_args_list[0].args, (settings, 71, 23, {-1:'primary', 1:'previous'}))
        self.assertEqual(play.call_args_list[1].args, (settings, 71, 24, {1:'primary', -1:'previous'}))

    def test_seeded_renju_opening_exercises_each_branch(self):
        from selfplay import play_renju_opening

        choices = set()
        for rate, offer_expected in ((0.0, False), (1.0, True)):
            with self.subTest(rate=rate):
                game = GomokuEnv(rules=RENJU)
                play_renju_opening(game, np.random.default_rng(93), rate)
                self.assertFalse(game.opening)
                self.assertEqual((game.phase, game.current_player, len(game.history_log)), ('place', 1, 6))
                self.assertEqual([entry['player'] for entry in game.history_log], [1, -1] * 3)
                choices.update(event['swap'] for event in game.actions if event['kind'] == 'swap')
                self.assertEqual(any(event['kind'] == 'offer' for event in game.actions), offer_expected)
                replay = GomokuEnv(rules=RENJU)
                for event in game.actions:
                    self.assertTrue(replay.apply_action(event))
                np.testing.assert_array_equal(replay.board, game.board)
        self.assertEqual(choices, {False, True})

    def test_mask_excludes_occupied_points_and_black_forbidden_intersections(self):
        from selfplay import legal_mask

        board = np.zeros((15, 15), dtype=np.int8)
        for point in ((7, 6), (7, 8), (6, 7), (8, 7)):
            board[point] = 1
        point = 7 * 15 + 7
        self.assertFalse(legal_mask(board, 1, RENJU)[point])
        self.assertTrue(legal_mask(board, -1, RENJU)[point])
        self.assertTrue(legal_mask(board, 1, FREESTYLE)[point])
        self.assertFalse(legal_mask(board, 1, FREESTYLE)[7 * 15 + 6])


class ShardTests(unittest.TestCase):
    def test_generation_writes_trainable_game_and_skips_exact_resume(self):
        from selfplay import SearchSettings, generate_shards
        from train import load_shard
        from training_audit import sample_training_records

        settings = SearchSettings(rules=FREESTYLE, depth=1, seconds=0.0001)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            events = list(generate_shards(output, settings, games=1, start_game=24, seed=7))
            self.assertEqual(events[0]['status'], 'written')
            shard = Path(events[0]['path'])
            stamp = shard.stat().st_mtime_ns
            data = load_shard(shard, FREESTYLE)
            self.assertGreater(len(data['boards']), 5)
            self.assertEqual(set(data['game_ids']), {'freestyle:s7:g24'})
            self.assertTrue(np.all(data['last_moves'][0] == -1))
            self.assertEqual(data['players'][0], 1)
            self.assertTrue(np.all(data['policies'][~data['legal_masks']] == 0))
            np.testing.assert_allclose(data['policies'].sum(axis=1), 1, atol=1e-6)
            winner = events[0]['black_wins'] - events[0]['white_wins']
            np.testing.assert_array_equal(data['outcomes'], 1 - winner * data['players'])
            trace, = sample_training_records([shard], None, FREESTYLE, 0)
            self.assertTrue(trace['record_complete'])
            self.assertTrue(trace['terminal_move_available'])
            self.assertEqual(trace['winner'], winner)
            self.assertEqual(trace['record']['result']['reason'], trace['reason'])
            self.assertEqual(len(trace['moves']), len(data['boards']))
            resumed = list(generate_shards(output, settings, games=1, start_game=24, seed=7))
            self.assertEqual(resumed[0]['status'], 'existing')
            self.assertEqual(shard.stat().st_mtime_ns, stamp)
            with self.assertRaisesRegex(ValueError, 'different generation settings'):
                list(generate_shards(output, SearchSettings(rules=FREESTYLE, depth=2),
                                     games=1, start_game=24, seed=7))
            self.assertEqual(list(output.glob('*.tmp')), [])

    def test_arena_switches_candidate_colors_with_identical_opening_seed(self):
        from selfplay import SearchSettings, run_arena

        settings = SearchSettings(rules=FREESTYLE, depth=1, seconds=0.0001, explore_plies=0)
        result = run_arena(settings, None, None, pairs=2, seed=17)
        self.assertEqual(result['games'], 4)
        self.assertEqual(result['wins'], result['losses'])
        self.assertEqual(result['score'], 0.5)
        self.assertEqual(result['paired_bootstrap_ci95'], [0.5, 0.5])
        for pair in result['pairs_detail']:
            self.assertEqual(pair['candidate_black']['winner_color'], pair['candidate_white']['winner_color'])

    def test_arena_keeps_search_backend_with_the_agent_when_swapping_colors(self):
        from selfplay import SearchSettings, _arena_pair

        class Predictor:
            def predict(self, board, player, mask, last_move):
                return mask.astype(float), (0, 1, 0)

        settings = SearchSettings(rules=FREESTYLE, depth=1, seconds=0.0001,
                                  opening_random_plies=2, explore_plies=0)
        candidate = replace(settings, search='puct', simulations=3)
        pair = _arena_pair((settings, candidate, settings, 3, 17), (Predictor(), Predictor()))
        for label in ('candidate_black', 'candidate_white'):
            game = pair[label]
            self.assertGreater(game['neural_positions'], 0)
            self.assertLess(game['neural_positions'], game['plies'] - settings.opening_random_plies)
            color = label.removeprefix('candidate_')
            search = game['search_by_color'][color]
            self.assertEqual(search['neural_positions'], game['neural_positions'])
            self.assertEqual(search['classical_positions'], 0)
            self.assertGreaterEqual(search['search_seconds'], 0.0)

    def test_arena_excludes_a_rotated_training_opening_at_the_requested_freestyle_ply(self):
        from selfplay import SearchSettings, generate_shards, run_arena, write_opening_index

        settings = SearchSettings(rules=FREESTYLE, depth=1, seconds=0.0001,
                                  opening_random_plies=3, explore_plies=0)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            event, = generate_shards(source / 'generated', settings, games=1, start_game=6, seed=17)
            with np.load(event['path'], allow_pickle=False) as archive:
                boards = np.rot90(archive['boards'], k=1, axes=(1, 2))
                shard = source / 'rotated.npz'
                np.savez_compressed(shard, boards=boards, rules=archive['rules'], game_ids=archive['game_ids'])
            result = run_arena(settings, None, None, pairs=2, seed=17, start_game=6,
                               exclude_openings_from=[shard])
            index = source / 'opening-index.npz'
            write_opening_index(index, [shard], FREESTYLE, 3)
            indexed = run_arena(settings, None, None, pairs=2, seed=17, start_game=6, opening_index=index)
        self.assertEqual(result['opening_filter']['opening_plies'], 3)
        self.assertEqual(result['opening_filter']['unique_training_openings'], 1)
        self.assertEqual(result['opening_filter']['training_matches_rejected'], 1)
        self.assertEqual([pair['index'] for pair in result['pairs_detail']], [7, 8])
        self.assertEqual(len({pair['opening_sha256'] for pair in result['pairs_detail']}), 2)
        for key in ('opening_plies', 'unique_training_openings', 'training_matches_rejected'):
            self.assertEqual(indexed['opening_filter'][key], result['opening_filter'][key])
        self.assertEqual([pair['opening_sha256'] for pair in indexed['pairs_detail']],
                         [pair['opening_sha256'] for pair in result['pairs_detail']])

    def test_arena_excludes_renju_after_six_stones_with_freestyle_plies_zero(self):
        from selfplay import SearchSettings, generate_shards, run_arena

        settings = SearchSettings(rules=RENJU, depth=1, seconds=0.0001,
                                  opening_random_plies=0, explore_plies=0, offer_rate=1.0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            list(generate_shards(output, settings, games=1, start_game=20, seed=15))
            result = run_arena(settings, None, None, pairs=1, seed=15, start_game=20,
                               exclude_openings_from=[output])
        self.assertEqual(result['opening_filter']['opening_plies'], 6)
        self.assertGreaterEqual(result['opening_filter']['training_matches_rejected'], 1)
        self.assertGreater(result['pairs_detail'][0]['index'], 20)
        self.assertIsNone(result['paired_bootstrap_ci95'])

    def test_model_selfplay_teaches_with_completed_puct_visits(self):
        from selfplay import SearchSettings, _teacher_policy, legal_mask

        class Predictor:
            forwards = 0

            def predict(self, board, player, mask, last_move):
                self.forwards += 1
                weights = np.zeros(225)
                weights[7 * 15 + 8] = 1
                return weights, (0, 1, 0)

        game = GomokuEnv()
        model = Predictor()
        search = SearchSettings(rules=FREESTYLE, search='puct', seconds=0, simulations=3)
        mask = legal_mask(game.board, game.current_player, game.rules)
        policy = _teacher_policy(game, mask, search, model, np.random.default_rng(17))
        self.assertEqual(model.forwards, 4)
        self.assertEqual(np.count_nonzero(policy), 1)
        self.assertEqual(policy[7 * 15 + 8], 1)
