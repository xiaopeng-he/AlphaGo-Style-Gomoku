import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from env import RENJU, GomokuEnv, move_result
from model import BOARD_SIZE
from records import GameRecord
from selfplay import _position_row, _write_shard, legal_mask, play_renju_opening
from training_audit import sample_training_records, summarize_traces


class TrainingAuditTests(unittest.TestCase):
    def test_distinct_ids_with_identical_games_are_diagnostic(self):
        board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        for (x, y), color in zip(((7, 7), (8, 7), (7, 8), (7, 6), (9, 7), (7, 5)), (1, -1) * 3):
            board[x, y] = color
        trace = {'rules': 'renju', 'start_board': board.tolist(), 'moves': [[7, 9], [6, 8], [7, 10]],
                 'move_colors': [1, -1, 1], 'start_player': 1, 'winner': 1, 'terminal_move_available': True}
        report = summarize_traces([dict(trace, id=f'game-{i}') for i in range(8)])
        self.assertEqual(report['critical_flags'], [])
        self.assertIn('identical_games_within_review', report['flags'])
        self.assertIn('collapsed_opening_bank', report['flags'])
        self.assertEqual(report['trajectories']['exact']['unique'], 1)
        self.assertEqual(report['trajectories']['d4']['unique'], 1)

        repeated_id = summarize_traces([dict(trace, id='one-game')] * 8)
        self.assertEqual(repeated_id['critical_flags'], ['duplicate_game_ids_in_review'])
        self.assertNotIn('collapsed_opening_bank', repeated_id['flags'])

    def test_repeated_unique_legal_move_keeps_the_terminal_result(self):
        board = np.fromfunction(lambda x, y: np.where((x + 2 * y) % 4 < 2, 1, -1), (BOARD_SIZE, BOARD_SIZE),
                                dtype=int).astype(np.int8)
        point = (7, 7)
        board[point] = 0
        self.assertEqual(np.flatnonzero(legal_mask(board, -1, RENJU)).tolist(), [7 * BOARD_SIZE + 7])
        self.assertEqual(move_result(board, *point, -1, RENJU), (0, 'board_full'))
        trace = {'rules': RENJU, 'start_board': board.tolist(), 'start_player': -1, 'moves': [list(point)],
                 'first_legal_moves': [list(point)], 'winner': 0, 'terminal_move_available': True}
        report = summarize_traces([dict(trace, id=f'game-{i}') for i in range(8)])
        self.assertEqual(report['critical_flags'], [])
        self.assertEqual(report['wdl']['draws'], 8)
        self.assertEqual(report['spatial']['first_legal_match_rate'], 1)

    def test_unrepresentative_move_preferences_and_legacy_data_errors(self):
        positions_after_opening = [[0, y] for y in range(5)] + [[1, y] for y in range(6)]
        traces = []
        for i in range(8):
            board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
            board[12, :4] = [1, -1, 1, -1]
            board[10, i] = 1
            traces.append({'id': f'game-{i}', 'rules': 'freestyle', 'start_board': board.tolist(),
                           'start_player': 1, 'moves': positions_after_opening,
                           'first_legal_moves': positions_after_opening, 'winner': None})
        report = summarize_traces(traces)
        self.assertEqual(report['critical_flags'], [])
        self.assertTrue({'identical_post_opening_routes_across_distinct_starts', 'systematic_first_legal_choice',
                         'systematic_upper_left_raster'}.issubset(report['flags']))
        partial = summarize_traces([dict(traces[0], issues=['nonconsecutive_board_snapshots'])])
        self.assertIn('inconsistent_recorded_transitions_or_outcomes', partial['flags'])
        self.assertEqual(partial['critical_flags'], [])
        for issue in ('inconsistent_outcome_labels', 'inconsistent_board_transition'):
            invalid = summarize_traces([dict(traces[0], issues=[issue])])
            self.assertEqual(invalid['critical_flags'], ['invalid_recorded_transitions_or_outcomes'])

    def test_native_opening_and_terminal_pass_preserve_a_complete_record(self):
        game = GomokuEnv(rules=RENJU)
        play_renju_opening(game, np.random.default_rng(93), 1.0)
        self.assertTrue(game.apply_action({'kind': 'pass'}))
        mask = legal_mask(game.board, game.current_player, RENJU)
        row = _position_row(game, mask, mask / mask.sum())
        move = divmod(int(np.flatnonzero(mask)[0]), BOARD_SIZE)
        self.assertTrue(game.apply_action({'kind': 'move', 'move': move}))
        for _ in range(2):
            self.assertTrue(game.apply_action({'kind': 'pass'}))
        self.assertTrue(game.game_over)
        record = GameRecord.from_env(game).to_dict()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / 'native.npz'
            result = ([row], game.winner, game.reason, len(game.history_log), {}, record)
            _write_shard(native, json.dumps({'rules': RENJU, 'seed': 11}), 11, 0, 1, RENJU, [result])
            trace, = sample_training_records([native], None, RENJU, 0)
            self.assertEqual(trace['id'], 'renju:s11:g0')
            self.assertTrue(trace['record_complete'])
            self.assertTrue(trace['opening_actions_available'])
            self.assertTrue(trace['terminal_event_available'])
            self.assertFalse(trace['terminal_move_available'])
            self.assertEqual(trace['terminal_action'], {'kind': 'pass'})
            self.assertEqual(trace['winner'], 0)
            self.assertEqual(trace['record'], record)
            self.assertEqual(summarize_traces([trace])['full_games'], 1)
            self.assertEqual(trace['moves'][0], [7, 7])
            for kind in ('swap', 'offer', 'select', 'pass'):
                self.assertIn(kind, {action['kind'] for action in trace['record']['actions']})
            self.assertIn('RE[0]', trace['sgf'])

            with np.load(native, allow_pickle=False) as archive:
                columns = {key: archive[key] for key in archive.files}
            legacy = root / 'legacy.npz'
            legacy_keys = set(columns).difference({'game_record_schema', 'game_records_utf8', 'generation_summary'})
            np.savez_compressed(legacy, **{key: columns[key] for key in legacy_keys})
            partial, = sample_training_records([legacy], None, RENJU, 0)
            self.assertFalse(partial['record_complete'])
            self.assertNotIn('record', partial)
            self.assertEqual(partial['winner'], 0)

            invalid = (
                ('game_ids', np.asarray(['renju:s11:g1']), 'record IDs or counts'),
                ('boards', np.zeros_like(columns['boards']), 'disagrees with training row'),
                ('outcomes', np.asarray([2], dtype=np.uint8), 'disagrees with training row'),
            )
            for key, value, error in invalid:
                damaged = root / f'bad-{key}.npz'
                np.savez_compressed(damaged, **{**columns, key: value})
                with self.subTest(column=key), self.assertRaisesRegex(ValueError, error):
                    sample_training_records([damaged], None, RENJU, 0)

            repeated = root / 'repeated.npz'
            _write_shard(repeated, json.dumps({'rules': RENJU, 'seed': 11}), 11, 0, 8, RENJU, [result] * 8)
            report = summarize_traces(sample_training_records([repeated], None, RENJU, 0, n=8))
            self.assertEqual(report['critical_flags'], [])
            self.assertIn('identical_games_within_review', report['flags'])
            self.assertEqual(report['opening']['d4']['unique'], 1)

            bad_record = json.loads(columns['game_records_utf8'].tobytes())
            bad_record['renju:s11:g0']['actions'][0]['move'] = [0, 0]
            illegal = root / 'illegal-opening.npz'
            bad_payload = np.frombuffer(json.dumps(bad_record).encode(), dtype=np.uint8)
            np.savez_compressed(illegal, **{**columns, 'game_records_utf8': bad_payload})
            with self.assertRaises(ValueError):
                sample_training_records([illegal], None, RENJU, 0)
