import random
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import engine
from analysis_worker import AnalysisWorker
from env import GomokuEnv


def position(black=(), white=(), size=15):
    board = np.zeros((size, size), dtype=np.int8)
    for move in black:
        board[move] = 1
    for move in white:
        board[move] = -1
    return board


class EngineTests(unittest.TestCase):
    def analyze(self, board, player=1, depth=4, seconds=0.5):
        before = board.copy()
        result = engine.get_alphago_analysis_live(
            board, depth, player, time_limit=seconds, use_cache=False)
        np.testing.assert_array_equal(board, before)
        return result

    def test_wins_and_mandatory_blocks_in_every_direction_and_color(self):
        for dx, dy in engine.DIRECTIONS:
            for player in (1, -1):
                for gap in range(5):
                    start = (5, 9) if dy < 0 else (5, 5)
                    stones = [(start[0] + k * dx, start[1] + k * dy) for k in range(5)]
                    board = position()
                    for k, sq in enumerate(stones):
                        if k != gap:
                            board[sq] = player
                    # Block either end so there is exactly one winning square.
                    for k in (-1, 5):
                        board[start[0] + k * dx, start[1] + k * dy] = -player
                    expected = stones[gap]
                    with self.subTest(direction=(dx, dy), player=player, gap=gap):
                        self.assertEqual(self.analyze(board, player)[0]['move'], expected)
                        self.assertEqual(self.analyze(board, -player)[0]['move'], expected)

    def test_win_takes_precedence_over_defense(self):
        board = position([(x, 4) for x in range(4, 8)],
                         [(x, 10) for x in range(4, 8)])
        best = self.analyze(board)[0]
        self.assertIn(best['move'], ((3, 4), (8, 4)))
        self.assertGreater(best['score'], engine.MATE // 2)

    def test_double_four_and_open_four(self):
        board = position([(5, 7), (6, 7), (8, 7), (7, 5), (7, 6), (7, 8)],
                         [(3, 3), (4, 3), (9, 10), (11, 3), (12, 8), (2, 13)])
        result = self.analyze(board, depth=5, seconds=1)[0]
        self.assertEqual(result['move'], (7, 7))
        self.assertGreater(result['score'], engine.MATE // 2)
        board = position([(6, 7), (7, 7), (8, 7)], [(2, 2), (4, 3), (10, 10)])
        result = self.analyze(board)[0]
        self.assertIn(result['move'], ((5, 7), (9, 7)))
        self.assertGreater(result['score'], engine.MATE // 2)

    def test_edge_and_long_line(self):
        board = position([(x, 0) for x in (0, 1, 2, 4, 5)])
        self.assertEqual(self.analyze(board)[0]['move'], (3, 0))
        board[3, 0] = 1
        self.assertEqual(engine.check_game_over_engine(board), 1)
        self.assertEqual(self.analyze(board), [])

    def test_endgames_against_exhaustive_oracle(self):
        lines = [tuple(x * 5 + y for y in range(5)) for x in range(5)]
        lines += [tuple(x * 5 + y for x in range(5)) for y in range(5)]
        lines += [tuple(i * 6 for i in range(5)), tuple(4 + i * 4 for i in range(5))]
        @lru_cache(None)
        def solve(cells, player):
            for line in lines:
                if cells[line[0]] and all(cells[sq] == cells[line[0]] for sq in line):
                    return 1 if cells[line[0]] == player else -1
            if 0 not in cells:
                return 0
            best = -1
            for sq, value in enumerate(cells):
                if value == 0:
                    child = cells[:sq] + (player,) + cells[sq + 1:]
                    best = max(best, -solve(child, -player))
                    if best == 1:
                        break
            return best
        rng = random.Random(719)
        checked = 0
        while checked < 12:
            moves = rng.sample(range(25), 19)
            board = position(size=5)
            for i, sq in enumerate(moves):
                board.flat[sq] = 1 if i % 2 == 0 else -1
            if engine.check_game_over_engine(board) != -2:
                continue
            cells = tuple(int(v) for v in board.flat)
            expected = solve(cells, -1)
            result = self.analyze(board, -1, depth=6, seconds=None)[0]
            sq = result['move'][0] * 5 + result['move'][1]
            played = cells[:sq] + (-1,) + cells[sq + 1:]
            self.assertEqual(-solve(played, 1), expected)
            checked += 1
        solve.cache_clear()

    def test_quiescence_defends_open_three(self):
        board = position([(3, 3), (10, 10)], [(6, 7), (7, 7), (8, 7)])
        result = self.analyze(board, depth=1, seconds=None)[0]
        self.assertIn(result['move'], ((5, 7), (9, 7)))
        self.assertGreater(result['score'], -engine.MATE // 2)

    def test_incremental_state_matches_full_rebuild(self):
        rng = random.Random(217)
        board = position(size=9)
        pos = engine.Position(board)
        stack = []
        for turn in range(20):
            sq = rng.choice(pos.candidates())
            player = 1 if turn % 2 == 0 else -1
            stack.append(pos.push(sq, player))
            board.flat[sq] = player
            rebuilt = engine.Position(board)
            self.assertEqual(pos.total, rebuilt.total)
            self.assertEqual(pos.hash, rebuilt.hash)
            self.assertEqual(pos.near, rebuilt.near)
            for cell in pos.candidates():
                for side in range(2):
                    self.assertEqual(pos.points[side][cell], rebuilt.points[side][cell])
        for saved in reversed(stack):
            pos.pop(saved)
        empty = engine.Position(position(size=9))
        self.assertEqual(pos.cells, empty.cells)
        self.assertEqual(pos.points, empty.points)
        self.assertEqual(pos.total, 0)
        self.assertEqual(pos.hash, 0)
        self.assertEqual(pos.window_codes, empty.window_codes)

    def test_encoded_features_match_direct_windows(self):
        rng = random.Random(1041)
        board = position(size=9)
        for i, sq in enumerate(rng.sample(range(81), 28)):
            board.flat[sq] = 1 if i % 2 == 0 else -1
        pos = engine.Position(board)
        for sq in pos.candidates():
            for axis, window in enumerate(pos.windows[sq]):
                for side, player in enumerate((1, -1)):
                    direct = "".join("1" if i == 4 else "2" if cell < 0 else
                                     "0" if board.flat[cell] == 0 else
                                     "1" if board.flat[cell] == player else "2"
                                     for i, cell in enumerate(window))
                    self.assertEqual(pos.features[side][sq][axis], engine._point_line(direct))

    def test_color_inversion_keeps_search_value_and_move(self):
        board = position([(7, 7), (6, 8), (8, 7)], [(8, 8), (7, 8), (6, 7)])
        for player in (1, -1):
            forward = self.analyze(board, player, depth=3, seconds=None)[0]
            inverted = self.analyze(-board, -player, depth=3, seconds=None)[0]
            self.assertEqual(forward['score'], inverted['score'])
            self.assertEqual(forward['move'], inverted['move'])

    def test_opening_policy_for_either_color(self):
        for player in (1, -1):
            empty = self.analyze(position(), player, depth=10, seconds=5)[0]
            self.assertEqual(empty['move'], (7, 7))
            self.assertEqual(empty['source'], 'opening')
            board = position()
            board[7, 7] = -player
            reply = self.analyze(board, player, depth=10, seconds=5)[0]
            self.assertEqual(reply['move'], (6, 6))
            self.assertLess(reply['elapsed'], 0.5)

    def test_opening_variety_chooses_only_among_joint_best_scores(self):
        board = position([(7, 7)], [(8, 8)])
        ranked = [engine._result((6, 7), 100, 1), engine._result((7, 8), 100, 1),
                  engine._result((7, 6), 99, 1)]
        with patch.object(engine.Search, "root", return_value=ranked), \
             patch.object(engine.random, "choice", side_effect=lambda tied: tied[-1]) as choose:
            moves = engine.get_alphago_analysis_live(board, 1, 1, diversity_mode=True,
                                                     time_limit=None, use_cache=False)
        self.assertEqual([r["move"] for r in choose.call_args.args[0]], [(6, 7), (7, 8)])
        self.assertEqual(moves[0]["move"], (7, 8))

    def test_principal_variation_and_reusable_table(self):
        board = position([(7, 7), (6, 8)], [(8, 8), (7, 8)])
        table = {}
        first = engine.get_alphago_analysis_live(
            board, 3, 1, time_limit=None, use_cache=False, transposition_table=table)[0]
        self.assertEqual(first['pv'][0], first['move'])
        replay = board.copy()
        player = 1
        for move in first['pv']:
            self.assertEqual(replay[tuple(move)], 0)
            replay[tuple(move)] = player
            player *= -1
        board[first['move']] = 1
        reused = engine.get_alphago_analysis_live(
            board, 2, -1, time_limit=None, use_cache=False, transposition_table=table)[0]
        fresh = self.analyze(board, -1, depth=2, seconds=None)[0]
        self.assertEqual(reused['score'], fresh['score'])
        self.assertGreater(reused['tt_hits'], 0)

    def test_deadline_and_cancellation(self):
        board = position([(7, 7), (7, 8)], [(8, 7), (6, 8)])
        started = time.perf_counter()
        result = self.analyze(board, depth=20, seconds=0.05)
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertTrue(result)
        self.assertEqual(board[result[0]['move']], 0)
        done = []
        cancel = threading.Event()
        cancel.set()
        result = engine.get_alphago_analysis_live(
            board, 10, 1, lambda *args: done.append(args[-1]),
            cancel_event=cancel, use_cache=False)
        self.assertEqual(result, [])
        self.assertEqual(done, [True])

    def test_only_completed_iteration_is_published(self):
        board = position([(7, 7)], [(8, 8)])
        completed = []
        def callback(results, depth, target, focus, done):
            if not done and focus is None:
                completed.append((depth, results))
        result = engine.get_alphago_analysis_live(
            board, 20, 1, callback, time_limit=0.1, use_cache=False)
        self.assertTrue(completed)
        self.assertEqual(result[0]['depth'], completed[-1][0])
        self.assertEqual(result[0]['move'], completed[-1][1][0]['move'])

    def test_cache_color_depth_and_corruption(self):
        board = position([(7, 7)])
        with patch.object(engine, 'memory_db', {}):
            self.assertNotEqual(engine.get_board_hash(board, 1), engine.get_board_hash(board, -1))
            result = engine.get_alphago_analysis_live(board, 1, -1, time_limit=None)
            cached = engine.get_alphago_analysis_live(board, 1, -1)
            self.assertTrue(cached[0]['cache_hit'])
            self.assertEqual(result[0]['move'], cached[0]['move'])
            deeper = engine.get_alphago_analysis_live(board, 20, -1, time_limit=0.05)
            self.assertFalse(deeper[0]['cache_hit'])
            key = engine.get_board_hash(board, -1)
            self.assertLess(engine.memory_db[key]['depth'], 20)
            engine.memory_db[key] = {"depth": 50, "analysis": [{"move": [-1, 0]}]}
            self.assertTrue(engine.get_alphago_analysis_live(board, 1, -1))

    def test_cache_persistence_and_save_failure(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "memory.json")
            with patch.object(engine, "MEMORY_FILE", path), patch.object(engine, "memory_db", {}):
                board = position([(7, 7)])
                first = engine.get_alphago_analysis_live(board, 1, -1, persist=True)
                self.assertTrue(Path(path).is_file())
                self.assertEqual(json.loads(Path(path).read_text())["version"], engine.ENGINE_VERSION)
                engine.memory_db.clear()
                engine.load_memory()
                cached = engine.get_alphago_analysis_live(board, 1, -1)
                self.assertTrue(cached[0]["cache_hit"])
                self.assertEqual(cached[0]["move"], first[0]["move"])
                with patch.object(engine.os, "replace", side_effect=OSError("read-only")):
                    self.assertFalse(engine.save_memory())
                Path(path).write_text('{"version": 0, "positions": {}}')
                engine.load_memory()
                self.assertEqual(engine.memory_db, {})
                Path(path).write_text('invalid JSON')
                engine.load_memory()
                self.assertEqual(engine.memory_db, {})

    def test_draw_callback_and_win_on_last_square(self):
        board = np.array([[1, 1, -1, -1, 1], [-1, -1, 1, 1, -1],
                          [1, 1, -1, -1, 1], [-1, -1, 1, 1, -1],
                          [1, 1, -1, -1, 1]], dtype=np.int8)
        self.assertEqual(engine.check_game_over_engine(board), 0)
        done = []
        self.assertEqual(engine.get_alphago_analysis_live(
            board, 4, 1, lambda *args: done.append(args[-1])), [])
        self.assertEqual(done, [True])
        board[:, 0] = 1
        board[0, 0] = 0
        env = GomokuEnv(5)
        env.board = board
        self.assertTrue(env.step(0, 0))
        self.assertEqual(env.winner, 1)
        self.assertEqual(engine.check_game_over_engine(env.board), 1)

    def test_undo_during_thinking_and_after_game(self):
        env = GomokuEnv()
        env.step(7, 7)
        self.assertTrue(env.undo(1))
        self.assertEqual(env.current_player, 1)
        self.assertIsNone(env.last_move)
        for x in range(4):
            env.step(x, 0)
            env.step(x, 2)
        env.step(4, 0)
        self.assertTrue(env.game_over)
        self.assertTrue(env.undo(1))
        self.assertFalse(env.game_over)
        self.assertEqual(env.winner, 0)
        self.assertEqual(env.current_player, 1)

    def test_worker_discards_stale_results_and_surfaces_errors(self):
        worker = AnalysisWorker()
        try:
            board = position([(7, 7)], [(8, 8)])
            worker.start(board, 1, 20, 5)
            second = worker.start(position(), 1, 1, 0.1)
            self.assertEqual(second, worker.version)
            worker.future.result(timeout=2)
            message = worker.poll()
            self.assertFalse(message['is_computing'])
            self.assertEqual(message['results'][0]['move'], (7, 7))
            worker.start(np.zeros((2, 2)), 1, 1, 0.1)
            worker.future.result(timeout=2)
            self.assertTrue(worker.poll()['error'])
        finally:
            worker.close()


if __name__ == '__main__':
    unittest.main()
