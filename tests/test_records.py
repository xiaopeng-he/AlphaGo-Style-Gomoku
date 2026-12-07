import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from env import GomokuEnv
from records import GameRecord, RecordError


class GameRecordTests(unittest.TestCase):
    def test_timed_claim_round_trips_clock_and_result(self):
        game = GomokuEnv(rules="renju", adjudication="manual", time_limit_ms=(100, 200))
        self.assertTrue(game.apply_action({"kind": "clock", "op": "elapsed", "ms": 100}))
        self.assertTrue(game.apply_action({"kind": "claim", "player": -1, "reason": "timeout"}))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "timed.json"
            GameRecord.from_env(game).write(path)
            record = GameRecord.read(path)
        self.assertEqual(record.time_limit_ms, (100, 200))
        before_claim = record.position_at(1)
        self.assertEqual(before_claim.match_clock.remaining, [0, 200])
        self.assertFalse(before_claim.game_over)
        after_claim = record.position_at(2)
        self.assertTrue(after_claim.match_clock.paused)
        self.assertEqual((after_claim.winner, after_claim.reason), (-1, "timeout"))
        self.assertIn("RE[W+T]", record.to_sgf())
        invalid = record.to_dict()
        del invalid["time_limit_ms"]
        with self.assertRaises(RecordError):
            GameRecord.from_dict(invalid)

    def manual_opening(self):
        env = GomokuEnv(rules="renju", adjudication="manual")
        for index, move in enumerate(((7, 7), (7, 8), (8, 7), (10, 10), (9, 7), (14, 14))):
            self.assertTrue(env.step(*move), move)
            if index < 5:
                self.assertTrue(env.apply_action({"kind": "swap", "swap": False}))
        return env

    def renju_after_fifth_selection(self):
        env = GomokuEnv(rules="renju")
        actions = [
            {"kind": "move", "move": [7, 7]},
            {"kind": "swap", "swap": True},
            {"kind": "move", "move": [7, 8]},
            {"kind": "swap", "swap": False},
            {"kind": "move", "move": [8, 9]},
            {"kind": "swap", "swap": False},
            {"kind": "move", "move": [10, 10]},
            {"kind": "offer", "moves": [[0, i] for i in range(10)]},
            {"kind": "select", "move": [0, 0]},
        ]
        for action in actions:
            self.assertTrue(env.apply_action(action), action)
        return env

    def test_unfinished_record_round_trips_and_replays_independently(self):
        env = GomokuEnv()
        self.assertTrue(env.step(0, 1, 61.5))
        self.assertTrue(env.step(2, 1))
        record = GameRecord.from_env(env)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "unfinished.json"
            self.assertEqual(record.write(path), path)
            imported = GameRecord.read(path)
            with self.assertRaises(FileExistsError):
                record.write(path)

        self.assertEqual(imported.to_dict(), record.to_dict())
        self.assertEqual(imported.adjudication, "automatic")
        self.assertNotIn("adjudication", imported.to_dict())
        self.assertEqual(imported.action_count, 2)
        self.assertIsNone(imported.winner)
        self.assertIsNone(imported.reason)
        self.assertEqual(np.count_nonzero(imported.position_at(0).board), 0)
        first = imported.position_at(1)
        self.assertEqual(first.board[0, 1], 1)
        self.assertEqual(first.history_log[0]["win_rate_before_move"], 61.5)
        self.assertEqual(first.board[2, 1], 0)
        first.board[0, 1] = 0
        detached = imported.actions
        detached[0]["move"][0] = 14
        np.testing.assert_array_equal(imported.position_at(2).board, env.board)
        with self.assertRaises(IndexError):
            imported.position_at(3)

    def test_finished_game_retains_validated_result(self):
        env = GomokuEnv()
        for x in range(4):
            self.assertTrue(env.step(x, 1))
            self.assertTrue(env.step(x, 3))
        self.assertTrue(env.step(4, 1))
        record = GameRecord.from_env(env)
        self.assertEqual(record.winner, 1)
        self.assertEqual(record.reason, "five")
        self.assertTrue(record.position_at(record.action_count).game_over)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "game.sgf"
            self.assertEqual(record.write_sgf(path), path)
            sgf = path.read_text(encoding="utf-8")
        self.assertIn("FF[4]GM[4]SZ[15]CA[UTF-8]RU[Freestyle]RE[B+]", sgf)
        self.assertIn(";B[ab];W[ad];B[bb];W[bd]", sgf)

    def test_import_rejects_invalid_or_inconsistent_record(self):
        env = GomokuEnv()
        self.assertTrue(env.step(0, 1))
        original = GameRecord.from_env(env).to_dict()
        invalid_records = (
            {**original, "version": 99},
            {**original, "rules": "unknown"},
            {**original, "adjudication": "unknown"},
            {**original, "adjudication": "manual"},
            {**original, "board_size": True},
            {**original, "result": {"winner": 0, "reason": "board_full"}},
            {**original, "actions": [{"kind": "move", "move": [-1, 1]}]},
            {**original, "actions": [{"kind": "move", "move": [True, 1]}]},
            {**original, "actions": [{"kind": "move", "move": [0, 1],
                                      "win_rate_before_move": float("nan")}]},
            {**original, "actions": original["actions"] * 2},
        )
        for payload in invalid_records:
            with self.subTest(payload=payload), self.assertRaises(RecordError):
                GameRecord.from_dict(payload)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.json"
            path.write_text('{"version": NaN}', encoding="utf-8")
            with self.assertRaises(RecordError):
                GameRecord.read(path)
            path.write_bytes(b"\xff")
            with self.assertRaises(RecordError):
                GameRecord.read(path)

    def test_renju_replay_retains_swap_offer_and_selection(self):
        env = self.renju_after_fifth_selection()
        original = GameRecord.from_env(env)
        record = GameRecord.from_dict(json.loads(json.dumps(original.to_dict())))
        self.assertEqual(record.actions, env.actions)
        self.assertEqual(record.position_at(2).seat_for_color(1), 1)
        proposed = record.position_at(8)
        self.assertEqual(proposed.phase, "select")
        self.assertEqual(len(proposed.offered_moves), 10)
        self.assertEqual(np.count_nonzero(proposed.board), 4)
        self.assertEqual(record.position_at(9).board[0, 0], 1)
        np.testing.assert_array_equal(record.position_at(9).board, env.board)
        sgf = record.to_sgf()
        self.assertIn("RU[Renju:Taraguchi-10]", sgf)
        self.assertNotIn("RE[", sgf)
        self.assertIn('"kind":"offer"', sgf)
        self.assertIn(";B[aa]", sgf)

    def test_two_passes_record_a_draw_and_export_both_passes(self):
        env = self.renju_after_fifth_selection()
        self.assertTrue(env.step(14, 14))
        self.assertTrue(env.apply_action({"kind": "pass"}))
        self.assertTrue(env.apply_action({"kind": "pass"}))
        record = GameRecord.from_env(env)
        self.assertEqual(record.winner, 0)
        self.assertEqual(record.reason, "consecutive_passes")
        self.assertIn("RE[0]", record.to_sgf())
        self.assertTrue(record.to_sgf().endswith(";B[];W[])\n"))

    def test_manual_claim_replays_unclaimed_five_before_winning(self):
        env = self.manual_opening()
        for move in ((10, 7), (13, 14), (11, 7)):
            self.assertTrue(env.step(*move))
        self.assertFalse(env.game_over)
        unclaimed = GameRecord.from_env(env)
        self.assertIsNone(unclaimed.winner)
        self.assertEqual(unclaimed.position_at(unclaimed.action_count).claims_for(1), ("five",))
        self.assertTrue(env.apply_action({"kind": "claim", "player": 1}))

        with TemporaryDirectory() as directory:
            path = GameRecord.from_env(env).write(Path(directory) / "manual.json")
            record = GameRecord.read(path)
        self.assertEqual(record.adjudication, "manual")
        self.assertEqual(record.actions[-1], {"kind": "claim", "player": 1, "reason": "five"})
        prior = record.position_at(record.action_count - 1)
        final = record.position_at(record.action_count)
        self.assertFalse(prior.game_over)
        self.assertTrue(final.game_over)
        self.assertEqual(final.winner, 1)
        np.testing.assert_array_equal(prior.board, final.board)
        self.assertIn('"kind":"claim"', record.to_sgf())

    def test_manual_draw_offer_and_resignation_round_trip(self):
        env = self.manual_opening()
        self.assertTrue(env.apply_action({"kind": "offer_draw", "player": -1}))
        self.assertTrue(env.apply_action({"kind": "accept_draw", "player": 1}))
        record = GameRecord.from_dict(GameRecord.from_env(env).to_dict())
        self.assertEqual(record.position_at(record.action_count - 1).draw_offer, -1)
        self.assertEqual((record.winner, record.reason), (0, "agreed_draw"))
        self.assertIn('"kind":"offer_draw"', record.to_sgf())
        self.assertIn('"kind":"accept_draw"', record.to_sgf())

        env = self.manual_opening()
        self.assertTrue(env.apply_action({"kind": "resign", "player": 1}))
        record = GameRecord.from_dict(GameRecord.from_env(env).to_dict())
        self.assertEqual((record.winner, record.reason), (-1, "resignation"))
        self.assertIn("RE[W+R]", record.to_sgf())
        self.assertIn('"kind":"resign"', record.to_sgf())

    def test_variations_round_trip_without_mutating_main_line_or_source(self):
        env = GomokuEnv()
        for move in ((0, 1), (2, 1), (4, 5)):
            self.assertTrue(env.step(*move))
        original = GameRecord.from_env(env)
        self.assertNotIn("variations", original.to_dict())
        changes = [{"base": 1, "name": "防守",
                    "actions": [{"kind": "move", "move": [7, 7], "win_rate_before_move": 61.5},
                                {"kind": "move", "move": [9, 9]}]}]
        record = original.with_variations(changes)
        changes[0]["actions"][0]["move"][0] = 10
        public = record.variations
        public[0]["name"] = "已经修改"
        public[0]["actions"][1]["move"][1] = 0

        self.assertEqual(original.variations, [])
        self.assertEqual(record.variations[0]["name"], "防守")
        self.assertEqual(record.variation_position(0, 0).board[7, 7], 0)
        first = record.variation_position(0, 1)
        self.assertEqual(first.board[7, 7], -1)
        self.assertEqual(first.history_log[-1]["win_rate_before_move"], 61.5)
        self.assertEqual(record.variation_position(0).board[9, 9], 1)
        first.board[7, 7] = 0
        self.assertEqual(record.variation_position(0).board[7, 7], -1)
        np.testing.assert_array_equal(record.position_at(3).board, env.board)
        with self.assertRaises(IndexError):
            record.variation_position(0, 3)
        with self.assertRaises(IndexError):
            record.variation_position(1)
        with TemporaryDirectory() as directory:
            imported = GameRecord.read(record.write(Path(directory) / "variations.json"))
        self.assertEqual(imported.to_dict(), record.to_dict())
        self.assertEqual(imported.with_variations([]).to_dict(), original.to_dict())

    def test_variation_replays_renju_phase_and_rejects_illegal_events(self):
        main = GameRecord.from_env(self.renju_after_fifth_selection())
        alternative = {"base": 8, "name": "候选第五子",
                       "actions": [{"kind": "select", "move": [0, 1]}, {"kind": "move", "move": [14, 14]}]}
        record = main.with_variations([alternative])
        self.assertEqual(record.variation_position(0, 0).phase, "select")
        self.assertEqual(record.variation_position(0, 1).board[0, 1], 1)
        self.assertEqual(record.variation_position(0).board[0, 0], 0)
        self.assertEqual(record.position_at(9).board[0, 0], 1)
        invalid_items = (
            {**alternative, "base": True},
            {**alternative, "base": 10},
            {**alternative, "name": "   "},
            {**alternative, "actions": [{"kind": "move", "move": [0, 1]}]},
            {**alternative, "actions": [{"kind": "select", "move": [1, 0]}]},
        )
        for item in invalid_items:
            with self.subTest(item=item), self.assertRaises(RecordError):
                main.with_variations([item])
        with self.assertRaises(RecordError):
            GameRecord.from_dict({**main.to_dict(), "variations": None})

    def test_sgf_exports_real_variations_with_main_continuation_first(self):
        env = GomokuEnv()
        for move in ((0, 1), (2, 1), (4, 5)):
            self.assertTrue(env.step(*move))
        record = GameRecord.from_env(env).with_variations([
            {"base": 1, "name": "换路]", "actions": [{"kind": "move", "move": [7, 7]},
                                                      {"kind": "move", "move": [9, 9]}]},
            {"base": 3, "name": "延伸", "actions": [{"kind": "move", "move": [8, 8]}]},
        ])
        self.assertIn(";B[ab](;W[cb];B[ef](;C[主线结束])(;C[变化 · 延伸];W[ii]))"
                      "(;C[变化 · 换路\\]];W[hh];B[jj])", record.to_sgf())
