from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from env import GomokuEnv
from match_session import MatchSession, MatchSessionStore, SessionConflictError, SessionError


class MatchSessionTests(unittest.TestCase):
    def test_freestyle_round_trip_retains_turn_history_and_resumes_independently(self):
        game = GomokuEnv()
        self.assertTrue(game.step(7, 7, 52.5))
        self.assertTrue(game.step(6, 7))
        session = MatchSession.from_env(game, 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "match-session.json"
            store = MatchSessionStore(path)
            self.assertIsNone(store.load())
            self.assertFalse(path.exists())
            store.save(session)
            loaded = MatchSessionStore(path).load()
            self.assertEqual(loaded, session)
        restored, seats = loaded.restore()
        np.testing.assert_array_equal(restored.board, game.board)
        self.assertEqual((loaded.computer_seat, loaded.move_count, seats, restored.actor), (1, 2, [0, 1], 0))
        self.assertEqual(restored.history_log[0]["win_rate_before_move"], 52.5)
        self.assertTrue(restored.step(8, 7))
        self.assertEqual(game.board[8, 7], 0)

    def test_renju_replays_pre_swap_seats_and_pending_offers(self):
        game = GomokuEnv(rules="renju")
        actions = (
            {"kind": "move", "move": [7, 7]},
            {"kind": "swap", "swap": True},
            {"kind": "move", "move": [7, 8]},
            {"kind": "swap", "swap": False},
            {"kind": "move", "move": [8, 9]},
            {"kind": "swap", "swap": False},
            {"kind": "move", "move": [10, 10]},
            {"kind": "offer", "moves": [[0, index] for index in range(10)]},
        )
        for action in actions:
            self.assertTrue(game.apply_action(action), action)
        session = MatchSession.from_env(game, 0)
        restored, seats = session.restore()
        self.assertEqual((session.move_count, restored.phase, restored.actor, restored.seat_for_color(1)),
                         (4, "select", 0, 1))
        self.assertEqual(seats, [0, 1, 0, 1, 1, 0, 0, 1])
        self.assertEqual(restored.offered_moves, game.offered_moves)
        self.assertTrue(restored.apply_action({"kind": "select", "move": [0, 0]}))
        self.assertEqual(MatchSession.from_env(restored, 0).move_count, 5)
        self.assertTrue(restored.undo_actions(1))
        self.assertEqual(restored.actions, game.actions)

    def test_stale_window_cannot_replace_or_clear_same_position_written_later(self):
        game = GomokuEnv()
        self.assertTrue(game.step(7, 7))
        session = MatchSession.from_env(game, 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "match-session.json"
            first, second = MatchSessionStore(path), MatchSessionStore(path)
            self.assertIsNone(first.load())
            first.save(session)
            self.assertEqual(second.load(), session)
            first.save(session)
            with self.assertRaises(SessionConflictError):
                second.save(session)
            with self.assertRaises(SessionConflictError):
                second.save(None)
            self.assertEqual(second.load(), session)
            second.save(None)
            self.assertIsNone(first.load())

    def test_corrupt_or_unrelated_file_is_left_untouched(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "match-session.json"
            for content in (b"\xff", b'{"format":"gobang-game","version":1}', b"null"):
                path.write_bytes(content)
                store = MatchSessionStore(path)
                with self.assertRaises(SessionError):
                    store.load()
                with self.assertRaises(SessionError):
                    store.save(None)
                self.assertEqual(path.read_bytes(), content)

    def test_failed_atomic_replace_preserves_last_saved_revision(self):
        game = GomokuEnv()
        self.assertTrue(game.step(7, 7))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "match-session.json"
            store = MatchSessionStore(path)
            store.load()
            original = MatchSession.from_env(game, 1)
            store.save(original)
            self.assertTrue(game.step(6, 7))
            latest = MatchSession.from_env(game, 1)
            with patch("match_session.os.replace", side_effect=PermissionError("locked")):
                with self.assertRaises(PermissionError):
                    store.save(latest)
            self.assertEqual(MatchSessionStore(path).load(), original)
            self.assertEqual({item.name for item in path.parent.iterdir()}, {path.name, path.name + ".lock"})
            store.save(latest)
            self.assertEqual(MatchSessionStore(path).load(), latest)

    def test_accepts_only_nonempty_unfinished_automatic_matches(self):
        with self.assertRaises(SessionError):
            MatchSession.from_env(GomokuEnv(), 1)
        manual = GomokuEnv(rules="renju", adjudication="manual")
        self.assertTrue(manual.step(7, 7))
        with self.assertRaises(SessionError):
            MatchSession.from_env(manual, 1)
        finished = GomokuEnv()
        for index in range(4):
            self.assertTrue(finished.step(index, 0))
            self.assertTrue(finished.step(index, 2))
        self.assertTrue(finished.step(4, 0))
        with self.assertRaises(SessionError):
            MatchSession.from_env(finished, 1)


if __name__ == "__main__":
    unittest.main()
