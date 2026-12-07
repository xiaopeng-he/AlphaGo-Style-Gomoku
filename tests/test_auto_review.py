import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

from auto_review import (MistakeReview, PracticeBook, _Candidate, _search_puzzle, analyze_game)
from env import RENJU, GomokuEnv, move_result
from records import GameRecord


class AutoReviewTests(unittest.TestCase):
    def place(self, game, *moves):
        for move in moves:
            self.assertTrue(game.step(*move), (move, game.phase, game.last_error))
            self.press_if_needed(game)

    def press_if_needed(self, game):
        clock = game.match_clock
        if clock is not None and clock.next_seat is not None:
            self.assertTrue(game.apply_action({"kind": "clock", "op": "press", "seat": clock.active}))

    def missed_win_record(self):
        game = GomokuEnv()
        self.place(game, (3, 7), (12, 1), (4, 7), (10, 2), (5, 7), (12, 4), (6, 7), (10, 4),
                   (14, 12), (12, 6), (7, 7))
        self.assertEqual(game.winner, 1)
        return GameRecord.from_env(game)

    def block_record(self, *, x_start=0):
        game = GomokuEnv()
        for index in range(4):
            self.place(game, (10 + index % 2, index * 2), (x_start + index, 10))
        self.place(game, (14, 8), (x_start + 4, 10))
        self.assertEqual(game.winner, -1)
        return GameRecord.from_env(game)

    def renju_opening(self, *, timed=False):
        game = (GomokuEnv(rules=RENJU, adjudication="manual", time_limit_ms=(60_000, 60_000)) if timed
                else GomokuEnv(rules=RENJU))
        opening = ((7, 7), (7, 8), (8, 7), (9, 9), (9, 7), (14, 14))
        for index, move in enumerate(opening):
            self.place(game, move)
            if index < 5:
                self.assertTrue(game.apply_action({"kind": "swap", "swap": index == 0}))
                self.press_if_needed(game)
        self.assertEqual(game.seat_for_color(1), 1)
        return game

    def test_missed_win_includes_all_rule_winning_points_and_only_human_turns(self):
        record = self.missed_win_record()
        original = record.to_dict()
        progress = []
        result = analyze_game(record, 0, progress=lambda done, total: progress.append((done, total)))
        puzzle = next(p for p in result.puzzles if p.category == "missed_win")
        self.assertEqual((puzzle.cursor, puzzle.move_number, puzzle.played_move), (8, 9, (14, 12)))
        # Four black stones D8–G8 make five by filling either endpoint.
        self.assertEqual(set(puzzle.answers), {(2, 7), (7, 7)})
        for answer in puzzle.answers:
            position = puzzle.position()
            self.assertTrue(position.step(*answer))
            self.assertEqual((position.winner, position.reason), (1, "five"))
        self.assertEqual(record.to_dict(), original)
        self.assertEqual(progress[0], (0, 6))
        self.assertEqual(progress[-1], (6, 6))
        self.assertNotIn(puzzle.id, {p.id for p in analyze_game(record, 1).puzzles})

    def test_finds_blocked_end_and_skips_when_opponent_has_two_winning_points(self):
        record = self.block_record()
        puzzles = analyze_game(record, 0).puzzles
        block = next(p for p in puzzles if p.category == "missed_block")
        # White A11–D11 can only win at E11 because the other end is off the board.
        self.assertEqual((block.answers, block.opponent_reply), (((4, 10),), (4, 10)))
        after_miss = record.position_at(block.cursor + 1)
        self.assertEqual(move_result(after_miss.board, *block.opponent_reply, -1), (-1, "five"))
        self.assertFalse(any(p.category == "missed_block" for p in analyze_game(self.block_record(x_start=2), 0).puzzles))

    def test_missed_fork_has_two_verified_five_points_after_the_recommendation(self):
        game = GomokuEnv()
        self.place(game, (4, 7), (0, 0), (5, 7), (0, 2), (6, 7), (0, 4), (12, 12), (0, 6),
                   (7, 7), (12, 10), (8, 7))
        puzzle = next(p for p in analyze_game(GameRecord.from_env(game), 0).puzzles if p.category == "missed_fork")
        self.assertEqual(puzzle.played_move, (12, 12))
        self.assertIn((7, 7), puzzle.answers)
        position = puzzle.position()
        self.assertTrue(position.step(7, 7))
        # E8–H8 is an open four. Blocking either D8 or I8 leaves the other five.
        self.assertEqual(move_result(position.board, 3, 7, 1), (1, "five"))
        self.assertEqual(move_result(position.board, 8, 7, 1), (1, "five"))

    def test_fork_defense_identifies_the_move_before_both_winning_points_exist(self):
        game = GomokuEnv()
        self.place(game, (0, 0), (4, 7), (0, 2), (5, 7), (0, 4), (6, 7), (12, 12), (7, 7),
                   (12, 10), (8, 7))
        record = GameRecord.from_env(game)
        defense = next(p for p in analyze_game(record, 0).puzzles if p.category == "fork_defense")
        self.assertEqual((defense.cursor, defense.played_move), (6, (12, 12)))
        # White E8–G8 can make an open four on either end. Black can block an end or use
        # A1, A3 and A5 to threaten an immediate five that outruns White's plan.
        self.assertEqual(set(defense.answers), {(3, 7), (7, 7), (0, 1), (0, 3)})
        after_reply = record.position_at(defense.cursor + 1)
        self.assertTrue(after_reply.step(*defense.opponent_reply))
        win_points = {(x, 7) for x in range(15) if after_reply.board[x, 7] == 0 and
                      move_result(after_reply.board, x, 7, -1) == (-1, "five")}
        self.assertEqual(len(win_points), 2)

    def test_renju_uses_seats_after_swap_and_timed_practice_retains_board_and_rules(self):
        game = self.renju_opening(timed=True)
        self.place(game, (10, 7), (13, 1), (12, 3), (13, 3))
        self.assertTrue(game.apply_action({"kind": "resign", "player": 1}))
        record = GameRecord.from_env(game)
        result = analyze_game(record, 1)
        puzzle = next(p for p in result.puzzles if p.category == "missed_win")
        env = puzzle.position()
        original = record.position_at(puzzle.cursor)
        self.assertEqual((puzzle.played_move, env.actor, env.rules, env.adjudication), ((12, 3), 1, RENJU, "manual"))
        self.assertIsNone(env.match_clock)
        self.assertIsNotNone(original.match_clock)
        np.testing.assert_array_equal(env.board, original.board)
        self.assertNotIn(puzzle.id, {p.id for p in analyze_game(record, 0).puzzles})

    def test_renju_overline_teaches_an_avoidable_foul_with_legal_answers(self):
        game = self.renju_opening()
        for black, white in zip(((0, 0), (1, 0), (2, 0), (4, 0), (5, 0)),
                                ((14, 4), (12, 2), (13, 6), (14, 8), (12, 11))):
            self.place(game, black, white)
        self.place(game, (3, 0))
        self.assertEqual((game.winner, game.reason), (-1, "overline"))
        result = analyze_game(GameRecord.from_env(game), 1)
        puzzle = next(p for p in result.puzzles if p.category == "foul")
        self.assertIn("长连", puzzle.explanation)
        env = puzzle.position()
        self.assertEqual(puzzle.played_move, (3, 0))
        # A distant empty legal square is acceptable in a pure foul avoidance drill as well.
        self.assertIn((0, 14), puzzle.answers)
        self.assertTrue(all(move_result(env.board, *move, 1, RENJU)[0] != -1 for move in puzzle.answers))

    def test_search_suggestion_requires_same_alternative_to_hold_at_both_depths(self):
        record = self.missed_win_record()
        env = record.position_at(4)
        candidate = _Candidate(4, 5, 1, (14, 13), env.board)
        better = [(3, 6), (4, 6)]

        def scores(winner):
            return [{"move": winner, "win_rate": 72.0}, {"move": candidate.played, "win_rate": 36.0}]

        with patch("auto_review.Search.root", side_effect=[scores(better[0]), scores(better[1])]) as search:
            result = _search_puzzle(candidate, record, 1.0, Event())
            self.assertIsNone(result)
            self.assertEqual(search.call_count, 2)
            self.assertTrue(all(call.kwargs["full_window"] for call in search.call_args_list))
            self.assertIn(14 * 15 + 13, search.call_args[0][0])
        with patch("auto_review.Search.root", side_effect=[scores(better[0]), scores(better[0])]):
            result = _search_puzzle(candidate, record, 1.0, Event())
        self.assertEqual((result.category, result.answers), ("search", (better[0],)))

    def test_persistence_deduplicates_and_merges_updates_from_two_windows(self):
        review = analyze_game(self.missed_win_record(), 0)
        in_memory = PracticeBook(None)
        self.assertGreater(in_memory.add_review(review), 0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "practice.json"
            book, another_window = PracticeBook(path), PracticeBook(path)
            self.assertEqual(book.add_review(review), len(review.puzzles))
            missed = review.puzzles[0]
            another_window.mark_attempt(missed.id, False)
            book.mark_attempt(missed.id, True)
            self.assertEqual(book.add_review(review), 0)
            restored = PracticeBook(path)
            self.assertEqual(restored.attempts(missed.id), 2)
            self.assertTrue(restored.solved(missed.id))
            self.assertEqual(restored.items[0].played_move, missed.played_move)
            self.assertEqual(restored.items[0].record.action_count, missed.cursor)
            np.testing.assert_array_equal(restored.items[0].position().board, missed.position().board)
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["items"][0]["answers"] = [[99, 99]]
            path.write_text(json.dumps(saved), encoding="utf-8")
            corrupt = PracticeBook(path)
            self.assertFalse(corrupt.items)
            self.assertIsNotNone(corrupt.load_error)
            with self.assertRaises(OSError):
                corrupt.add_review(review)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), saved)

    def test_background_worker_reports_cancel_and_keeps_result_until_next_start(self):
        review = MistakeReview()
        self.addCleanup(review.close)
        record = self.missed_win_record()
        running, cancelled = Event(), Event()

        def slow_analysis(_record, _seat, *, cancel_event, progress):
            progress(1, 10)
            running.set()
            if cancel_event.wait(2):
                cancelled.set()

        with patch("auto_review.analyze_game", side_effect=slow_analysis):
            review.start(record, computer_seat=1)
            self.assertTrue(running.wait(2))
            self.assertEqual(review.poll()["completed"], 1)
            review.cancel()
            self.assertTrue(cancelled.wait(2))
            self.assertEqual(review.poll()["status"], "idle")

        review.start(record, computer_seat=1)
        deadline = monotonic() + 4.0
        while review.poll()["status"] == "running" and monotonic() < deadline:
            sleep(0.01)
        result = review.poll()
        self.assertEqual(result["status"], "done")
        self.assertTrue(any(p.category == "missed_win" for p in result["result"].puzzles))
        self.assertIs(review.poll()["result"], result["result"])


if __name__ == "__main__":
    unittest.main()
