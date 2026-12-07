import json
import unittest

from lessons import LESSONS, LessonSession


def start_at(index):
    completed = [lesson.key for lesson in LESSONS[:index]]
    return LessonSession({"version": 1, "completed": completed})


class LessonSessionTests(unittest.TestCase):
    def test_course_starts_at_renju_contrast_and_restores_unlocks(self):
        lesson = LessonSession()
        self.assertEqual(lesson.title, "白棋长连")
        self.assertFalse(lesson.go_to(1))
        self.assertFalse(lesson.advance())
        self.assertFalse(lesson.submit_point(0, 0))
        self.assertIn("长连", lesson.feedback)
        self.assertEqual(lesson.board[0, 0], 0)
        self.assertTrue(lesson.submit_point(6, 7))
        self.assertTrue(lesson.solved)
        self.assertEqual(lesson.board[6, 7], -1)

        progress = json.loads(json.dumps(lesson.progress()))
        self.assertTrue(lesson.advance())
        resumed = LessonSession(progress)
        self.assertEqual(resumed.index, 1)
        self.assertEqual(resumed.title, "黑棋长连")
        self.assertFalse(resumed.solved)
        self.assertTrue(resumed.go_to(0))
        self.assertEqual(resumed.board[6, 7], 0)
        with self.assertRaises(ValueError):
            LessonSession({"version": 1, "completed": [LESSONS[1].key]})

    def test_black_longline_and_double_four_are_fouls(self):
        for index, point, wording in ((1, (6, 7), "长连"), (3, (6, 6), "双四")):
            with self.subTest(stage=index):
                lesson = start_at(index)
                self.assertFalse(lesson.submit_point(14, 0))
                self.assertTrue(lesson.submit_point(*point))
                self.assertIn(wording, lesson.feedback)
                self.assertEqual(lesson.board[point], 0)
                self.assertEqual(lesson.selected_move, point)

    def test_exact_five_takes_precedence_over_crossing_overline(self):
        lesson = start_at(2)
        self.assertFalse(lesson.submit_point(7, 2))
        self.assertTrue(lesson.submit_point(7, 7))
        self.assertEqual(lesson.board[7, 7], 1)
        self.assertIn("五连", lesson.feedback)

    def test_true_and_false_double_three_get_distinct_feedback(self):
        lesson = start_at(4)
        self.assertEqual(lesson.marked_moves, ((4, 5), (10, 9)))
        self.assertFalse(lesson.submit_point(4, 5))
        self.assertIn("双三禁手", lesson.feedback)
        self.assertTrue(lesson.submit_point(10, 9))
        self.assertIn("假双三", lesson.feedback)

    def test_opening_swap_retries_and_changes_the_seat_placing_white(self):
        lesson = start_at(5)
        self.assertEqual((lesson.phase, lesson.actor), ("swap", 1))
        self.assertFalse(lesson.submit_action({"kind": "swap", "swap": False}))
        self.assertFalse(lesson.solved)
        self.assertTrue(lesson.submit_action({"kind": "swap", "swap": True}))
        self.assertEqual((lesson.phase, lesson.actor, lesson.player), ("place", 0, -1))
        lesson.reset()
        self.assertEqual((lesson.phase, lesson.actor), ("swap", 1))

    def test_offers_are_checked_for_symmetry_and_only_selection_plays_a_stone(self):
        lesson = start_at(6)
        symmetric = [[0, 0], [14, 0]] + [[0, y] for y in range(1, 9)]
        self.assertFalse(lesson.submit_action({"kind": "offer", "moves": symmetric}))
        self.assertIn("对称", lesson.feedback)
        self.assertEqual(lesson.phase, "fifth")
        self.assertTrue(lesson.submit_point(0, 0))
        self.assertEqual(lesson.offered_moves, ((0, 0),))
        self.assertTrue(lesson.submit_point(0, 0))
        self.assertEqual(lesson.offered_moves, ())
        for y in range(10):
            self.assertTrue(lesson.submit_point(0, y))

        self.assertEqual(lesson.phase, "select")
        self.assertEqual(lesson.board[0, 2], 0)
        self.assertFalse(lesson.submit_point(14, 8))
        self.assertIn("候选", lesson.feedback)
        self.assertTrue(lesson.submit_point(0, 2))
        self.assertEqual(lesson.board[0, 2], 1)
        self.assertEqual(lesson.board[0, 3], 0)
        self.assertTrue(lesson.finished)
        self.assertFalse(lesson.advance())
