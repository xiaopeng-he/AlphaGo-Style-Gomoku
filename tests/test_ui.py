import os
if os.environ.get("GOMOKU_NATIVE_TEST") != "1":
    os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import pygame
import main
from env import GomokuEnv


class UITests(unittest.TestCase):
    def app(self, **kwargs):
        app = main.GameApp(level=0, **kwargs)
        self.addCleanup(app.close)
        app.view.draw(app)
        return app

    def pump(self, app):
        for event in pygame.event.get():
            app.handle_event(event)
        app.tick()
        app.view.draw(app)

    def wait_for(self, app, predicate, timeout=5):
        deadline = time.perf_counter() + timeout
        while not predicate():
            self.assertLess(time.perf_counter(), deadline, app.status_text)
            self.pump(app)
            time.sleep(0.01)
        self.pump(app)

    def click(self, app, key):
        rect = app.view.controls[key]
        self.assertIsNotNone(rect, f"Disabled control: {key}")
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=1))
        self.pump(app)

    def place(self, app, move):
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN,
                                             pos=app.view.board_point(move), button=1))
        self.pump(app)

    def screenshot(self, app, name):
        directory = Path(__file__).parent / "artifacts"
        directory.mkdir(exist_ok=True)
        pygame.image.save(app.view.screen, str(directory / name))

    def test_computer_white_then_black_and_confirm_color_change(self):
        app = self.app()
        self.assertEqual(app.ai_color, -1)
        self.place(app, (7, 7))
        self.wait_for(app, lambda: len(app.env.history_log) == 2)
        self.assertEqual(app.env.history_log[1]["player"], -1)
        self.wait_for(app, lambda: not app.analysis["is_computing"])
        self.click(app, "candidate_0")
        self.assertIsNotNone(app.preview_move)
        self.click(app, "numbers")
        self.assertTrue(app.show_numbers)
        self.screenshot(app, "v3_desktop.png")
        self.click(app, "undo")
        self.assertEqual(len(app.env.history_log), 0)
        self.click(app, "ai_black")
        self.wait_for(app, lambda: len(app.env.history_log) == 1)
        self.assertEqual(app.env.last_move, (7, 7))
        self.assertEqual(app.human_color, -1)
        self.assertEqual(app.env.current_player, -1)
        self.assertIsNone(app.view.controls["undo"])
        self.place(app, (8, 8))
        self.wait_for(app, lambda: len(app.env.history_log) == 3)
        self.assertEqual([m["player"] for m in app.env.history_log], [1, -1, 1])
        before = app.env.board.copy()
        self.click(app, "ai_white")
        self.assertIsNotNone(app.pending_action)
        self.screenshot(app, "v3_confirm.png")
        self.click(app, "cancel")
        np.testing.assert_array_equal(before, app.env.board)
        self.assertEqual(app.ai_color, 1)
        self.click(app, "ai_white")
        self.click(app, "confirm")
        self.assertEqual(app.ai_color, -1)
        self.assertEqual(len(app.env.history_log), 0)

    def test_undo_during_ai_search(self):
        app = self.app()
        self.click(app, "level_2")
        self.assertEqual(app.level, 2)
        self.place(app, (7, 7))
        self.wait_for(app, lambda: len(app.env.history_log) == 2)
        self.place(app, (8, 8))
        self.assertEqual(len(app.env.history_log), 3)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE))
        self.pump(app)
        self.assertEqual(len(app.env.history_log), 2)
        self.assertEqual(app.env.current_player, app.human_color)

    def test_computer_finishes_winning_game_in_either_color(self):
        for color in (1, -1):
            with self.subTest(color=color), patch.object(main, "generate_report") as report:
                app = self.app(ai_color=color)
                app.worker.cancel()
                app.env = GomokuEnv()
                for x in range(4):
                    app.env.step(x, 0 if color == 1 else 2)
                    app.env.step(x, 2 if color == 1 else 0)
                if color == -1:
                    app.env.step(10, 10)
                app.start_analysis()
                self.wait_for(app, lambda: app.env.game_over)
                self.assertEqual(app.env.winner, color)
                self.assertIn("电脑获胜", app.status_text)
                report.assert_called_once()
                self.assertEqual(report.call_args.args[1:], (color, -color))
                self.screenshot(app, "v3_terminal_black.png" if color == 1 else "v3_terminal_white.png")
                app.close()

    def test_resize_tabs_and_board_coordinates(self):
        app = self.app()
        for move in ((7, 7), (8, 8), (7, 6), (6, 6)):
            app.env.step(*move)
        app.start_analysis()
        self.wait_for(app, lambda: not app.analysis["is_computing"])
        for size in ((640, 660), (840, 740), (1440, 900)):
            pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE, size=size, w=size[0], h=size[1]))
            self.pump(app)
            bounds = app.view.screen.get_rect()
            self.assertTrue(bounds.contains(app.view.board_rect))
            controls = [rect for rect in app.view.controls.values() if rect is not None]
            for i, rect in enumerate(controls):
                self.assertTrue(bounds.contains(rect))
                for other in controls[i + 1:]:
                    self.assertFalse(rect.colliderect(other), (rect, other))
            for move in ((0, 0), (7, 7), (14, 14)):
                self.assertEqual(app.view.move_at(app.view.board_point(move)), move)
            if app.view.compact:
                self.screenshot(app, "v3_compact.png")
            self.click(app, "tab_history")
            before = len(app.env.history_log)
            if app.view.compact:
                self.place(app, (2, 2))
                self.assertEqual(len(app.env.history_log), before)
            self.screenshot(app, "v3_history.png")
            self.click(app, "tab_sandbox")
            self.screenshot(app, "v3_sandbox.png")
            self.click(app, "tab_analysis")
            if app.view.compact:
                self.screenshot(app, "v3_compact_analysis.png")
                self.click(app, "tab_board")

    def test_selfplay_pause_resume_and_mode_change(self):
        with patch("engine.save_memory", return_value=True):
            app = self.app(mode="selfplay")
            self.wait_for(app, lambda: len(app.env.history_log) >= 4, timeout=8)
            self.click(app, "pause")
            count = len(app.env.history_log)
            for _ in range(12):
                self.pump(app)
                time.sleep(0.01)
            self.assertTrue(app.paused)
            self.assertEqual(len(app.env.history_log), count)
            self.screenshot(app, "v3_selfplay.png")
            self.click(app, "pause")
            self.wait_for(app, lambda: len(app.env.history_log) >= count + 2)
            self.click(app, "mode_play")
            self.click(app, "confirm")
            self.assertEqual(app.mode, "play")
            app.close()

    def test_error_retry_and_close_releases_worker(self):
        with patch("analysis_worker.get_alphago_analysis_live", side_effect=RuntimeError("test failure")):
            app = self.app()
            self.wait_for(app, lambda: bool(app.analysis["error"]))
        self.click(app, "retry")
        self.wait_for(app, lambda: not app.analysis["is_computing"])
        self.assertIsNone(app.analysis["error"])
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        self.pump(app)
        self.assertFalse(app.running)
        app.close()
        self.assertFalse(any(t.name.startswith("gomoku") for t in threading.enumerate()))

    def test_report_includes_final_move_and_missing_analysis(self):
        env = GomokuEnv()
        for x in range(4):
            env.step(x, 0, 50.0)
            env.step(x, 2, None)
        env.step(4, 0, 20.0)
        with TemporaryDirectory() as directory, patch.object(main, "__file__", str(Path(directory) / "main.py")):
            filename = main.generate_report(env.history_log, env.winner, 1)
            content = Path(filename).read_text(encoding="utf-8")
            self.assertIn("| 9 | 人类 | E1 | 20.0 |", content)
            self.assertIn("| 2 | AI | A3 | -- |", content)
            self.assertIn("人类玩家胜", content)


if __name__ == "__main__":
    unittest.main()
