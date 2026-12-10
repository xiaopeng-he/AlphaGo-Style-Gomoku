import os
if os.environ.get("GOMOKU_NATIVE_TEST") != "1":
    os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import pygame
import main
from auto_review import MistakePuzzle, ReviewResult
from env import GomokuEnv
from selfplay import play_renju_opening


class UITests(unittest.TestCase):
    def test_rule_proof_takes_precedence_over_model_odds(self):
        app = self.app()
        app.worker.cancel()
        app.analysis.update(is_computing=False, wdl_calibrated=True, wdl=(0.53, 0.01, 0.46))
        for tactic in ("win_now", "loss_next"):
            app.analysis["results"] = [{"tactic": tactic}]
            self.assertIsNone(app.black_wdl())
        app.analysis["results"] = [{"tactic": "mandatory_block"}]
        self.assertEqual(app.black_wdl(), (0.53, 0.01, 0.46))
        app.analysis["is_computing"] = True
        self.assertIsNone(app.black_wdl())

    def test_timed_renju_board_press_pause_and_timeout_claim(self):
        now = [0]
        with patch.object(main.time, "monotonic_ns", side_effect=lambda: now[0]), patch.object(main, "generate_report"):
            app = self.app(rules="renju", adjudication="manual", time_limit_ms=(10_000, 12_000))
            self.click(app, "tab_history")
            self.assertIsNone(app.view.controls["workspace_replay"])
            now[0] = 3_000_000_000
            self.place(app, (7, 7))
            clock = app.env.match_clock
            self.assertEqual((clock.remaining, clock.active, clock.next_seat), ([7000, 12000], 0, 1))
            now[0] = 5_000_000_000
            self.click(app, "clock_pause")
            self.assertEqual(app.match_times(), (5000, 12000))
            now[0] = 8_000_000_000
            self.assertEqual(app.match_times(), (5000, 12000))
            self.click(app, "clock_pause")
            self.click(app, "clock_press")
            self.pump(app)
            self.assertEqual((clock.active, clock.next_seat), (1, 0))
            now[0] = 20_000_000_000
            self.pump(app)
            self.click(app, "claim_timeout")
            self.assertEqual((app.env.winner, app.env.reason), (1, "timeout"))
            self.assertTrue(app.env.match_clock.paused)
            self.click(app, "workspace_replay")
            self.assertEqual(app.record.time_limit_ms, (10_000, 12_000))

    def app(self, opening_seed=42, **kwargs):
        app = main.GameApp(level=0, opening_seed=opening_seed, **kwargs)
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

    def test_difficulty_and_detailed_search_settings_reach_worker_and_persist(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "search.json"
            with patch.object(main.AnalysisWorker, "start") as search:
                app = self.app(profile="classical", search_preferences_path=path)
                self.click(app, "difficulty_medium")
                self.assertEqual(app.difficulty, "medium")
                self.assertEqual(search.call_args.args[2:4], (6, 0.3))
                self.assertEqual(search.call_args.kwargs["simulations"], 80)
                self.click(app, "advanced_menu")
                self.click(app, "search_picker")
                self.click(app, "search_depth_more")
                self.click(app, "search_simulations_more")
                self.click(app, "search_max_tree_depth_more")
                self.click(app, "search_seconds_more")
                self.assertEqual(search.call_args.args[2:4], (7, 0.5))
                self.assertEqual(search.call_args.kwargs["simulations"], 96)
                self.assertEqual(search.call_args.kwargs["max_tree_depth"], 1)
                self.assertTrue(search.call_args.kwargs["strict_depth"])
                self.assertEqual(main.load_search_preferences(path), {"level": 0, "difficulty": "medium", "overrides": {
                    "seconds": 0.5, "depth": 7, "simulations": 96, "max_tree_depth": 1}})
                self.click(app, "search_reset")
                self.assertEqual(app.search_settings, {"seconds": 0.3, "depth": 6, "simulations": 80, "max_tree_depth": None})
                self.click(app, "advanced_menu")
                self.click(app, "level_1")
                self.assertEqual(app.search_settings["seconds"], 1.5)
                self.assertEqual(app.difficulty, "medium")

    def test_installed_distilled_model_and_honest_missing_fallback(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            models = base / "models"
            models.mkdir()
            (models / "freestyle-distilled-pilot.onnx").touch()
            (models / "freestyle-light.onnx").touch()
            (models / "renju-light.onnx").touch()
            with patch("analysis_worker.install_model_directory", return_value=models), patch(
                    "analysis_worker.data_directory", return_value=base), patch.object(main.AnalysisWorker, "start") as search:
                app = self.app(profile="max", prefer_difficulty_model=True)
                self.assertEqual((app.difficulty, app.requested_model), ("medium", "distilled-pilot"))
                self.assertEqual(search.call_args.kwargs["profile"], "distilled-pilot")
                self.click(app, "difficulty_hard")
                self.assertEqual((app.requested_model, app.model_preference), ("distilled-large", "light"))
                self.assertIn("轻量版", app.model_button_label)
                self.assertIn("未安装", app.model_message)
                self.assertEqual(search.call_args.kwargs["profile"], "light")
                self.click(app, "advanced_menu")
                self.click(app, "model_picker")
                self.click(app, "model_select_classical")
                self.click(app, "difficulty_easy")
                self.assertEqual(app.requested_model, "classical")
                app.new_game(rules="renju")
                self.assertEqual((app.requested_model, app.model_preference), ("light", "light"))
                self.assertIn("轻量版", app.model_button_label)
                renju_start = self.app(rules="renju", profile="max", prefer_difficulty_model=True)
                self.assertEqual(renju_start.requested_model, "light")
                renju_start.new_game(rules="freestyle")
                self.assertEqual(renju_start.requested_model, "distilled-pilot")
                explicit = self.app(profile="distilled-pilot")
                self.assertEqual(explicit.requested_model, "distilled-pilot")
                explicit.new_game(rules="renju")
                self.assertNotIn(explicit.requested_model, main.DISTILLED_PROFILES)
                self.assertFalse(set(dict(explicit.model_options())) & set(main.DISTILLED_PROFILES))

    def test_max_tier_uses_verified_max_profile_and_stays_in_freestyle(self):
        with TemporaryDirectory() as directory:
            models = Path(directory)
            (models / "freestyle-distilled-large.onnx").touch()
            (models / "renju-light.onnx").touch()
            with patch("analysis_worker.install_model_directory", return_value=models), patch(
                    "analysis_worker.data_directory", return_value=models.parent), patch.object(main.AnalysisWorker, "start") as search:
                app = self.app(profile="max", difficulty="hard", prefer_difficulty_model=True, size=(640, 660))
                self.click(app, "difficulty_max")
                self.assertEqual((app.requested_model, app.model_preference), ("max", "distilled-large"))
                self.assertIn("未安装", app.model_message)
                (models / "freestyle-max.onnx").touch()
                app.start_analysis()
                self.assertEqual(search.call_args.kwargs["profile"], "max")
                self.assertEqual(search.call_args.kwargs["simulations"], 512)
                app.new_game(rules="renju")
                self.pump(app)
                self.assertEqual(app.active_difficulty, "hard")
                self.assertNotIn("difficulty_max", app.view.controls)
                self.assertEqual(app.requested_model, "light")
                app.new_game(rules="freestyle")
                self.assertEqual(app.requested_model, "max")

    def test_live_hint_then_review_the_position_before_the_winning_move(self):
        app = self.app(profile="classical")
        for move in ((3, 7), (10, 2), (4, 7), (10, 4), (5, 7), (10, 6), (6, 7), (10, 9)):
            self.assertTrue(app.make_move(move))
        self.wait_for(app, lambda: not app.analysis["is_computing"])
        self.click(app, "match_hint")
        self.assertIn("连成五子", app.match_hint_text)
        winning = app.hint_row["move"]
        with patch.object(main, "generate_report"):
            self.place(app, winning)
        self.assertTrue(app.env.game_over)
        self.click(app, "review_final_move")
        self.assertEqual(app.replay_cursor, 8)
        self.assertEqual(app.replay_env.board[winning], 0)
        self.assertTrue(app.env.game_over)
        self.click(app, "replay_study")
        self.wait_for(app, lambda: not app.replay_analysis.get("is_computing"))
        self.assertIn(f"实战下 {main.get_coord_str(*winning)}", app.replay_hint_text)
        self.assertIn("连成五子", app.replay_hint_text)
        self.click(app, "replay_prev")
        self.assertIsNone(app.replay_hint_row)

    def test_replay_analysis_uses_the_installed_student_and_custom_search_budget(self):
        app = self.app(profile="classical")
        app.model_preferences["freestyle"] = "distilled-pilot"
        app.search_overrides = {"seconds": 3, "depth": 8, "simulations": 224, "max_tree_depth": 6}
        app.review()
        self.pump(app)
        with patch.object(app.worker, "model_file", return_value=Path("freestyle-distilled-pilot.onnx")), \
                patch.object(app.worker, "start") as search:
            self.click(app, "replay_study")
        self.assertEqual(search.call_args.args[2:4], (8, 3))
        self.assertEqual(search.call_args.kwargs["profile"], "distilled-pilot")
        self.assertTrue(search.call_args.kwargs["allow_model"])
        self.assertTrue(search.call_args.kwargs["strict_depth"])
        self.assertEqual(search.call_args.kwargs["simulations"], 224)
        self.assertEqual(search.call_args.kwargs["max_tree_depth"], 6)

    def test_finished_human_game_becomes_a_private_retryable_practice_position(self):
        with TemporaryDirectory() as directory:
            book_path = Path(directory) / "practice-book.json"
            app = self.app(profile="classical", size=(640, 660), practice_book_path=book_path)
            played = (12, 12)
            block = (4, 4)
            moves = ((3, 7), (0, 4), (10, 10), (1, 4), (10, 11), (2, 4), (10, 12), (3, 4), played, block)
            with patch.object(main, "generate_report"):
                for move in moves:
                    self.assertTrue(app.make_move(move))
            self.assertTrue(app.env.game_over)
            self.assertEqual(app.env.winner, -1)
            self.assertEqual(app.post_game_state["status"], "running")
            live_actions = app.env.actions.copy()
            app.view.draw(app)
            self.click(app, "review_latest")
            self.assertEqual(app.workspace, "replay")
            self.assertTrue(app.replay_post_game)
            self.wait_for(app, lambda: app.post_game_state["status"] != "running")
            self.assertEqual(app.post_game_state["status"], "done")
            item = next(item for item in app.post_game_puzzles if item.cursor == 8)
            self.assertEqual((item.category, item.played_move, item.better_move), ("missed_block", played, block))
            app.seek(item.cursor)
            self.pump(app)
            self.click(app, "review_practice")
            self.assertEqual(app.workspace, "practice")
            self.assertIsNone(app.practice_attempt)
            self.assertEqual((app.practice_env.board[played], app.practice_env.board[block]), (0, 0))
            self.assertLess(app.view.controls["practice_back"].bottom, app.view.board_rect.top)
            with patch.object(app.view, "paragraph", wraps=app.view.paragraph) as paragraph:
                app.view.draw(app)
            before_attempt = " ".join(str(call.args[0]) for call in paragraph.call_args_list)
            self.assertNotIn("E5", before_attempt)
            self.assertNotIn("M13", before_attempt)

            self.place(app, played)
            self.assertEqual(app.practice_attempt, played)
            self.assertFalse(app.practice_book.solved(item.id))
            with patch.object(app.view, "paragraph", wraps=app.view.paragraph) as paragraph:
                app.view.draw(app)
            after_attempt = " ".join(str(call.args[0]) for call in paragraph.call_args_list)
            self.assertIn("实战 M13", after_attempt)
            self.assertIn("建议 E5", after_attempt)
            self.click(app, "practice_retry")
            self.assertIsNone(app.practice_attempt)
            self.place(app, block)
            self.assertTrue(main.PracticeBook(book_path).solved(item.id))
            with patch.object(app.view, "paragraph", wraps=app.view.paragraph) as paragraph:
                app.view.draw(app)
            self.assertTrue(any("答对了 E5" in str(call.args[0]) for call in paragraph.call_args_list))
            self.click(app, "practice_back")
            self.assertEqual((app.workspace, app.replay_cursor), ("replay", item.cursor))
            self.assertEqual(app.env.actions, live_actions)
            self.assertEqual(app.record.actions, live_actions)
            self.assertEqual(app.replay_env.board[block], 0)

            app.new_game()
            self.pump(app)
            self.click(app, "workspace_practice")
            self.assertIn(item.id, [entry.id for entry in app.practice_items])
            self.assertFalse(app.env.actions)
            self.click(app, "review_latest")
            self.assertEqual(app.record.actions, live_actions)
            self.assertTrue(app.replay_post_game)
            self.assertFalse(app.env.actions)

    def test_practice_progress_and_next_unsolved_skip_completed_and_wrap(self):
        app = self.app(profile="classical", size=(640, 660))
        env = GomokuEnv()
        for move in ((3, 7), (0, 4), (10, 10), (1, 4), (10, 11), (2, 4), (10, 12), (3, 4)):
            self.assertTrue(env.step(*move))
        record = main.GameRecord.from_env(env)
        first = MistakePuzzle("first", 8, 9, 1, (12, 12), ((4, 4),), "missed_block",
                              "对手下一手有五连。你该堵在哪里？", "封住这个点就能化解威胁。", (4, 4), record)
        second, third = replace(first, id="second"), replace(first, id="third")
        app.practice_book.add_review(ReviewResult((first, second, third), 3, 3))
        app.practice_book.mark_attempt(second.id, True)
        app.practice_workspace(first)
        with patch.object(app.view, "text", wraps=app.view.text) as text:
            self.pump(app)
        self.assertTrue(any("已完成 1/3 · 待练 2 · 本题已答 0 次" == call.args[0]
                            for call in text.call_args_list))
        controls = app.view.controls
        self.assertLess(controls["practice_unsolved"].bottom, app.view.board_rect.top)
        self.click(app, "practice_unsolved")
        self.assertEqual(app.practice_item.id, third.id)
        self.click(app, "practice_unsolved")
        self.assertEqual(app.practice_item.id, first.id)
        self.place(app, (4, 4))
        self.click(app, "practice_unsolved")
        self.assertEqual(app.practice_item.id, third.id)
        self.assertIsNone(app.view.controls["practice_unsolved"])

        app.view.resize((1160, 820))
        self.pump(app)
        self.click(app, "practice_prev")
        self.assertEqual(app.practice_item.id, second.id)
        self.assertFalse(app.view.controls["practice_unsolved"].colliderect(app.view.board_rect))
        self.click(app, "practice_unsolved")
        self.assertEqual(app.practice_item.id, third.id)
        self.place(app, (4, 4))
        self.assertIsNone(app.view.controls["practice_unsolved"])
        self.assertTrue(all(app.practice_book.solved(item.id) for item in (first, second, third)))

    def test_replay_suggestion_changes_only_the_selected_variation(self):
        app = self.app(profile="classical", size=(640, 660))
        self.assertTrue(app.make_move((7, 7)))
        self.assertTrue(app.make_move((8, 8)))
        live_board = app.env.board.copy()
        live_actions = app.env.actions.copy()
        app.review(cursor=1)
        app.replay_analysis = {"results": [{"move": (7, 7)}], "is_computing": False}
        app.act("replay_try")
        self.assertIsNone(app.replay_branch)
        self.pump(app)
        self.assertNotIn("replay_try", app.view.controls)
        self.assertLess(app.view.controls["replay_study"].bottom, app.view.controls["record_import"].top)
        self.click(app, "replay_study")
        self.wait_for(app, lambda: not app.replay_analysis.get("is_computing"))
        first = app.replay_suggestion_move
        self.assertIsNotNone(first)
        self.assertLess(app.view.controls["replay_study"].right, app.view.controls["replay_try"].left)
        self.click(app, "replay_try")
        branch = app.replay_branch
        self.assertEqual(branch.base, 1)
        self.assertEqual(branch.actions[0]["move"], list(first))
        self.assertEqual(app.replay_env.board[first], -1)
        self.assertIsNone(app.replay_suggestion_move)
        self.place(app, (0, 0))
        self.assertEqual(branch.actions[1]["move"], [0, 0])

        app.view.resize((1160, 820))
        self.pump(app)
        self.assertLess(app.view.controls["replay_study"].bottom, app.view.controls["record_import"].top)
        self.click(app, "replay_study")
        self.wait_for(app, lambda: not app.replay_analysis.get("is_computing"))
        second = app.replay_suggestion_move
        self.assertIsNotNone(second)
        self.click(app, "replay_try")
        self.assertIs(app.replay_branch, branch)
        self.assertEqual(branch.actions[2]["move"], list(second))
        self.click(app, "variation_exit")
        self.assertIsNone(app.replay_branch)
        self.assertEqual(app.replay_env.board[first], 0)
        self.assertEqual(app.record.actions, live_actions)
        self.assertEqual(app.env.actions, live_actions)
        np.testing.assert_array_equal(app.env.board, live_board)

    def test_model_menu_switches_rule_matched_models_during_a_game(self):
        class Predictor:
            metadata = {"calibration": "unvalidated"}

            def __init__(self, path, rules, profile, provider):
                loaded.append((path.name, rules, profile))

            def predict(self, board, player, mask, last_move):
                return mask.astype(float) / mask.sum(), (0.4, 0.2, 0.4)

        loaded = []
        with TemporaryDirectory() as directory:
            base = Path(directory)
            model_dir = base / "models"
            model_dir.mkdir()
            for filename in ("freestyle-light.onnx", "freestyle-large.onnx", "renju-light.onnx"):
                (model_dir / filename).touch()
            with patch("analysis_worker.data_directory", return_value=base), patch("analysis_worker.OnnxModel", Predictor):
                app = self.app()
                self.wait_for(app, lambda: app.analysis.get("model_profile") == "light")
                self.place(app, (7, 7))
                self.wait_for(app, lambda: app.human_turn and len(app.env.history_log) == 2)
                board = app.env.board.copy()
                self.click(app, "advanced_menu")
                self.click(app, "model_picker")
                self.assertIn("model_select_large", app.view.controls)
                self.assertNotIn("model_select_max", app.view.controls)
                self.click(app, "model_select_large")
                self.wait_for(app, lambda: app.analysis.get("model_profile") == "large")
                np.testing.assert_array_equal(app.env.board, board)
                self.assertEqual(app.model_preference, "large")
                self.assertEqual(loaded[-1], ("freestyle-large.onnx", "freestyle", "large"))
                self.click(app, "advanced_menu")
                self.click(app, "model_picker")
                self.place(app, (7, 8))
                self.assertFalse(app.view.model_menu)
                np.testing.assert_array_equal(app.env.board, board)
                app.new_game(rules="renju")
                self.assertEqual(app.model_preference, "light")
                self.assertNotIn("large", dict(app.model_options()))
                app.new_game(rules="freestyle")
                self.assertEqual(app.model_preference, "large")

    def test_missing_max_is_visible_while_light_remains_selectable(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            models = base / "models"
            models.mkdir()
            (models / "freestyle-light.onnx").touch()
            with patch("analysis_worker.data_directory", return_value=base), patch(
                    "analysis_worker.install_model_directory", return_value=models), patch(
                    "analysis_worker.OnnxModel", side_effect=ValueError("test model")):
                app = self.app(profile="max")
                self.assertEqual(app.model_button_label, "Max 缺失")
                self.assertIn("freestyle-max.onnx", app.model_message)
                self.assertEqual(app.model_preference, "light")
                self.click(app, "advanced_menu")
                self.click(app, "model_picker")
                self.assertIsNotNone(app.view.controls["open_model_folder"])
                self.click(app, "model_select_light")
                self.assertEqual(app.requested_model, "light")
                self.wait_for(app, lambda: "不可用" in app.model_message)
                self.assertEqual(app.model_button_label, "经典引擎")

    def test_max_uses_fast_human_hints_and_neural_computer_turn(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "freestyle-max.onnx"
            model.touch()
            app = self.app(profile="max", model_path=model)
            self.assertTrue(app.analysis["fast_hints"])
            with patch.object(app.worker, "start") as search:
                self.assertTrue(app.make_move((7, 7)))
                self.assertFalse(app.analysis["fast_hints"])
                self.assertTrue(search.call_args.kwargs["allow_model"])
                self.assertEqual(search.call_args.kwargs["profile"], "max")
                self.assertTrue(app.make_move((7, 8)))
                self.assertTrue(app.analysis["fast_hints"])
                self.assertFalse(search.call_args.kwargs["allow_model"])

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
        self.click(app, "advanced_menu")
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

    def test_board_focus_and_five_analysis_candidates_in_minimum_window(self):
        with patch.object(main.AnalysisWorker, "start"):
            app = self.app(profile="classical")
            app.view.resize((640, 660))
            app.view.draw(app)
            normal_board = app.view.board_rect.width
            self.click(app, "board_focus")
            self.assertTrue(app.view.board_focus)
            self.assertGreater(app.view.board_rect.width, normal_board + 100)
            self.assertNotIn("advanced_menu", app.view.controls)
            app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f))
            self.pump(app)
            self.assertEqual(app.view.board_rect.width, normal_board)
            self.assertIsNotNone(app.view.controls["advanced_menu"])

            rows = [{"move": (row, 7), "win_rate": 60.0 - row} for row in range(5)]
            app.analysis.update(results=rows, is_computing=False)
            self.click(app, "tab_analysis")
            candidates = [app.view.controls[f"candidate_{row}"] for row in range(5)]
            self.assertLessEqual(candidates[-1].bottom, app.view.side.bottom - 24)
            self.assertTrue(all(left.bottom <= right.top for left, right in zip(candidates, candidates[1:])))
            self.click(app, "candidate_4")
            self.assertEqual(app.view.compact_tab, "board")
            self.assertEqual(app.preview_move, rows[4]["move"])
            self.assertFalse(app.env.actions)
            app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            self.assertTrue(app.running)
            self.assertIsNone(app.preview_move)

    def test_reopen_resumes_saved_game_or_confirms_replacement(self):
        with TemporaryDirectory() as directory, patch.object(main.AnalysisWorker, "start"):
            path = Path(directory) / "match-session.json"
            previous = main.GameApp(level=0, profile="classical", match_session_path=path)
            try:
                for move in ((2, 3), (4, 5)):
                    self.assertTrue(previous.make_move(move))
                saved = path.read_bytes()
            finally:
                previous.close()

            app = self.app(profile="classical", match_session_path=path)
            self.pump(app)
            self.assertFalse(app.env.actions)
            self.assertFalse(app.analysis["is_computing"])
            self.place(app, (0, 0))
            self.assertIsNotNone(app.pending_action)
            self.click(app, "cancel")
            self.assertEqual(path.read_bytes(), saved)
            self.click(app, "resume_match")
            self.assertEqual((app.env.board[2, 3], app.env.board[4, 5]), (1, -1))
            self.assertEqual(app.match_actors, [0, 1])
            self.place(app, (4, 5))
            self.assertEqual(app.notice, "这个交叉点已有棋子。")
            self.assertEqual(path.read_bytes(), saved)
            self.place(app, (2, 4))
            self.assertNotEqual(path.read_bytes(), saved)
            self.click(app, "undo")
            self.assertEqual(app.env.board[2, 4], 0)
            self.click(app, "new")
            self.click(app, "confirm")
            self.assertFalse(app.env.actions)
            self.assertIsNone(main.MatchSessionStore(path).load())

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

    def test_renju_swap_changes_color_but_preserves_seat_and_undo(self):
        app = self.app(rules="renju")
        board = app.view.board_rect.copy()
        self.place(app, (0, 0))
        self.assertFalse(app.env.history_log)
        self.place(app, (7, 7))
        self.wait_for(app, lambda: app.env.phase == "swap" and len(app.env.history_log) == 2)
        self.assertTrue(app.human_turn)
        self.assertEqual(app.view.board_rect, board)
        self.click(app, "swap_yes")
        self.assertEqual(app.human_color, -1)
        self.assertEqual(app.env.history_log[-1]["player"], 1)
        self.assertEqual(app.view.board_rect, board)
        self.click(app, "undo")
        self.assertEqual(app.env.phase, "swap")
        self.assertEqual(app.human_color, 1)
        self.assertEqual(len(app.env.history_log), 2)

    def test_ultra_ranks_the_white_sixth_after_either_opening_branch(self):
        from engine import sample_renju_opening_action

        class Predictor:
            def predict_batch(self, boards, players, masks, last_moves):
                self.boards, self.players, self.masks, self.last = boards, players, masks, last_moves
                wdl = np.tile([0.8, 0.1, 0.1], (8, 1))
                wdl[3] = [0.05, 0.1, 0.85]
                return None, wdl

        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "renju-ultra.onnx"
            checkpoint.touch()
            for offer in (0.0, 1.0):
                with self.subTest(offer=offer):
                    app = self.app(rules="renju", profile="ultra", model_path=checkpoint)
                    rng = np.random.default_rng(7)
                    while not (app.env.phase == "place" and len(app.env.history_log) == 5):
                        self.assertTrue(app.apply_match_action(sample_renju_opening_action(app.env, rng, offer)))
                    self.assertEqual(any(a["kind"] == "select" for a in app.env.actions), bool(offer))
                    app.computer_seat = app.env.actor
                    before = app.env.board.copy()
                    predictor = Predictor()
                    with patch.object(app.worker, "load_model", return_value=(predictor, None)):
                        app.tick()
                        self.assertEqual(len(app.env.history_log), 5)
                        self.assertTrue(app.analysis["is_computing"])
                        app.worker.future.result(timeout=5)
                        app.tick()
                    self.assertEqual(len(app.env.history_log), 6)
                    self.assertEqual(app.env.last_move, tuple(predictor.last[3]))
                    self.assertTrue(np.all(predictor.players == 1))
                    self.assertEqual(len({tuple(p) for p in predictor.last}), 8)
                    for board, move, mask in zip(predictor.boards, predictor.last, predictor.masks):
                        changes = np.argwhere(board != before)
                        np.testing.assert_array_equal(changes, [move])
                        self.assertEqual(board[tuple(move)], -1)
                        self.assertFalse(mask.reshape(15, 15)[tuple(move)])

    def test_cancelled_ultra_sixth_is_discarded_and_model_error_uses_sampled_move(self):
        from analysis_worker import AnalysisWorker

        worker = AnalysisWorker("ultra")
        self.addCleanup(worker.close)
        entered, release = threading.Event(), threading.Event()

        def wait_for_cancel(*_):
            entered.set()
            release.wait(3)
            return None, None

        moves = [(3, 3), (7, 9)]
        board = np.zeros((15, 15), dtype=np.int8)
        with patch.object(worker, "load_model", side_effect=wait_for_cancel):
            worker.start_white_sixth(board, moves)
            self.assertTrue(entered.wait(2))
            worker.cancel()
            release.set()
            worker.future.result(timeout=5)
            self.assertIsNone(worker.poll())
        with patch.object(worker, "load_model", side_effect=RuntimeError("test load failure")):
            worker.start_white_sixth(board, moves)
            worker.future.result(timeout=5)
            result = worker.poll()
            self.assertEqual(result["opening_action"], {"kind": "move", "move": moves[0]})
            self.assertIn("test load failure", result["model_error"])

    def test_ultra_compares_keep_and_swap_for_the_actual_seat(self):
        from engine import sample_renju_opening_action

        class Predictor:
            metadata = {"opening_wdl_schema": "renju-swap-wdl-v1"}

            def predict(self, board, color, mask, last):
                self.call = board, color, mask, last
                return None, (0.1, 0.2, 0.7)

        with TemporaryDirectory() as folder:
            path = Path(folder) / "renju-ultra.onnx"
            path.touch()
            app = self.app(rules="renju", profile="ultra", model_path=path)
            rng = np.random.default_rng(91)
            for stage in range(1, 6):
                with self.subTest(stage=stage):
                    self.assertTrue(app.apply_match_action(sample_renju_opening_action(app.env, rng, 0)))
                    actor, color = app.env.actor, app.env.current_player
                    app.computer_seat = actor
                    before = app.env.board.copy()
                    predictor = Predictor()
                    with patch.object(app.worker, "load_model", return_value=(predictor, None)), \
                         patch.object(main, "sample_renju_opening_action", return_value={"kind": "swap", "swap": False}):
                        app.tick()
                        self.assertTrue(app.analysis["is_computing"])
                        app.worker.future.result(timeout=5)
                        app.tick()
                    self.assertEqual(app.env.actions[-1], {"kind": "swap", "swap": True})
                    self.assertEqual(app.env.seat_for_color(-color), actor)
                    self.assertNotEqual(app.env.actor, actor)
                    board, used_color, mask, last = predictor.call
                    self.assertEqual((used_color, last), (color, app.env.last_move))
                    np.testing.assert_array_equal(board, before)
                    expected = [app.env.can_place(*divmod(i, 15)) for i in range(225)]
                    np.testing.assert_array_equal(mask, expected)

    def test_renju_board_click_explains_the_required_swap_before_placement(self):
        app = self.app(rules="renju", profile="classical")
        for i, point in enumerate(((7, 7), (8, 6), (7, 9))):
            if i:
                self.assertTrue(app.apply_match_action({"kind": "swap", "swap": False}))
            self.assertTrue(app.apply_match_action({"kind": "move", "move": point}))
        app.computer_seat = app.env.seat_for_color(1)
        self.pump(app)
        self.assertIn("「保留颜色」", app.opening_prompt)
        self.place(app, (6, 6))
        self.assertEqual(len(app.env.history_log), 3)
        self.assertEqual(app.notice, "当前需要先选择开局操作。")
        self.click(app, "swap_no")
        self.assertIsNone(app.notice)
        self.assertIn("7 × 7", app.opening_prompt)
        self.place(app, (6, 6))
        self.assertEqual(len(app.env.history_log), 4)
        self.assertEqual(app.env.board[6, 6], -1)

    def test_v3_workbench_keeps_original_board_geometry_and_simple_controls(self):
        app = self.app(profile="classical")
        self.assertGreaterEqual(app.view.board_rect.width, 580)
        self.assertEqual(app.view.board_rect.width, app.view.board_rect.height)
        self.assertGreaterEqual(app.view.side.width, 320)
        expected = {"workspace_match", "workspace_lesson", "workspace_replay", "workspace_practice",
                    "mode_play", "mode_selfplay", "undo", "new", "ai_black", "ai_white",
                    "numbers", "advanced_menu", "tab_analysis", "tab_history", "tab_sandbox"}
        self.assertTrue(expected <= app.view.controls.keys())
        self.assertNotIn("swap_yes", app.view.controls)
        board = app.view.board_rect
        red, green, blue = app.view.screen.get_at((board.centerx + 8, board.top + 18))[:3]
        self.assertGreater(red, green)
        self.assertGreater(green - blue, 35)
        self.click(app, "advanced_menu")
        self.assertTrue({"rules_freestyle", "rules_renju", "level_0", "level_1", "level_2",
                         "model_picker", "search_picker"} <= app.view.controls.keys())
        self.click(app, "rules_renju")
        self.assertEqual(app.env.rules, "renju")
        self.assertIn("H8", app.opening_prompt)
        self.click(app, "workspace_lesson")
        self.assertEqual(app.lesson.title, "白棋长连")
        self.click(app, "workspace_match")
        self.assertEqual(app.env.rules, "renju")

    def test_max_compares_white_sixth_for_final_swap_and_reports_actual_choice(self):
        class Predictor:
            metadata = {}

            def predict_batch(self, boards, colors, masks, last):
                self.choices = len(boards)
                np.testing.assert_array_equal(colors, np.ones(8))
                return None, np.tile([0.7, 0.1, 0.2], (8, 1))

        with TemporaryDirectory() as folder:
            path = Path(folder) / "renju-max.onnx"
            path.touch()
            app = self.app(rules="renju", profile="max", model_path=path)
            for i, point in enumerate(((7, 7), (8, 6), (7, 9), (6, 6), (5, 6))):
                if i:
                    self.assertTrue(app.apply_match_action({"kind": "swap", "swap": False}))
                self.assertTrue(app.apply_match_action({"kind": "move", "move": point}))
            actor = app.env.actor
            app.computer_seat = actor
            predictor = Predictor()
            with patch.object(app.worker, "load_model", return_value=(predictor, None)):
                app.tick()
                app.worker.future.result(timeout=5)
                app.tick()
            self.assertEqual(predictor.choices, 8)
            self.assertEqual(app.env.actions[-1], {"kind": "swap", "swap": True})
            self.assertIn("电脑执黑棋，你执白棋", app.computer_swap_notice)
            self.assertTrue(app.human_turn)
            self.assertTrue(app.make_move((10, 9)))
            self.assertEqual(app.computer_swap_notice, "")

    def test_ultra_reports_loading_and_accepts_ui_events_while_waiting(self):
        entered, release = threading.Event(), threading.Event()

        def load(*args, **kwargs):
            entered.set()
            release.wait(5)
            return type("LegacyPredictor", (), {"metadata": {}})()

        with TemporaryDirectory() as folder:
            model_path = Path(folder) / "renju-ultra.onnx"
            model_path.touch()
            app = self.app(rules="renju", profile="ultra", model_path=model_path)
            with patch("analysis_worker.OnnxModel", side_effect=load):
                try:
                    self.place(app, (7, 7))
                    self.assertTrue(entered.wait(3))
                    app.tick()
                    self.assertEqual(app.status_text, "电脑正在加载模型")
                    self.place(app, (6, 6))
                    self.assertIn("轮到你", app.notice)
                    self.assertEqual(len(app.env.history_log), 1)
                finally:
                    release.set()
                    app.worker.future.result(timeout=5)
                app.tick()
                self.assertEqual(app.env.actions[1]["kind"], "swap")
                self.assertFalse(app.analysis["model_loading"])

    def test_renju_selfplay_restart_draws_new_legal_opening(self):
        seed = 93
        app = self.app(mode="selfplay", rules="renju", opening_seed=seed)
        reference_rng = np.random.default_rng(seed)
        layouts = set()
        for round_number in range(1, 7):
            expected = GomokuEnv(rules="renju")
            play_renju_opening(expected, reference_rng, 0.15)
            while app.env.opening:
                prior = len(app.env.actions)
                self.pump(app)
                self.assertEqual(len(app.env.actions), prior + 1)
            self.assertEqual(app.env.actions, expected.actions)
            self.assertEqual(app.env.history_log[0]["move"], (7, 7))
            self.assertEqual(len(app.env.history_log), 6)
            layouts.add(app.env.board.tobytes())
            self.assertTrue(app.apply_match_action({"kind": "pass"}))
            self.assertTrue(app.apply_match_action({"kind": "pass"}))
            self.assertEqual(app.counts[0], round_number)
            app.next_game_at = time.perf_counter()
            self.pump(app)
            self.assertTrue(app.env.opening)
            self.assertFalse(app.env.actions)
        self.assertGreater(len(layouts), 1)

    def test_replay_import_export_preserves_live_match(self):
        with TemporaryDirectory() as folder, patch.object(main, "__file__", str(Path(folder) / "main.py")):
            app = self.app()
            self.assertEqual(app.index_history, [None])
            self.place(app, (7, 7))
            self.wait_for(app, lambda: len(app.env.actions) >= 2)
            live = app.env.board.copy()
            path = app.export_game("json")
            self.assertTrue(path.is_file())
            self.assertTrue(app.open_record(path))
            self.pump(app)
            self.click(app, "replay_first")
            self.assertEqual(app.replay_cursor, 0)
            self.assertFalse(app.replay_env.board.any())
            np.testing.assert_array_equal(app.env.board, live)
            self.click(app, "replay_last")
            np.testing.assert_array_equal(app.replay_env.board, live)
            self.assertIn("GM[4]", app.export_game("sgf").read_text(encoding="utf-8"))
            self.click(app, "workspace_match")
            np.testing.assert_array_equal(app.env.board, live)

    def test_lesson_starts_with_rule_difference_and_saves_progress(self):
        with TemporaryDirectory() as folder, patch.object(main, "__file__", str(Path(folder) / "main.py")):
            app = self.app()
            self.click(app, "workspace_lesson")
            self.assertEqual(app.lesson.title, "白棋长连")
            self.click(app, "lesson_hint")
            self.assertTrue(app.lesson_hint)
            self.place(app, app.lesson.lesson.targets[0])
            self.assertTrue(app.lesson.solved)
            self.assertTrue((Path(folder) / "lesson-progress.json").is_file())
            self.click(app, "lesson_next")
            self.assertEqual(app.lesson.title, "黑棋长连")
            self.assertFalse(app.env.board.any())

    def test_manual_claim_requires_player_confirmation(self):
        with patch.object(main, "generate_report"):
            app = self.app(rules="renju", adjudication="manual")
            for index, point in enumerate(((7, 7), (7, 8), (8, 9), (10, 10), (3, 3), (14, 14))):
                if index:
                    app.env.apply_action({"kind": "swap", "swap": False})
                self.assertTrue(app.env.step(*point))
            for line, response in enumerate(((14, 0), (12, 2), (13, 4), (11, 6))):
                self.assertTrue(app.env.step(0, line))
                self.assertTrue(app.env.step(*response))
            app.start_analysis()
            self.pump(app)
            self.place(app, (0, 4))
            self.assertTrue(app.post_move_claim)
            self.assertFalse(app.env.game_over)
            self.click(app, "claim_five")
            self.assertEqual((app.env.winner, app.env.reason), (1, "five"))
            self.assertEqual(app.env.actions[-1]["kind"], "claim")

    def test_replay_timeline_and_variation_are_detached_and_exported(self):
        with TemporaryDirectory() as folder, patch.object(main, "__file__", str(Path(folder) / "main.py")):
            app = self.app()
            self.place(app, (7, 7))
            self.wait_for(app, lambda: len(app.env.actions) == 2)
            live = app.env.board.copy()
            self.click(app, "tab_history")
            self.click(app, "workspace_replay")
            bar = app.view.replay_timeline
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(bar.left + 1, bar.centery), button=1))
            self.pump(app)
            self.assertTrue(app.scrubbing)
            self.assertEqual(app.replay_cursor, 0)
            pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(bar.centerx, bar.centery), rel=(0, 0), buttons=(1, 0, 0)))
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=bar.center, button=1))
            self.pump(app)
            self.assertEqual(app.replay_cursor, 1)
            self.assertFalse(app.scrubbing)
            self.click(app, "variation_start")
            self.place(app, (4, 4))
            self.assertEqual(int(app.replay_env.board[4, 4]), -1)
            self.click(app, "variation_undo")
            self.assertEqual(int(app.replay_env.board[4, 4]), 0)
            self.place(app, (4, 4))
            path = app.export_game("json")
            self.assertTrue(app.open_record(path))
            self.assertEqual(app.record.variation_position(0).last_move, (4, 4))
            np.testing.assert_array_equal(app.env.board, live)


if __name__ == "__main__":
    unittest.main()
