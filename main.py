# ==============================================================================
#    ___   __      __       __             _____     ____        __         
#   / _ | / /___  / /  ___ / /  ___  ___  / __/ /_  __\ \  __ __/ /__       
#  / __ |/ / / / / _ \/ _ `/ _ \/ _ \/___/\ \/ __/ / -_)_\ \/ // / / -_)      
# /_/ |_/_/_/ /_/_//_/\_,_/_//_/\___/   /___/\__/  \__//_/\_, /_/\__/       
#                                                        /___/              
# ==============================================================================
# Project: AlphaGo-Style 五子棋对弈平台 (AlphaGo-Style Gomoku Platform)
# Author:  xiaopeng_he
# Contact: he_xp815@hotmail.com1

# 
# Copyright (c) 2026 he_xp815. All rights reserved.
# 本系统架构受版权保护。保留原作者署名权，禁止恶意抹除或篡改核心版权信息。
# ==============================================================================
import pygame
import argparse
import datetime
import time
import os
from env import GomokuEnv
from analysis_worker import AnalysisWorker
from desktop_ui import MatchView
from app_paths import data_directory

X_AXIS_CHARS = "ABCDEFGHIJKLMNO"
Y_AXIS_CHARS = [str(i) for i in range(1, 16)]
LEVELS = (("快速", 4, 0.3), ("标准", 6, 1.5), ("竞技", 10, 5.0))

def get_coord_str(x, y):
    return f"{X_AXIS_CHARS[x]}{Y_AXIS_CHARS[y]}"

def generate_report(history_log, winner, human_color):
    filename = str(data_directory(__file__) / f"match_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.md")
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("# 五子棋对局记录\n\n")
        f.write(f"- **对局时间：** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if winner == human_color: result = "人类玩家胜"
        elif winner == -human_color: result = "AI 胜"
        else: result = "平局"
        f.write(f"- **对局结果：** {result}\n\n")
        f.write("自由五子棋：五连或长连获胜，无禁手。\n\n")
        f.write("AI 优势指数来自启发式评分，并非统计胜率；未完成分析的局面记为 --。\n\n")
        f.write("| 手数 | 执子 | 坐标 | 落子前 AI 优势指数 |\n")
        f.write("|---|---|---|---|\n")
        for i, action in enumerate(history_log, 1):
            player_str = "人类" if action['player'] == human_color else "AI"
            coord = get_coord_str(*action['move'])
            value = action['win_rate_before_move']
            index = "--" if value is None else f"{value:.1f}"
            f.write(f"| {i} | {player_str} | {coord} | {index} |\n")
    print(f"\n[系统通知] 赛后复盘分析已生成：{filename}")
    return filename

class GameApp:
    levels = LEVELS

    def __init__(self, mode="play", ai_color=-1, level=2, size=(1160, 820)):
        pygame.init()
        self.mode, self.ai_color, self.level = mode, ai_color, level
        self.human_color = -ai_color
        self.env = GomokuEnv()
        self.worker = AnalysisWorker()
        self.view = MatchView(size)
        self.clock = pygame.time.Clock()
        self.running = True
        self.paused = False
        self.show_numbers = False
        self.hover_move = None
        self.preview_move = None
        self.pending_action = None
        self.index_history = [50.0]
        self.history_scroll = 0
        self.counts = {1: 0, -1: 0, 0: 0}
        self.next_game_at = None
        self.notice = None
        self.search_started = time.perf_counter()
        self.analysis = {}
        self.start_analysis()

    @property
    def human_turn(self):
        return self.mode == "play" and not self.env.game_over and self.env.current_player == self.human_color

    @property
    def can_undo(self):
        return self.mode == "play" and any(action["player"] == self.human_color for action in self.env.history_log)

    @property
    def search_elapsed(self):
        if self.analysis["is_computing"]:
            return time.perf_counter() - self.search_started
        rows = self.analysis["results"]
        return rows[0].get("elapsed", 0) if rows else 0

    @property
    def status_text(self):
        if self.analysis["error"]:
            return "分析失败，请重试"
        if self.env.game_over:
            if self.env.winner == 0:
                return "本局和棋"
            side = "黑棋" if self.env.winner == 1 else "白棋"
            who = side if self.mode == "selfplay" else "电脑" if self.env.winner == self.ai_color else "你"
            return f"{who}获胜 · {side}"
        if self.paused:
            return "自对弈已暂停"
        side = "黑棋" if self.env.current_player == 1 else "白棋"
        if self.human_turn:
            return f"轮到你 · {side}"
        return f"电脑思考中 · {side}"

    def start_analysis(self):
        _, depth, seconds = LEVELS[self.level]
        self.preview_move = None
        self.search_started = time.perf_counter()
        self.analysis = {"results": [], "is_computing": not self.env.game_over and not self.paused,
                         "live_depth": 0, "target_depth": depth, "live_focus_move": None, "error": None}
        if self.env.game_over or self.paused:
            self.worker.cancel()
            return
        if self.human_turn:
            seconds = min(seconds, 1.0)
        self.worker.start(self.env.board, self.env.current_player, depth, seconds,
                          diversity=self.mode == "selfplay", persist=self.mode == "selfplay")

    def ai_index(self):
        rows = self.analysis["results"]
        if not rows or rows[0].get("depth", 0) == 0:
            return None
        value = rows[0]["win_rate"]
        return value if self.env.current_player == self.ai_color else 100 - value

    def new_game(self, ai_color=None, mode=None):
        self.worker.cancel()
        if ai_color is not None:
            self.ai_color = ai_color
            self.human_color = -ai_color
        if mode is not None:
            self.mode = mode
        self.env = GomokuEnv()
        self.paused = False
        self.pending_action = None
        self.index_history = [50.0]
        self.history_scroll = 0
        self.next_game_at = None
        self.hover_move = None
        self.notice = None
        self.start_analysis()

    def request_new(self, **settings):
        if self.env.history_log and not self.env.game_over:
            self.pending_action = settings
        else:
            self.new_game(**settings)

    def undo(self):
        if not self.can_undo:
            return
        steps = 1 if self.env.history_log[-1]["player"] == self.human_color else 2
        self.env.undo(steps)
        self.index_history = [50.0] + [
            move["win_rate_before_move"] for move in self.env.history_log
            if move["win_rate_before_move"] is not None]
        self.history_scroll = 0
        self.start_analysis()

    def make_move(self, move):
        value = self.ai_index()
        if not self.env.step(*move, value):
            return False
        self.history_scroll = 0
        if value is not None:
            self.index_history.append(value)
        if self.env.game_over:
            terminal = 50.0 if self.env.winner == 0 else 100.0 if self.env.winner == self.ai_color else 0.0
            self.index_history.append(terminal)
            if self.mode == "selfplay":
                self.counts[self.env.winner] += 1
                self.next_game_at = time.perf_counter() + 1.5
            else:
                try:
                    generate_report(self.env.history_log, self.env.winner, self.human_color)
                except OSError as exc:
                    self.notice = f"报告未保存：{exc}"
        self.start_analysis()
        return True

    def toggle_pause(self):
        if self.mode == "selfplay":
            self.paused = not self.paused
            self.start_analysis()

    def act(self, action):
        if self.pending_action is not None:
            if action == "confirm":
                self.new_game(**self.pending_action)
            elif action == "cancel":
                self.pending_action = None
            return
        if action == "new":
            self.request_new()
        elif action == "undo":
            self.undo()
        elif action in ("ai_black", "ai_white") and self.mode == "play":
            color = 1 if action == "ai_black" else -1
            if color != self.ai_color:
                self.request_new(ai_color=color)
        elif action.startswith("mode_"):
            mode = action[5:]
            if mode != self.mode:
                self.request_new(mode=mode)
        elif action.startswith("level_"):
            level = int(action[-1])
            if level != self.level:
                self.level = level
                self.start_analysis()
        elif action == "numbers":
            self.show_numbers = not self.show_numbers
        elif action.startswith("tab_"):
            tab = action[4:]
            if self.view.compact:
                self.view.compact_tab = tab
            else:
                self.view.tab = tab
        elif action == "pause":
            self.toggle_pause()
        elif action.startswith("retry"):
            self.paused = False
            self.start_analysis()
        elif action.startswith("candidate_"):
            index = int(action.split("_")[1])
            if index < len(self.analysis["results"]):
                self.preview_move = self.analysis["results"][index]["move"]

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.VIDEORESIZE:
            self.view.resize(event.size)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.pending_action is not None:
                    self.pending_action = None
                else:
                    self.running = False
            elif self.pending_action is not None:
                if event.key == pygame.K_RETURN:
                    self.act("confirm")
            elif event.key == pygame.K_BACKSPACE:
                self.undo()
            elif event.key == pygame.K_n:
                self.request_new()
            elif event.key == pygame.K_SPACE:
                self.toggle_pause()
        elif event.type == pygame.MOUSEWHEEL:
            if self.view.side.collidepoint(pygame.mouse.get_pos()):
                self.history_scroll = max(0, self.history_scroll + event.y * 3)
        elif event.type == pygame.MOUSEMOTION:
            self.hover_move = self.view.move_at(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for action, rect in self.view.controls.items():
                if rect is not None and rect.collidepoint(event.pos):
                    self.act(action)
                    return
            if (self.pending_action is None and self.human_turn and
                    (not self.view.compact or self.view.compact_tab == "board")):
                move = self.view.move_at(event.pos)
                if move is not None:
                    self.make_move(move)

    def tick(self):
        update = self.worker.poll()
        if update:
            self.analysis.update(update)
            if update["error"] and self.mode == "selfplay":
                self.paused = True
        if self.pending_action is not None or self.paused or not self.running:
            return
        if self.env.game_over:
            if self.mode == "selfplay" and self.next_game_at and time.perf_counter() >= self.next_game_at:
                self.new_game()
            return
        computer_turn = self.mode == "selfplay" or self.env.current_player == self.ai_color
        if computer_turn and not self.analysis["is_computing"] and self.analysis["results"]:
            move = tuple(self.analysis["results"][0]["move"])
            if not self.make_move(move):
                self.start_analysis()

    def run(self):
        try:
            self.view.draw(self)
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                self.tick()
                self.view.draw(self)
                self.clock.tick(60)
        finally:
            self.close()

    def close(self):
        self.worker.close()
        pygame.quit()


def play_vs_ai_dual_board(human_color=1, level=2):
    GameApp(ai_color=-human_color, level=level).run()


def run_hyperbolic_time_chamber(level=1):
    GameApp(mode="selfplay", level=level).run()


def main():
    parser = argparse.ArgumentParser(description="Freestyle Gomoku desktop")
    parser.add_argument("--mode", choices=("play", "selfplay"), default="play")
    parser.add_argument("--level", choices=("quick", "standard", "competitive"), default="competitive")
    colors = parser.add_mutually_exclusive_group()
    colors.add_argument("--ai", choices=("black", "white"), help="Computer stone color")
    colors.add_argument("--human", choices=("black", "white"), help="Human stone color (compatibility)")
    args = parser.parse_args()
    ai_color = 1 if args.ai == "black" or args.human == "white" else -1
    level = ("quick", "standard", "competitive").index(args.level)
    GameApp(args.mode, ai_color, level).run()


if __name__ == "__main__":
    main()
