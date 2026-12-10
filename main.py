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
from dataclasses import dataclass
import datetime
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from numpy.random import default_rng
from env import FREESTYLE, RENJU, TARAGUCHI_RADII, GomokuEnv, renju_forbidden
from analysis_worker import AnalysisWorker
from desktop_ui import MatchView
from engine import sample_renju_opening_action, white_sixth_candidates, white_sixth_candidates_from_board
from app_paths import data_directory, install_model_directory
from lessons import LessonSession
from match_session import MatchSession, MatchSessionStore, SessionError
from model import DISTILLED_PROFILES, PROFILES
from auto_review import MistakeReview, PracticeBook
from records import GameRecord, RecordError

X_AXIS_CHARS = "ABCDEFGHIJKLMNO"
Y_AXIS_CHARS = [str(i) for i in range(1, 16)]
LEVELS = (("快速", 4, 0.3), ("标准", 6, 1.5), ("竞技", 10, 5.0))
DIFFICULTIES = {
    "easy": ("简单", 4, 32, "distilled-light"),
    "medium": ("中等", 6, 80, "distilled-pilot"),
    "hard": ("困难", 10, 384, "distilled-large"),
    "max": ("Max", 12, 512, "max"),
}
SEARCH_ADJUSTMENTS = {
    "seconds": ("每手思考时间", (0.15, 0.3, 0.5, 1, 1.5, 2, 3, 5, 8, 12, 20, 30)),
    "depth": ("经典搜索深度", tuple(range(2, 13)) + (14, 16)),
    "simulations": ("神经模拟上限", (16, 32, 48, 64, 80, 96, 128, 160, 224, 256, 320, 384, 512, 768, 1024, 1536, 2048)),
    "max_tree_depth": ("神经树深度上限", (None, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)),
}
RULE_NAMES = {FREESTYLE: "自由五子棋", RENJU: "国际连珠 · Taraguchi-10"}
FOUL_NAMES = {"overline": "长连", "double_four": "双四", "double_three": "双三"}
KEEP_TIME_LIMIT = object()
DEFAULT_CLOCK_MS = 10 * 60_000
MODEL_NAMES = {"classical": "经典引擎", "light": "轻量版", "large": "均衡版", "max": "Max",
               "ultra": "Ultra", "pilot": "试验版", "refined": "精细版", "refined-context": "全局特征试验版"}
MODEL_NAMES.update({item[3]: item[0] + "学习模型" for item in DIFFICULTIES.values() if item[3] in DISTILLED_PROFILES})
PROVIDER_NAMES = {"cpu": "CPU", "cuda": "CUDA", "directml": "DirectML"}


@dataclass
class ReplayVariation:
    base: int
    name: str
    env: GomokuEnv

    @property
    def actions(self):
        return self.env.actions[self.base:]

    def to_dict(self):
        return {"base": self.base, "name": self.name, "actions": self.actions}

def get_coord_str(x, y):
    return f"{X_AXIS_CHARS[x]}{Y_AXIS_CHARS[y]}"


def load_search_preferences(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != 1:
        return {}
    result = {}
    level, difficulty = data.get("level"), data.get("difficulty")
    if type(level) is int and 0 <= level < len(LEVELS):
        result["level"] = level
    if isinstance(difficulty, str) and difficulty in DIFFICULTIES:
        result["difficulty"] = difficulty
    overrides = data.get("overrides")
    if isinstance(overrides, dict):
        result["overrides"] = {name: overrides[name] for name, (_, choices) in SEARCH_ADJUSTMENTS.items()
                               if name in overrides and not isinstance(overrides[name], bool) and overrides[name] in choices}
    return result


def generate_report(history_log, winner, human_color, rules=FREESTYLE):
    filename = str(data_directory(__file__) / f"match_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.md")
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("# 五子棋对局记录\n\n")
        f.write(f"- **对局时间：** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if winner == human_color: result = "人类玩家胜"
        elif winner == -human_color: result = "AI 胜"
        else: result = "平局"
        f.write(f"- **对局结果：** {result}\n\n")
        f.write(f"规则：{RULE_NAMES[rules]}。\n\n")
        f.write("黑方优势指数来自棋形与搜索评估，未完成分析的局面记为 --。\n\n")
        f.write("| 手数 | 执子 | 坐标 | 落子前黑方优势指数 |\n")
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
    difficulties = DIFFICULTIES
    search_adjustments = SEARCH_ADJUSTMENTS

    def __init__(self, mode="play", ai_color=-1, level=2, size=(1160, 820),
                 rules=FREESTYLE, profile="light", model_path=None, provider="cpu", adjudication="automatic",
                 time_limit_ms=None, opening_seed=None, difficulty=None, prefer_difficulty_model=False,
                 search_overrides=None, search_preferences_path=None, practice_book_path=None, match_session_path=None):
        pygame.init()
        self.mode, self.level, self.rules = mode, level, rules
        self.computer_seat = 0 if ai_color == 1 else 1
        self.env = GomokuEnv(rules=rules, adjudication=adjudication, time_limit_ms=time_limit_ms)
        self.opening_rng = default_rng(opening_seed)
        self.clock_sample_ns = time.monotonic_ns()
        self.match_actors = []
        self.offer_draft = None
        self.post_move_claim = False
        self.offer_draw_on_move = False
        self.worker = AnalysisWorker(profile, model_path, provider, model_rules=rules)
        self.default_model_profile = profile
        self.prefer_difficulty_model = prefer_difficulty_model
        self.model_preferences = {}
        self.difficulty = difficulty or tuple(DIFFICULTIES)[level]
        self.search_overrides = dict(search_overrides or {})
        self.search_preferences_path = search_preferences_path
        self.remember_difficulty = difficulty is not None
        if prefer_difficulty_model:
            if difficulty is not None:
                self.model_preferences[FREESTYLE] = "difficulty"
            elif self.worker.model_file(FREESTYLE, DIFFICULTIES["medium"][3]) is not None:
                self.difficulty = "medium"
                self.model_preferences[FREESTYLE] = "difficulty"
        else:
            self.model_preferences[rules] = profile
        self.model_feedback = {}
        self.view = MatchView(size)
        self.clock = pygame.time.Clock()
        self.running = True
        self.paused = False
        self.show_numbers = False
        self.hover_move = None
        self.preview_move = None
        self.show_hint = False
        self.pending_action = None
        self.index_history = [None]
        self.history_scroll = 0
        self.counts = {1: 0, -1: 0, 0: 0}
        self.next_game_at = None
        self.notice = None
        self.workspace = "match"
        self.lesson = None
        self.lesson_hint = False
        self.record = None
        self.replay_cursor = 0
        self.replay_env = None
        self.replay_branch = None
        self.replay_analysis = {}
        self.variations = []
        self.scrubbing = False
        self.record_live_env = None
        self.mistake_review = MistakeReview()
        self.post_game_record = None
        self.post_game_origin = None
        self.post_game_state = {}
        self.replay_post_game = False
        self.practice_book = PracticeBook(practice_book_path)
        self.practice_return = "match"
        self.practice_item = None
        self.practice_env = None
        self.practice_attempt = None
        self.match_store = MatchSessionStore(match_session_path) if match_session_path is not None else None
        self.resume_session = None
        self.match_slot_saved = False
        if self.match_store is not None:
            try:
                self.resume_session = self.match_store.load()
                self.match_slot_saved = self.resume_session is not None
            except (OSError, SessionError):
                self.match_store = None
                self.notice = "上局存档无法读取，已保留原文件。"
        self.search_started = time.perf_counter()
        self.analysis = {}
        self.start_analysis()

    @property
    def human_turn(self):
        return (self.workspace == "match" and self.mode == "play" and self.resume_session is None and not self.post_move_claim and
                not self.env.game_over and not self.env.clock_blocks_play and self.env.actor != self.computer_seat)

    @property
    def computer_swap_notice(self):
        if self.mode != "play" or not self.env.opening:
            return ""
        for action, actor in zip(reversed(self.env.actions), reversed(self.match_actors)):
            if actor != self.computer_seat:
                break
            if action["kind"] == "swap" and action["swap"]:
                ai, human = ("黑棋", "白棋") if self.ai_color == 1 else ("白棋", "黑棋")
                return f"电脑选择换色 · 电脑执{ai}，你执{human}"
        return ""

    @property
    def human_claims(self):
        if self.workspace == "match" and self.mode == "play" and not self.env.game_over:
            return self.env.claims_for(self.human_color)
        return ()

    @property
    def ai_color(self):
        return 1 if self.env.seat_for_color(1) == self.computer_seat else -1

    @property
    def human_color(self):
        return -self.ai_color

    @property
    def can_undo(self):
        return (self.workspace == "match" and self.mode == "play" and self.env.match_clock is None and
                1 - self.computer_seat in self.match_actors)

    @property
    def timed_live(self):
        return self.env.match_clock is not None and not self.env.game_over

    def match_times(self):
        clock = self.env.match_clock
        times = clock.remaining.copy()
        if not clock.paused:
            elapsed = (time.monotonic_ns() - self.clock_sample_ns) // 1_000_000
            times[clock.active] = max(0, times[clock.active] - elapsed)
        return tuple(times)

    def _apply_clock(self, operation, **fields):
        seat = self.env.match_clock.active
        if not self.env.apply_action({"kind": "clock", "op": operation, **fields}):
            return False
        self.match_actors.append(seat)
        if self.env.game_over:
            self._finish_match()
            self.start_analysis()
        return True

    def sample_match_clock(self, *, force=False):
        if not self.timed_live or self.env.match_clock.paused:
            return
        clock = self.env.match_clock
        elapsed = (time.monotonic_ns() - self.clock_sample_ns) // 1_000_000
        remaining = clock.remaining[clock.active]
        if remaining and elapsed > 0 and (force or elapsed >= remaining):
            if self._apply_clock("elapsed", ms=min(elapsed, remaining)):
                self.clock_sample_ns += elapsed * 1_000_000

    def control_match_clock(self, operation, **fields):
        self.sample_match_clock(force=True)
        if self.timed_live and self._apply_clock(operation, **fields):
            self.clock_sample_ns = time.monotonic_ns()
            if operation == "press":
                self.post_move_claim = False
            self.start_analysis()

    @property
    def search_elapsed(self):
        if self.analysis["is_computing"]:
            return time.perf_counter() - self.search_started
        rows = self.analysis["results"]
        return rows[0].get("elapsed", 0) if rows else 0

    @property
    def requested_model(self):
        return self.requested_model_for(self.env)

    def requested_model_for(self, env):
        if env.adjudication == "manual":
            return "classical"
        default = self.default_model_profile
        if env.rules != FREESTYLE and default in DISTILLED_PROFILES:
            default = "max"
        if (env.rules == RENJU and self.prefer_difficulty_model and default == "max"
                and self.worker.model_file(RENJU, "max") is None):
            default = "light" if self.worker.model_file(RENJU, "light") is not None else "classical"
        selected = self.model_preferences.get(env.rules, default)
        return DIFFICULTIES[self.difficulty][3] if selected == "difficulty" else selected

    @property
    def model_preference(self):
        return self.available_model(self.env.rules, self.requested_model)

    def available_model(self, rules, requested):
        if self.worker.model_file(rules, requested) is not None:
            return requested
        if (requested == "max" and rules == FREESTYLE and self.model_preferences.get(rules) == "difficulty"
                and self.worker.model_file(rules, DIFFICULTIES["hard"][3]) is not None):
            return DIFFICULTIES["hard"][3]
        if (requested == "max" or requested in DISTILLED_PROFILES) and self.worker.model_file(rules, "light") is not None:
            return "light"
        return "classical"

    @property
    def model_button_label(self):
        requested, selected = self.requested_model, self.model_preference
        if requested != selected and not requested.startswith("distilled-"):
            return f"{MODEL_NAMES[requested]} 缺失"
        if self.model_feedback.get((self.rules, selected), {}).get("error"):
            return "经典引擎"
        return f"{MODEL_NAMES[selected]} · 回退" if requested != selected else MODEL_NAMES[selected]

    @property
    def model_message(self):
        requested, selected = self.requested_model, self.model_preference
        label = MODEL_NAMES[selected]
        feedback = self.model_feedback.get((self.rules, selected), {})
        if requested != selected:
            if feedback.get("error"):
                label = MODEL_NAMES["classical"]
            path = self.worker.model_status(self.rules, requested)["path"]
            name = MODEL_NAMES[requested] if requested.startswith("distilled-") else path.name if path else MODEL_NAMES[requested]
            return f"{name}未安装 · 当前用{label}"
        if feedback.get("error"):
            return f"{label} 不可用 · 当前用经典引擎"
        if feedback.get("provider_error"):
            provider = PROVIDER_NAMES.get(feedback.get("provider"), "CPU")
            return f"{label} · GPU 不可用，当前用 {provider}"
        if feedback.get("provider") in PROVIDER_NAMES:
            return f"{label} · {PROVIDER_NAMES[feedback['provider']]}"
        if selected != "classical":
            return f"{label} 已安装 · 推理设备待确认"
        return label

    def model_options(self):
        options = [(profile, label) for profile, label in MODEL_NAMES.items()
                   if profile == "classical" or (self.env.adjudication != "manual" and
                      self.worker.model_file(self.rules, profile) is not None)]
        if self.rules == FREESTYLE:
            options.insert(0, ("difficulty", "随难度选择模型"))
        return options

    def set_model_preference(self, profile):
        if profile == self.model_selection or profile not in dict(self.model_options()):
            return
        self.model_preferences[self.rules] = profile
        if self.workspace == "match":
            self.start_analysis()

    @property
    def model_selection(self):
        return "classical" if self.env.adjudication == "manual" else self.model_preferences.get(self.rules, self.requested_model)

    @property
    def active_difficulty(self):
        return "hard" if self.rules == RENJU and self.difficulty == "max" else self.difficulty

    @property
    def search_settings(self):
        _, depth, simulations, _ = DIFFICULTIES[self.active_difficulty]
        return {"seconds": LEVELS[self.level][2], "depth": depth, "simulations": simulations,
                "max_tree_depth": None, **self.search_overrides}

    def set_difficulty(self, difficulty):
        if self.timed_live or difficulty not in DIFFICULTIES or (difficulty == "max" and self.rules != FREESTYLE):
            return
        self.difficulty = difficulty
        self.remember_difficulty = True
        if self.rules == FREESTYLE and (difficulty == "max" or self.rules not in self.model_preferences):
            self.model_preferences[self.rules] = "difficulty"
        self.start_analysis()
        self.save_search_preferences()

    def adjust_search(self, action):
        if self.timed_live:
            return
        if action == "search_reset":
            self.search_overrides.clear()
        else:
            name, direction = action[len("search_"):].rsplit("_", 1)
            _, choices = SEARCH_ADJUSTMENTS[name]
            current = choices.index(self.search_settings[name])
            next_index = current + (1 if direction == "more" else -1)
            if not 0 <= next_index < len(choices):
                return
            self.search_overrides[name] = choices[next_index]
        self.start_analysis()
        self.save_search_preferences()

    def save_search_preferences(self):
        path = self.search_preferences_path
        if path is None:
            return
        preferences = {"version": 1, "level": self.level, "overrides": self.search_overrides}
        if self.remember_difficulty:
            preferences["difficulty"] = self.difficulty
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(preferences, stream, ensure_ascii=False)
            os.replace(temporary, path)
        except OSError as exc:
            self.notice = f"搜索设置未保存：{exc}"
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @property
    def can_request_hint(self):
        return self.human_turn and not self.timed_live and not self.env.opening and self.env.phase == "place"

    @property
    def hint_row(self):
        rows = self.analysis["results"]
        return rows[0] if self.show_hint and self.can_request_hint and rows else None

    @staticmethod
    def explain_candidate(row):
        point = get_coord_str(*row["move"])
        tactic = row.get("tactic")
        if tactic == "win_now":
            return f"{point} 可直接连成五子。"
        if tactic == "mandatory_block":
            return f"优先守 {point}，对手下一手有成五威胁。"
        if tactic == "loss_next":
            return "当前没有一手能化解对手下一手成五的威胁。"
        if row.get("source") == "opening":
            return f"可从 {point} 布局，留意对手怎样接近你的棋子。"
        return f"可尝试 {point}，先看对手最强的应手。"

    @property
    def match_hint_text(self):
        if not self.show_hint or not self.can_request_hint:
            return ""
        if self.hint_row is not None:
            return self.explain_candidate(self.hint_row)
        return "正在查找可落点…" if self.analysis["is_computing"] else "本手暂时没有建议。"

    @property
    def status_text(self):
        if self.analysis["error"]:
            return "分析失败，请重试"
        if self.env.game_over:
            if self.env.winner == 0:
                return "双方超时 · 和棋" if self.env.reason == "both_flags" else "本局和棋"
            side = "黑棋" if self.env.winner == 1 else "白棋"
            who = side if self.mode == "selfplay" else "电脑" if self.env.winner == self.ai_color else "你"
            foul = FOUL_NAMES.get(self.env.reason)
            result = f"{who}获胜 · {side}"
            if self.env.reason == "timeout":
                return f"{result} · 对方超时"
            return result + (f" · 黑方{foul}禁手" if foul else "")
        clock = self.env.match_clock
        if clock is not None:
            if clock.paused:
                return "裁判已停钟"
            if clock.next_seat is not None:
                return "等你按钟" if clock.active != self.computer_seat else "电脑按钟"
        if self.paused:
            return "自对弈已暂停"
        if self.post_move_claim:
            return "考虑报胜或继续行棋"
        if self.env.phase == "claim":
            return "棋盘已满 · 报胜或停着"
        if not self.human_turn and self.analysis.get("model_loading"):
            return "电脑正在加载模型"
        side = "黑棋" if self.env.current_player == 1 and self.env.phase != "select" else "白棋"
        phase = {"swap": "决定是否换色", "fifth": "换色或提十个候选", "select": "选择第五手"}.get(self.env.phase)
        if phase:
            if not self.human_turn and self.analysis["is_computing"] and self.env.phase in ("swap", "fifth"):
                return f"电脑正在判断是否换色 · {side}"
            return f"{'轮到你' if self.human_turn else '电脑'} · {side} · {phase}"
        if self.human_turn:
            return f"轮到你 · {side}"
        if self.env.opening and len(self.env.history_log) == 5 and self.analysis["is_computing"]:
            return "电脑正在比较白六落点"
        return f"电脑思考中 · {side}"

    @property
    def opening_prompt(self):
        if not self.human_turn or not self.env.opening or self.offer_draft is not None:
            return ""
        phase = self.env.phase
        if phase == "swap":
            return "请先点下方的「换色」或「保留颜色」。"
        if phase == "fifth":
            return "请先选择换色、保留颜色或提十个候选。"
        if phase == "select":
            return "请点棋盘上有编号的候选点，确定黑棋第五手。"
        stones = len(self.env.history_log)
        if stones == 0:
            return "第一手必须落在棋盘中央 H8。"
        if stones < len(TARAGUCHI_RADII):
            width = TARAGUCHI_RADII[stones] * 2 + 1
            return f"本手限下在棋盘中央 {width} × {width} 区域。"
        return "白棋第六手可下在任意空点。"

    def start_analysis(self):
        settings = self.search_settings
        depth, seconds = settings["depth"], settings["seconds"]
        active = (self.workspace == "match" and self.resume_session is None and not self.env.game_over and not self.paused and
                  not self.env.opening and not self.post_move_claim and not self.env.clock_blocks_play and
                  self.env.phase == "place" and not (self.timed_live and self.human_turn))
        self.preview_move = None
        self.show_hint = False
        self.search_started = time.perf_counter()
        self.analysis = {"results": [], "is_computing": active, "live_depth": 0, "target_depth": depth,
                         "live_focus_move": None, "error": None, "model_error": None, "wdl": None,
                         "wdl_calibrated": False, "model_profile": None, "model_loading": False,
                         "model_provider": None, "model_provider_error": None, "fast_hints": False}
        self.update_index_history()
        if not active:
            self.worker.cancel()
            return
        profile = self.model_preference
        fast_hints = self.human_turn and profile == "max"
        self.analysis["fast_hints"] = fast_hints
        if self.human_turn:
            seconds = min(seconds, 1.0)
        manual = self.env.adjudication == "manual"
        self.worker.start(self.env.board, self.env.current_player, depth, seconds,
                          diversity=self.mode == "selfplay", persist=self.mode == "selfplay", rules=self.rules,
                          last_move=self.env.last_move, allow_model=not (manual or fast_hints),
                          assume_in_progress=manual, profile=profile, simulations=settings["simulations"],
                          max_tree_depth=settings["max_tree_depth"], strict_depth="depth" in self.search_overrides)

    def black_index(self):
        if self.env.game_over:
            return 50.0 + 50.0 * self.env.winner
        rows = self.analysis["results"]
        if self.analysis["is_computing"] or not rows:
            return None
        row = rows[0]
        if row.get("tactic") in ("win_now", "loss_next"):
            return 50.0 + 47.0 * self.env.current_player * (1 if row["tactic"] == "win_now" else -1)
        if row.get("depth", 0) == 0 or row.get("source") == "opening" or row.get("bound") != "exact":
            return None
        if row.get("source") == "neural_puct":
            return 50.0 + 47.0 * row["value"] * self.env.current_player
        score = row["score"] * self.env.current_player
        return 50.0 + 47.0 * (2.0 / math.pi) * math.atan(score / 18000.0)

    def black_wdl(self):
        rows = self.analysis.get("results", [])
        if (self.env.game_over or self.analysis.get("is_computing") or
                (rows and rows[0].get("tactic") in ("win_now", "loss_next")) or
                not self.analysis.get("wdl_calibrated") or self.analysis.get("wdl") is None):
            return None
        win, draw, loss = self.analysis["wdl"]
        return (win, draw, loss) if self.env.current_player == 1 else (loss, draw, win)

    def ai_index(self):
        value = self.black_index()
        return None if value is None else value if self.ai_color == 1 else 100 - value

    def update_index_history(self):
        self.index_history = [entry["win_rate_before_move"] for entry in self.env.history_log]
        self.index_history.append(self.black_index())

    def new_game(self, ai_color=None, mode=None, rules=None, adjudication=None, time_limit_ms=KEEP_TIME_LIMIT):
        self.worker.cancel()
        self.view.advanced_menu = False
        self.view.model_menu = False
        self.view.search_menu = False
        if ai_color is not None:
            self.computer_seat = 0 if ai_color == 1 else 1
        if mode is not None:
            self.mode = mode
        if rules is not None:
            self.rules = rules
        ruling = adjudication or self.env.adjudication
        if self.rules != RENJU or self.mode == "selfplay":
            ruling = "automatic"
        if time_limit_ms is KEEP_TIME_LIMIT:
            clock = self.env.match_clock
            time_limit_ms = clock.initial_ms if clock is not None and ruling == "manual" else None
        self.env = GomokuEnv(rules=self.rules, adjudication=ruling, time_limit_ms=time_limit_ms)
        self.clock_sample_ns = time.monotonic_ns()
        self.workspace = "match"
        self.match_actors = []
        self.offer_draft = None
        self.post_move_claim = False
        self.offer_draw_on_move = False
        self.paused = False
        self.pending_action = None
        self.history_scroll = 0
        self.next_game_at = None
        self.hover_move = None
        self.notice = None
        self.resume_session = None
        self.save_match_session()
        self.start_analysis()

    def request_new(self, **settings):
        if self.resume_session is not None or (self.env.actions and not self.env.game_over):
            self.pending_action = settings
        else:
            self.new_game(**settings)

    def save_match_session(self):
        if self.match_store is None:
            return
        ongoing = (self.mode == "play" and self.env.adjudication == "automatic" and self.env.match_clock is None
                   and bool(self.env.actions) and not self.env.game_over)
        if not ongoing and not self.match_slot_saved:
            return
        try:
            session = MatchSession.from_env(self.env, self.computer_seat) if ongoing else None
            self.match_store.save(session)
            self.match_slot_saved = ongoing
        except SessionError:
            self.match_store = None
            self.notice = "无法更新续局存档，已保留磁盘上的版本。"
        except OSError:
            self.notice = "当前棋局未能自动保存。"

    def resume_match(self):
        if self.resume_session is None:
            return
        session = self.resume_session
        self.env, self.match_actors = session.restore()
        self.computer_seat = session.computer_seat
        self.rules = self.env.rules
        self.mode = "play"
        self.workspace = "match"
        self.resume_session = None
        self.clock_sample_ns = time.monotonic_ns()
        self.history_scroll = 0
        self.hover_move = None
        self.notice = "已继续上局。"
        self.start_analysis()

    def undo(self):
        if not self.can_undo:
            return
        human_seat = 1 - self.computer_seat
        index = max(i for i, actor in enumerate(self.match_actors) if actor == human_seat)
        self.env.undo_actions(len(self.match_actors) - index)
        del self.match_actors[index:]
        self.offer_draft = None
        self.post_move_claim = False
        self.offer_draw_on_move = False
        self.history_scroll = 0
        self.save_match_session()
        self.start_analysis()

    def make_move(self, move):
        if self.env.phase == "select":
            return self.apply_match_action({"kind": "select", "move": move})
        return self.apply_match_action({"kind": "move", "move": move, "win_rate_before_move": self.black_index()})

    def apply_match_action(self, action):
        if self.resume_session is not None:
            return False
        self.sample_match_clock(force=True)
        actor = self.env.seat_for_color(action["player"]) if "player" in action else self.env.actor
        if not self.env.apply_action(action):
            return False
        self.match_actors.append(actor)
        self.offer_draft = None
        self.post_move_claim = False
        self.history_scroll = 0
        self.notice = None
        if self.env.adjudication == "manual" and actor != self.computer_seat:
            if action["kind"] in ("move", "pass") and not self.env.opening and not self.env.game_over:
                if self.offer_draw_on_move:
                    if self.env.apply_action({"kind": "offer_draw", "player": self.human_color}):
                        self.match_actors.append(actor)
                    self.offer_draw_on_move = False
                self.post_move_claim = bool(self.human_claims)
        if self.env.game_over:
            self._finish_match()
        self.save_match_session()
        self.start_analysis()
        return True

    def _finish_match(self):
        if self.mode == "selfplay":
            self.counts[self.env.winner] += 1
            self.next_game_at = time.perf_counter() + 1.5
        else:
            self.start_post_game_review()
            try:
                generate_report(self.env.history_log, self.env.winner, self.human_color, rules=self.rules)
            except OSError as exc:
                self.notice = f"报告未保存：{exc}"

    def start_post_game_review(self):
        try:
            record = GameRecord.from_env(self.env)
        except RecordError:
            self.mistake_review.cancel()
            self.post_game_record = None
            self.post_game_origin = self.env
            self.post_game_state = {"status": "error"}
            return
        self.post_game_record = record
        self.post_game_origin = self.env
        self.post_game_state = {"status": "running", "completed": 0, "total": 0}
        self.mistake_review.start(record, computer_seat=self.computer_seat)

    def poll_post_game_review(self):
        if self.post_game_state.get("status") != "running":
            return
        update = self.mistake_review.poll()
        if not update:
            return
        self.post_game_state.update(update)
        result = update.get("result")
        if update.get("status") == "done" and result is not None:
            try:
                self.practice_book.add_review(result)
            except OSError:
                self.notice = "实战题未能保存到本机。"
            if self.workspace == "practice" and self.practice_item is None:
                self.select_practice()

    @property
    def post_game_puzzles(self):
        result = self.post_game_state.get("result")
        return sorted(result.puzzles, key=lambda item: item.cursor) if result is not None else []

    @property
    def current_review_puzzle(self):
        if self.replay_post_game and self.replay_branch is None:
            return next((item for item in self.post_game_puzzles if item.cursor == self.replay_cursor), None)
        return None

    @property
    def post_game_text(self):
        state = self.post_game_state
        status = state.get("status")
        if status == "running":
            completed, total = state.get("completed", 0), state.get("total", 0)
            if not total:
                return "正在准备赛后复盘…"
            if completed == total:
                return f"正在筛选实战题 · 已检查 {total} 手"
            return f"正在复盘你的落子 · {completed}/{total} 手"
        if status == "error":
            return "赛后分析中断，仍可逐手复盘。"
        if status != "done":
            return ""
        completed, total = state.get("completed", 0), state.get("total", 0)
        if not total:
            return "本局没有可分析的普通落子"
        prefix = f"已检查 {completed}/{total} 手"
        count = len(self.post_game_puzzles)
        return f"{prefix} · {count} 道实战题" if count else f"{prefix} · 未发现可确认的失误"

    def review_latest(self):
        if self.post_game_record is None:
            return
        puzzles = self.post_game_puzzles
        cursor = puzzles[0].cursor if puzzles else None
        if self.env is self.post_game_origin and self.env.game_over:
            self.review(cursor=cursor)
        else:
            self.review(self.post_game_record, cursor=cursor)

    def next_review_mistake(self, direction):
        cursors = [item.cursor for item in self.post_game_puzzles]
        if direction > 0:
            target = next((cursor for cursor in cursors if cursor > self.replay_cursor), None)
        else:
            target = next((cursor for cursor in reversed(cursors) if cursor < self.replay_cursor), None)
        if target is not None:
            self.seek(target)

    @property
    def practice_items(self):
        items = {item.id: item for item in self.practice_book.items}
        for item in self.post_game_puzzles:
            items.setdefault(item.id, item)
        if self.practice_item is not None:
            items.setdefault(self.practice_item.id, self.practice_item)
        return tuple(items.values())

    @property
    def next_unsolved_practice(self):
        if self.practice_item is None:
            return None
        items = self.practice_items
        index = next(i for i, item in enumerate(items) if item.id == self.practice_item.id)
        ordered = items[index + 1:] + items[:index]
        return next((item for item in ordered if not self.practice_book.solved(item.id)), None)

    def select_practice(self, item=None):
        if item is None:
            items = self.practice_items
            item = next((entry for entry in items if not self.practice_book.solved(entry.id)), items[0] if items else None)
        self.practice_item = item
        self.practice_env = item.position() if item is not None else None
        self.practice_attempt = None

    def practice_workspace(self, item=None):
        if self.workspace != "practice":
            self.practice_return = self.workspace
        if self.workspace == "replay" and self.replay_analysis.get("is_computing"):
            self.clear_replay_analysis()
        self.workspace = "practice"
        self.scrubbing = False
        self.notice = self.practice_book.load_error
        self.hover_move = None
        self.select_practice(item)
        self.start_analysis()

    def practice_move(self, move):
        env, item = self.practice_env, self.practice_item
        if env is None or self.practice_attempt is not None or not env.can_place(*move):
            return
        if env.rules == RENJU and env.current_player == 1 and renju_forbidden(env.board, *move):
            self.notice = "黑棋禁手，请另选一处。"
            return
        self.notice = None
        self.practice_attempt = move
        try:
            self.practice_book.mark_attempt(item.id, move in item.answers)
        except OSError:
            self.notice = "练习记录未能保存到本机。"

    def practice_action(self, action):
        if action == "practice_back":
            self.workspace = self.practice_return
            self.notice = None
            self.start_analysis()
        elif action == "practice_retry":
            self.notice = None
            self.practice_attempt = None
        elif action == "practice_unsolved":
            item = self.next_unsolved_practice
            if item is not None:
                self.notice = None
                self.select_practice(item)
        elif action in ("practice_prev", "practice_next") and self.practice_item is not None:
            items = self.practice_items
            index = next((i for i, item in enumerate(items) if item.id == self.practice_item.id), None)
            if index is not None:
                target = index + (1 if action == "practice_next" else -1)
                if 0 <= target < len(items):
                    self.notice = None
                    self.select_practice(items[target])

    def computer_opening(self):
        profile = self.model_preference
        if profile in ("max", "ultra"):
            if self.analysis.get("opening_action") is not None:
                return self.apply_match_action(self.analysis["opening_action"])
            if self.analysis["is_computing"]:
                return False
            stage = len(self.env.history_log)
            if self.env.phase == "place" and stage == 5:
                moves = white_sixth_candidates(self.env, self.opening_rng)
                self.analysis["is_computing"] = True
                self.worker.start_white_sixth(self.env.board, moves, profile)
                return False
            if self.env.phase in ("swap", "fifth"):
                action = sample_renju_opening_action(self.env, self.opening_rng)
                if action["kind"] == "swap":
                    sixth = None
                    if profile == "max":
                        if self.mode == "play":
                            action["swap"] = False
                        if stage == 5:
                            sixth = white_sixth_candidates_from_board(self.env.board, self.opening_rng)
                    self.analysis["is_computing"] = True
                    self.worker.start_renju_swap(self.env.board, stage, self.env.current_player, self.env.last_move,
                                                 action, profile, sixth)
                    return False
                return self.apply_match_action(action)
        action = sample_renju_opening_action(self.env, self.opening_rng)
        if self.mode == "play" and action["kind"] == "swap":
            action["swap"] = False
        return self.apply_match_action(action)

    def lesson_workspace(self):
        if self.lesson is None:
            path = data_directory(__file__) / "lesson-progress.json"
            try:
                progress = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                progress = None
            self.lesson = LessonSession(progress)
        self.workspace = "lesson"
        self.scrubbing = False
        self.lesson_hint = False
        self.start_analysis()

    def save_lessons(self):
        path = data_directory(__file__) / "lesson-progress.json"
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(self.lesson.progress(), stream, ensure_ascii=False)
            os.replace(temporary, path)
        except OSError as exc:
            self.notice = f"进度保存失败：{exc}"
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def record_directory(self):
        path = data_directory(__file__) / "games"
        path.mkdir(exist_ok=True)
        return path

    @property
    def match_move_positions(self):
        return [index for index, action in enumerate(self.env.actions) if action["kind"] in ("move", "select")]

    def review(self, record=None, *, cursor=None):
        origin = self.env if record is None else None
        if record is None:
            record = GameRecord.from_env(origin)
            if (self.record_live_env is origin and self.record is not None and
                    self.record.actions == record.actions[:self.record.action_count]):
                record = record.with_variations([branch.to_dict() for branch in self.variations if branch.actions])
        self.record_live_env = origin
        self.record = record
        latest = self.post_game_record
        self.replay_post_game = latest is not None and (
            record is latest or (origin is self.post_game_origin and record.actions == latest.actions))
        self.replay_env = None
        self.replay_branch = None
        self.scrubbing = False
        self.variations = [ReplayVariation(branch["base"], branch["name"], self.record.variation_position(i))
                           for i, branch in enumerate(self.record.variations)]
        self.workspace = "replay"
        self.start_analysis()
        self.seek(self.record.action_count if cursor is None else cursor)

    def seek(self, cursor):
        cursor = min(max(0, cursor), self.record.action_count)
        if self.replay_branch is None and self.replay_env is not None and cursor == self.replay_cursor:
            return
        self.leave_variation()
        self.replay_cursor = cursor
        self.replay_env = self.record.position_at(self.replay_cursor)
        self.clear_replay_analysis()

    def clear_replay_analysis(self):
        if self.replay_analysis.get("is_computing"):
            self.worker.cancel()
        self.replay_analysis = {}

    @property
    def can_analyze_replay(self):
        env = self.replay_env
        return env is not None and env.phase == "place" and not env.opening and not env.game_over

    def analyze_replay(self):
        if not self.can_analyze_replay or self.replay_analysis.get("is_computing"):
            return
        env = self.replay_env
        settings = self.search_settings
        profile = self.available_model(env.rules, self.requested_model_for(env))
        self.replay_analysis = {"is_computing": True}
        self.worker.start(env.board, env.current_player, settings["depth"], settings["seconds"],
                          rules=env.rules, last_move=env.last_move, allow_model=profile != "classical",
                          assume_in_progress=env.adjudication == "manual", profile=profile,
                          simulations=settings["simulations"], max_tree_depth=settings["max_tree_depth"],
                          strict_depth="depth" in self.search_overrides)

    @property
    def replay_hint_row(self):
        rows = self.replay_analysis.get("results", ())
        return rows[0] if rows else None

    @property
    def can_start_variation(self):
        return (self.workspace == "replay" and self.replay_branch is None and self.can_analyze_replay
                and self.replay_env.match_clock is None)

    @property
    def replay_suggestion_move(self):
        env, hint = self.replay_env, self.replay_hint_row
        if (self.workspace != "replay" or not self.can_analyze_replay or env.match_clock is not None
                or self.replay_analysis.get("is_computing") or self.replay_analysis.get("error") or hint is None):
            return None
        move = tuple(hint["move"])
        if not env.can_place(*move):
            return None
        if env.rules == RENJU and env.current_player == 1 and renju_forbidden(env.board, *move):
            return None
        return move

    def try_replay_suggestion(self):
        move = self.replay_suggestion_move
        if move is None:
            return
        if self.replay_branch is None:
            self.start_variation()
        if self.replay_branch is not None:
            self.point_action(move)

    @property
    def replay_hint_text(self):
        if self.replay_analysis.get("error"):
            return "局面分析中断，可以重试。"
        if self.replay_analysis.get("is_computing"):
            return "正在分析这个局面…"
        next_move = None
        if self.record is not None and self.replay_branch is None and self.replay_cursor < self.record.action_count:
            action = self.record.actions[self.replay_cursor]
            if action["kind"] == "move":
                next_move = get_coord_str(*action["move"])
        prefix = f"实战下 {next_move} · " if next_move is not None else ""
        if self.replay_hint_row is not None:
            row = self.replay_hint_row
            line = row.get("pv", ())
            hint = self.explain_candidate(row)
            if len(line) > 1 and not row.get("tactic"):
                moves = " → ".join(get_coord_str(*move) for move in line[:3])
                hint = f"可试走主线 {moves}。"
            return prefix + hint
        if self.can_analyze_replay:
            return prefix + "可分析此手落子前的局面。"
        return ""

    def leave_variation(self):
        if self.replay_branch is not None and not self.replay_branch.actions:
            self.variations.remove(self.replay_branch)
        self.replay_branch = None

    def select_variation(self, index):
        branch = self.variations[index]
        if branch is self.replay_branch:
            return
        self.leave_variation()
        self.replay_branch = branch
        self.replay_cursor = branch.base
        self.replay_env = branch.env
        self.clear_replay_analysis()

    def start_variation(self):
        if not self.can_start_variation:
            return
        names = {branch.name for branch in self.variations}
        number = next(i for i in range(1, len(names) + 2) if f"变化 {i}" not in names)
        branch = ReplayVariation(self.replay_cursor, f"变化 {number}", self.record.position_at(self.replay_cursor))
        self.variations.append(branch)
        self.select_variation(len(self.variations) - 1)

    def import_game(self):
        try:
            import tkinter as tk
            from tkinter.filedialog import askopenfilename
            window = tk.Tk()
            try:
                window.withdraw()
                window.attributes("-topmost", True)
                filename = askopenfilename(parent=window, initialdir=str(self.record_directory()),
                                           title="打开弈鉴棋谱", filetypes=[("弈鉴棋谱", "*.json")])
            finally:
                window.destroy()
        except (ImportError, OSError, RuntimeError) as exc:
            self.notice = f"无法打开文件选择器：{exc}"
            return
        except tk.TclError as exc:
            self.notice = f"无法打开文件选择器：{exc}"
            return
        if filename:
            self.open_record(filename)

    def open_record(self, path):
        if self.timed_live:
            return False
        try:
            record = GameRecord.read(path)
            if record.board_size != 15:
                raise RecordError("桌面棋盘仅支持 15 路棋谱")
            self.review(record)
        except (OSError, RecordError) as exc:
            self.notice = f"棋谱打开失败：{exc}"
            return False
        self.notice = None
        return True

    def export_game(self, kind):
        try:
            if self.workspace == "replay":
                record = self.record.with_variations([branch.to_dict() for branch in self.variations if branch.actions])
            else:
                self.sample_match_clock(force=True)
                record = GameRecord.from_env(self.env)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = self.record_directory() / f"game_{stamp}.{kind}"
            if kind == "sgf":
                record.write_sgf(path)
            else:
                record.write(path)
            self.notice = f"已导出 {path.name}"
            return path
        except (OSError, RecordError) as exc:
            self.notice = f"导出失败：{exc}"
            return None

    def point_action(self, move):
        if self.workspace == "practice":
            self.practice_move(move)
            return
        if self.workspace == "lesson":
            if self.lesson.submit_point(*move) and self.lesson.solved:
                self.save_lessons()
            return
        if self.workspace == "replay" and self.replay_branch is not None:
            if self.replay_branch.env.step(*move):
                self.notice = None
                self.clear_replay_analysis()
            return
        if self.workspace == "match" and self.resume_session is not None:
            self.request_new()
            return
        if not self.human_turn:
            return
        if self.offer_draft is None:
            if self.env.phase in ("swap", "fifth"):
                self.notice = "当前需要先选择开局操作。"
            elif self.env.phase == "place" and self.env.board[move] != 0:
                self.notice = "这个交叉点已有棋子。"
            elif not self.make_move(move) and self.env.opening:
                self.notice = "这个位置当前不能下。" if self.env.phase != "select" else "这个位置没有候选编号。"
        elif move in self.offer_draft:
            self.offer_draft.remove(move)
        elif len(self.offer_draft) < 10 and self.env.board[move] == 0:
            self.offer_draft.append(move)

    def toggle_pause(self):
        if self.mode == "selfplay":
            self.paused = not self.paused
            self.start_analysis()

    def toggle_board_focus(self):
        self.view.board_focus = not self.view.board_focus
        self.view.advanced_menu = False
        self.view.model_menu = False
        self.view.search_menu = False
        self.hover_move = None

    def act(self, action):
        if self.pending_action is not None:
            if action == "confirm":
                self.new_game(**self.pending_action)
            elif action == "cancel":
                self.pending_action = None
            return
        if action == "resume_match":
            self.resume_match()
            return
        if action == "board_focus" and self.workspace == "match":
            self.toggle_board_focus()
            return
        if action == "advanced_menu":
            self.view.model_menu = False
            self.view.search_menu = False
            self.view.advanced_menu = not self.view.advanced_menu
            return
        if action == "model_picker":
            self.view.advanced_menu = False
            self.view.search_menu = False
            self.view.model_menu = not self.view.model_menu
            return
        if action == "search_picker" and not self.timed_live:
            self.view.advanced_menu = False
            self.view.model_menu = False
            self.view.search_menu = not self.view.search_menu
            return
        if self.view.advanced_menu:
            self.view.advanced_menu = False
            if not (action.startswith("rules_") or action.startswith("level_") or action == "adjudication"):
                return
        if self.view.search_menu:
            if action.startswith("search_"):
                self.adjust_search(action)
            else:
                self.view.search_menu = False
            return
        if self.view.model_menu:
            self.view.model_menu = False
            if action.startswith("model_select_"):
                self.set_model_preference(action[len("model_select_"):])
            elif action == "open_model_folder":
                try:
                    directory = install_model_directory()
                    directory.mkdir(parents=True, exist_ok=True)
                    os.startfile(directory)
                except (OSError, AttributeError) as exc:
                    self.notice = f"无法打开模型目录：{exc}"
            return
        if self.timed_live and action in ("workspace_lesson", "workspace_replay", "workspace_practice",
                                          "board_replay", "record_import", "review_latest"):
            return
        if action == "workspace_match":
            self.workspace = "match"
            self.scrubbing = False
            self.start_analysis()
        elif action == "workspace_lesson":
            self.lesson_workspace()
        elif action == "workspace_practice":
            if self.workspace != "practice":
                self.practice_workspace()
        elif action in ("workspace_replay", "board_replay"):
            self.review()
        elif action == "review_latest":
            self.review_latest()
        elif action in ("review_mistake_prev", "review_mistake_next") and self.workspace == "replay" and self.replay_post_game:
            self.next_review_mistake(1 if action == "review_mistake_next" else -1)
        elif action == "review_practice" and self.workspace == "replay":
            item = self.current_review_puzzle
            if item is not None:
                self.practice_workspace(item)
        elif action.startswith("practice_") and self.workspace == "practice":
            self.practice_action(action)
        elif action.startswith("review_move_") and self.workspace == "match" and not self.timed_live:
            self.review(cursor=int(action.rsplit("_", 1)[1]))
        elif action == "review_final_move" and self.workspace == "match" and self.env.game_over:
            moves = self.match_move_positions
            self.review(cursor=moves[-1] if moves else None)
        elif action == "match_hint" and self.can_request_hint:
            self.show_hint = not self.show_hint
        elif action == "replay_study" and self.workspace == "replay":
            self.analyze_replay()
        elif action == "replay_try" and self.workspace == "replay":
            self.try_replay_suggestion()
        elif action == "record_import":
            self.import_game()
        elif action in ("record_export_json", "record_export_sgf"):
            self.export_game(action.rsplit("_", 1)[1])
        elif action == "open_record_folder":
            try:
                os.startfile(self.record_directory())
            except (OSError, AttributeError) as exc:
                self.notice = f"无法打开棋谱目录：{exc}"
        elif action.startswith("lesson_") and self.workspace == "lesson":
            if action == "lesson_hint":
                self.lesson_hint = not self.lesson_hint
            elif action == "lesson_retry":
                self.lesson.reset()
            elif action == "lesson_next":
                self.lesson.advance()
                self.lesson_hint = False
                self.save_lessons()
            elif action == "lesson_prev" and self.lesson.index > 0:
                self.lesson.go_to(self.lesson.index - 1)
                self.lesson_hint = False
            elif action in ("lesson_swap_yes", "lesson_swap_no"):
                if self.lesson.submit_action({"kind": "swap", "swap": action == "lesson_swap_yes"}):
                    self.save_lessons()
        elif action.startswith("replay_") and self.workspace == "replay":
            target = action[7:]
            indexes = {"first": 0, "prev": self.replay_cursor - 1, "next": self.replay_cursor + 1,
                       "last": self.record.action_count}
            if target.startswith("snapshot_"):
                target = target[9:]
            self.seek(int(target) if target.isdigit() else indexes[target])
        elif action.startswith("variation_") and self.workspace == "replay":
            target = action.split("_", 1)[1]
            if target == "start":
                self.start_variation()
            elif target == "exit":
                self.seek(self.replay_cursor)
            elif target == "undo" and self.replay_branch is not None and self.replay_branch.actions:
                self.replay_branch.env.undo_actions(1)
                self.clear_replay_analysis()
            elif target.isdigit() and int(target) < len(self.variations):
                self.select_variation(int(target))
        elif action.startswith("rules_"):
            rules = action[6:]
            if rules in RULE_NAMES and rules != self.rules:
                self.request_new(rules=rules)
        elif action == "adjudication" and self.rules == RENJU and self.mode == "play":
            self.request_new(adjudication="manual" if self.env.adjudication == "automatic" else "automatic")
        elif action == "clock_toggle" and self.env.adjudication == "manual" and self.mode == "play":
            limits = None if self.env.match_clock is not None else (DEFAULT_CLOCK_MS, DEFAULT_CLOCK_MS)
            self.request_new(time_limit_ms=limits)
        elif action == "continue_match" and self.post_move_claim:
            self.post_move_claim = False
            self.start_analysis()
        elif self.env.adjudication == "manual" and self.mode == "play" and self.workspace == "match":
            if self.manual_action(action):
                return
            self.standard_action(action)
        else:
            self.standard_action(action)

    def manual_action(self, action):
        clock = self.env.match_clock
        if action == "clock_pause" and self.timed_live:
            self.control_match_clock("resume" if clock.paused else "pause")
        elif action == "clock_press" and self.timed_live and clock.active != self.computer_seat:
            self.control_match_clock("press", seat=clock.active)
        elif action == "draw_next" and self.human_turn and not self.env.opening:
            self.offer_draw_on_move = not self.offer_draw_on_move
        elif action.startswith("claim_") and action[6:] in self.human_claims:
            self.apply_match_action({"kind": "claim", "player": self.human_color, "reason": action[6:]})
        elif action == "accept_draw" and self.human_turn and self.env.draw_offer == self.ai_color:
            self.apply_match_action({"kind": "accept_draw", "player": self.human_color})
        elif action == "resign" and self.env.actions and not self.env.game_over:
            self.apply_match_action({"kind": "resign", "player": self.human_color})
        else:
            return False
        return True

    def standard_action(self, action):
        if self.human_turn and action in ("swap_yes", "swap_no", "pass"):
            kind = {"kind": "pass"} if action == "pass" else {"kind": "swap", "swap": action == "swap_yes"}
            self.apply_match_action(kind)
        elif self.human_turn and self.env.phase == "fifth" and action.startswith("offer_"):
            if action == "offer_start":
                self.offer_draft = []
            elif action == "offer_cancel":
                self.offer_draft = None
            elif action == "offer_submit" and self.offer_draft is not None:
                if not self.apply_match_action({"kind": "offer", "moves": self.offer_draft}):
                    self.notice = "候选必须是十个互不对称的空点。"
        elif action == "new":
            self.request_new()
        elif action == "undo":
            self.undo()
        elif action in ("ai_black", "ai_white") and self.mode == "play":
            color = 1 if action == "ai_black" else -1
            seat = 0 if color == 1 else 1
            if seat != self.computer_seat:
                self.request_new(ai_color=color)
        elif action.startswith("mode_"):
            mode = action[5:]
            if mode != self.mode:
                self.request_new(mode=mode)
        elif action.startswith("level_") and not self.timed_live:
            level = int(action[-1])
            if level != self.level or "seconds" in self.search_overrides:
                self.level = level
                self.search_overrides.pop("seconds", None)
                self.start_analysis()
                self.save_search_preferences()
        elif action.startswith("difficulty_"):
            self.set_difficulty(action[len("difficulty_"):])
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
                if self.view.compact:
                    self.view.compact_tab = "board"
                self.notice = f"预览 {get_coord_str(*self.preview_move)} · 点击棋盘落子"

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.VIDEORESIZE:
            self.view.resize(event.size)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.pending_action is not None:
                    self.pending_action = None
                elif self.view.advanced_menu:
                    self.view.advanced_menu = False
                elif self.view.model_menu:
                    self.view.model_menu = False
                elif self.view.search_menu:
                    self.view.search_menu = False
                elif self.workspace == "practice":
                    self.act("practice_back")
                elif self.workspace != "match":
                    self.act("workspace_match")
                else:
                    self.preview_move = None
                    self.show_hint = False
                    self.notice = None
            elif self.pending_action is not None:
                if event.key == pygame.K_RETURN:
                    self.act("confirm")
            elif self.view.advanced_menu or self.view.model_menu or self.view.search_menu:
                return
            elif event.key == pygame.K_BACKSPACE:
                self.undo()
            elif event.key == pygame.K_n:
                self.request_new()
            elif event.key == pygame.K_f and self.workspace == "match":
                self.toggle_board_focus()
            elif event.key == pygame.K_SPACE:
                if self.timed_live and self.env.match_clock.next_seat is not None:
                    self.act("clock_press")
                else:
                    self.toggle_pause()
            elif self.workspace == "replay" and event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                self.seek(self.replay_cursor + (1 if event.key == pygame.K_RIGHT else -1))
            elif event.key == pygame.K_h and self.can_request_hint:
                self.act("match_hint")
            elif event.key == pygame.K_a and self.workspace == "replay":
                self.act("replay_study")
        elif event.type == pygame.MOUSEWHEEL:
            if self.view.side.collidepoint(pygame.mouse.get_pos()):
                self.history_scroll = max(0, self.history_scroll + event.y * 3)
        elif event.type == pygame.MOUSEMOTION:
            if self.scrubbing and self.workspace == "replay":
                self.seek(self.view.replay_ply_at(event.pos, self.record.action_count))
            else:
                self.hover_move = self.view.move_at(event.pos)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.scrubbing = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for action, rect in self.view.controls.items():
                if rect is not None and rect.collidepoint(event.pos):
                    self.act(action)
                    return
            if self.view.advanced_menu:
                self.view.advanced_menu = False
                return
            if self.view.model_menu:
                self.view.model_menu = False
                return
            if self.view.search_menu:
                self.view.search_menu = False
                return
            if self.workspace == "replay" and self.record is not None and self.view.replay_timeline.collidepoint(event.pos):
                self.scrubbing = True
                self.seek(self.view.replay_ply_at(event.pos, self.record.action_count))
                return
            match_board_active = (self.workspace == "match" and (self.human_turn or self.resume_session is not None) and
                                  (not self.view.compact or self.view.compact_tab == "board"))
            board_active = (self.workspace in ("lesson", "practice") or
                            (self.workspace == "replay" and self.replay_branch is not None) or
                            match_board_active)
            if self.pending_action is None and board_active:
                move = self.view.move_at(event.pos)
                if move is not None:
                    self.point_action(move)
            elif (self.pending_action is None and self.workspace == "match" and
                  self.analysis["is_computing"] and self.view.board_rect.collidepoint(event.pos)):
                self.notice = "电脑正在思考，轮到你时就可以落子。"

    def tick(self):
        self.sample_match_clock()
        self.poll_post_game_review()
        update = self.worker.poll()
        if self.workspace == "replay":
            if update:
                self.replay_analysis.update(update)
            return
        if update:
            self.analysis.update(update)
            if update.get("model_profile") or update.get("model_error"):
                profile = update.get("model_profile") or self.model_preference
                self.model_feedback[self.rules, profile] = {
                    "error": update.get("model_error"), "provider": update.get("model_provider"),
                    "provider_error": update.get("model_provider_error"),
                }
            self.update_index_history()
            if update["error"] and self.mode == "selfplay":
                self.paused = True
        if (self.pending_action is not None or self.resume_session is not None or self.view.advanced_menu or self.view.model_menu or self.view.search_menu or self.workspace != "match" or
                self.paused or not self.running):
            return
        if self.env.game_over:
            if self.mode == "selfplay" and self.next_game_at and time.perf_counter() >= self.next_game_at:
                self.new_game()
            return
        computer_turn = self.mode == "selfplay" or self.env.actor == self.computer_seat
        if self.env.adjudication == "manual":
            clock = self.env.match_clock
            if clock is not None and clock.paused:
                return
            claims = self.env.claims_for(self.ai_color)
            if claims and (not self.post_move_claim or "timeout" in claims):
                self.apply_match_action({"kind": "claim", "player": self.ai_color, "reason": claims[0]})
                return
            if clock is not None and clock.next_seat is not None:
                if clock.active == self.computer_seat:
                    self.control_match_clock("press", seat=self.computer_seat)
                return
            if self.post_move_claim:
                return
        if computer_turn and self.env.opening:
            self.computer_opening()
            return
        if computer_turn and not self.analysis["is_computing"] and self.analysis["results"]:
            move = tuple(self.analysis["results"][0]["move"])
            if not self.make_move(move):
                self.start_analysis()
        elif computer_turn and self.rules == RENJU and not self.analysis["is_computing"] and not self.analysis["error"]:
            self.apply_match_action({"kind": "pass"})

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
        self.mistake_review.close()
        self.worker.close()
        pygame.quit()


def play_vs_ai_dual_board(human_color=1, level=2):
    GameApp(ai_color=-human_color, level=level).run()


def run_hyperbolic_time_chamber(level=1):
    GameApp(mode="selfplay", level=level).run()


def _show_cli_message(title, text, *, error=False):
    from ctypes import windll

    windll.user32.MessageBoxW(None, text, title, 0x10 if error else 0x40)


class DesktopArgumentParser(argparse.ArgumentParser):
    def print_help(self, file=None):
        if file is None and sys.stdout is None and sys.stderr is None and sys.platform == "win32":
            _show_cli_message(self.prog, self.format_help())
            return
        super().print_help(file)

    def error(self, message):
        if sys.stderr is not None or sys.platform != "win32":
            return super().error(message)
        text = f"{self.format_usage()}\n{self.prog}: error: {message}"
        if sys.stdout is not None:
            sys.stdout.write(text + "\n")
        else:
            _show_cli_message(self.prog, text, error=True)
        self.exit(2)


def main():
    parser = DesktopArgumentParser(description="Gomoku and Renju desktop")
    parser.add_argument("--mode", choices=("play", "selfplay"), default="play")
    timing_levels = ("quick", "standard", "competitive")
    parser.add_argument("--level", choices=timing_levels)
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTIES), help="Opponent difficulty preset")
    parser.add_argument("--rules", choices=tuple(RULE_NAMES), default=FREESTYLE)
    profiles = tuple(dict.fromkeys(("classical", *PROFILES, *DISTILLED_PROFILES)))
    parser.add_argument("--profile", choices=profiles)
    parser.add_argument("--model", type=Path, help="Local ONNX model matching the rule and profile")
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda", "directml"), default="auto",
                        help="ONNX inference provider")
    parser.add_argument("--adjudication", choices=("automatic", "manual"), default="automatic")
    parser.add_argument("--clock", nargs=2, type=int, metavar=("SEAT1_MIN", "SEAT2_MIN"),
                        help="Fixed minutes for each initial seat in manual Renju")
    parser.add_argument("--record", type=Path, help="Open a saved JSON match in replay")
    colors = parser.add_mutually_exclusive_group()
    colors.add_argument("--ai", choices=("black", "white"), help="Computer stone color")
    colors.add_argument("--human", choices=("black", "white"), help="Human stone color (compatibility)")
    args = parser.parse_args()
    if args.adjudication == "manual" and (args.rules != RENJU or args.mode != "play"):
        parser.error("manual adjudication requires --rules renju --mode play")
    if args.model is not None and args.profile == "classical":
        parser.error("--model requires an ONNX model profile")
    if args.profile in DISTILLED_PROFILES and args.rules != FREESTYLE:
        parser.error("distilled difficulty profiles require --rules freestyle")
    if args.clock and (args.adjudication != "manual" or min(args.clock) <= 0 or args.record):
        parser.error("--clock requires a new manual Renju match and two positive times in minutes")
    ai_color = 1 if args.ai == "black" or args.human == "white" else -1
    search_path = data_directory(__file__) / "desktop-search-settings.json"
    saved = load_search_preferences(search_path)
    level = timing_levels.index(args.level) if args.level is not None else saved.get("level", 2)
    overrides = saved.get("overrides", {})
    if args.level is not None:
        overrides.pop("seconds", None)
    app = GameApp(args.mode, ai_color, level, rules=args.rules, profile=args.profile or "max",
                  model_path=args.model, provider=args.provider, adjudication=args.adjudication,
                  time_limit_ms=tuple(minutes * 60_000 for minutes in args.clock) if args.clock else None,
                  difficulty=args.difficulty or saved.get("difficulty"),
                  prefer_difficulty_model=args.profile is None and args.model is None,
                  search_overrides=overrides, search_preferences_path=search_path,
                  practice_book_path=search_path.with_name("practice-book.json"),
                  match_session_path=search_path.with_name("match-session.json")
                  if args.mode == "play" and args.adjudication == "automatic" and args.record is None else None)
    if args.record is not None:
        app.open_record(args.record)
    app.run()


if __name__ == "__main__":
    main()
