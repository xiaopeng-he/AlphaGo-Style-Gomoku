"""Desktop board, lesson, and replay views for 弈鉴."""
from math import pi, sin

import numpy as np
import pygame

from env import TARAGUCHI_RADII
from lessons import LESSONS

BG = (246, 243, 235)
PAPER = (255, 253, 248)
RAISED = (250, 248, 241)
HOVER = (238, 234, 223)
INK = (25, 45, 38)
MUTED = (86, 99, 88)
LINE = (223, 216, 201)
FAINT = (234, 228, 216)
PINE = (16, 41, 35)
PINE_EDGE = (63, 87, 75)
BRASS = (183, 140, 82)
GOLD = (232, 204, 159)
GREEN = (29, 93, 69)
ACCENT = GREEN
AMBER = (145, 83, 42)
CYAN = (58, 107, 95)
TINT = (228, 237, 224)
RED = (165, 55, 50)
BOARD = (227, 190, 133)
GRID = (119, 92, 59)
BOARD_INK = (96, 69, 40)
BAR_HEIGHT = 68


def coord(move):
    x, y = move
    column = chr(65 + x) if x < 26 else "A" + chr(65 + x - 26)
    return f"{column}{y + 1}"


def clock_text(milliseconds):
    minutes, seconds = divmod((milliseconds + 999) // 1000, 60)
    return f"{minutes:02d}:{seconds:02d}"


class MatchView:
    def __init__(self, size=(1160, 820)):
        self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption("弈鉴 · 五子棋")
        self.fonts = {}
        self.board_surfaces = {}
        self.stone_sprites = {}
        self.snapshot_record = None
        self.snapshots = {}
        self.controls = {}
        self.model_menu = False
        self.model_anchor = None
        self.model_choices = ()
        self.search_menu = False
        self.search_anchor = None
        self.board_rect = pygame.Rect(0, 0, 0, 0)
        self.replay_timeline = pygame.Rect(0, 0, 0, 0)
        self.replay_dock = self.replay_timeline.copy()
        self.board_size = 15
        self.workspace = "match"
        self.tab = "analysis"
        self.compact_tab = "board"
        self.board_focus = False
        self.layout()

    def font(self, size=15, bold=False, serif=False):
        key = size, bold, serif
        if key not in self.fonts:
            family = "simsun,mingliu,microsoftyahei" if serif and size >= 22 else "microsoftyahei,simhei"
            self.fonts[key] = pygame.font.SysFont(family, size, bold=bold)
        return self.fonts[key]

    def text(self, value, x, y, size=15, color=INK, bold=False, max_width=None, serif=False):
        font = self.font(size, bold, serif)
        value = str(value)
        if max_width is not None:
            while value and font.size(value)[0] > max_width:
                value = value[:-2] + "…" if len(value) > 2 else ""
        surface = font.render(value, True, color)
        self.screen.blit(surface, (int(x), int(y)))
        return surface.get_rect(topleft=(int(x), int(y)))

    def button(self, key, label, rect, selected=False, enabled=True, primary=False, *, accent=ACCENT, flat=False, quiet=False):
        rect = pygame.Rect(rect)
        self.controls[key] = rect if enabled else None
        primary = primary and enabled
        hover = enabled and rect.collidepoint(pygame.mouse.get_pos())
        in_header = rect.bottom <= BAR_HEIGHT
        if in_header:
            background = (244, 221, 180) if primary and hover else GOLD if primary else (
                (48, 76, 65) if selected or hover else PINE)
            outline = BRASS if selected else PINE_EDGE
            color = PINE if primary else GOLD if selected else PAPER if enabled else (143, 163, 153)
        else:
            active = (227, 237, 229) if accent == CYAN else TINT
            background = accent if primary else active if selected else HOVER if hover else RAISED
            outline = (144, 171, 151) if selected else LINE
            color = PAPER if primary else accent if selected else INK if enabled else (136, 145, 137)
        if not (flat or quiet) or hover or (selected and quiet):
            pygame.draw.rect(self.screen, background, rect, border_radius=7)
        if flat:
            if selected:
                underline = pygame.Rect(rect.left + 12, rect.bottom - 3, rect.width - 24, 3)
                pygame.draw.rect(self.screen, BRASS if in_header else accent, underline, border_radius=2)
        elif not primary and not quiet:
            pygame.draw.rect(self.screen, outline, rect, 1, border_radius=7)
        size = 16 if flat else 14
        font = self.font(size, selected or primary, flat)
        while size > 10 and font.size(label)[0] > rect.width - 10:
            size -= 1
            font = self.font(size, selected or primary, flat)
        text = font.render(label, True, color)
        self.screen.blit(text, text.get_rect(center=rect.center))

    def panel(self, rect, color=PAPER, radius=12, *, elevated=False):
        if elevated:
            pygame.draw.rect(self.screen, (237, 230, 216), rect.move(0, 3), border_radius=radius)
        pygame.draw.rect(self.screen, color, rect, border_radius=radius)
        pygame.draw.rect(self.screen, LINE, rect, 1, border_radius=radius)

    def layout(self, workspace=None):
        if workspace is not None:
            self.workspace = workspace
        self.width, self.height = self.screen.get_size()
        self.compact = self.width < 940
        self.margin = 20 if self.compact else min(46, round(self.width * 0.035))
        if self.workspace == "match":
            self.margin = 20
            if self.board_focus:
                self.content_top = 155 if self.compact else 116
            else:
                self.content_top = 292 if self.compact else 158 if self.width >= 1120 else 207
        else:
            self.content_top = 79
        bottom = self.height - 40
        if self.workspace == "replay":
            dock_height = 119 if self.compact else 170 if self.height < 800 else 200
            self.replay_dock = pygame.Rect(self.margin, self.height - dock_height - 32, self.width - 2 * self.margin, dock_height)
            bottom = self.replay_dock.top - 12
        self.content = pygame.Rect(self.margin, self.content_top, self.width - 2 * self.margin, bottom - self.content_top)
        if self.compact:
            self.play_area = self.content.copy()
            self.side = self.content.copy()
        else:
            side_width = (324 if self.workspace == "match" else round(self.width * 0.35)
                          if self.workspace == "replay" else max(310, round(self.width * 0.271)))
            gutter = 24 if self.workspace == "match" else 25
            self.play_area = pygame.Rect(self.margin, self.content_top, self.content.width - side_width - gutter, self.content.height)
            self.side = pygame.Rect(self.width - side_width - self.margin, self.content_top, side_width, self.content.height)
        offset = 48
        if self.compact:
            offset = {"lesson": 190, "replay": 128, "practice": 181}.get(self.workspace, offset)
        self.place_board(offset)

    def place_board(self, offset):
        size = max(1, min(self.play_area.width, self.play_area.height - offset))
        self.board_rect = pygame.Rect(self.play_area.centerx - size // 2, self.play_area.y + offset, size, size)

    def resize(self, size):
        self.screen = pygame.display.set_mode((max(640, size[0]), max(660, size[1])), pygame.RESIZABLE)
        self.board_surfaces.clear()
        self.layout()

    @staticmethod
    def grid_geometry(rect, size=15):
        margin = max(22, int(rect.width * 0.055))
        if size == 1:
            return rect.centerx, rect.centery, rect.width
        return rect.left + margin, rect.top + margin, (rect.width - margin * 2) / (size - 1)

    def board_point(self, move):
        x, y, step = self.grid_geometry(self.board_rect, self.board_size)
        return round(x + move[0] * step), round(y + move[1] * step)

    def move_at(self, point):
        if not self.board_rect.collidepoint(point):
            return None
        x, y, step = self.grid_geometry(self.board_rect, self.board_size)
        mx, my = round((point[0] - x) / step), round((point[1] - y) / step)
        if 0 <= mx < self.board_size and 0 <= my < self.board_size:
            if abs(point[0] - x - mx * step) <= step * 0.48 and abs(point[1] - y - my * step) <= step * 0.48:
                return mx, my
        return None

    def replay_ply_at(self, point, total):
        track = self.replay_timeline
        if track.width < 2 or total <= 0:
            return 0
        offset = min(max(point[0] - track.left, 0), track.width - 1)
        return (offset * total + (track.width - 1) // 2) // (track.width - 1)

    def brand(self, x):
        icon = pygame.Rect(x, 21, 29, 29)
        pygame.draw.rect(self.screen, BRASS, icon, 1, border_radius=7)
        for dx, dy in ((9, 9), (20, 9), (9, 20), (20, 20)):
            pygame.draw.circle(self.screen, GOLD, (icon.x + dx, icon.y + dy), 3, 1 if dx == dy == 20 else 0)
        self.text("弈鉴", x + 39, 17, 29, PAPER, True, serif=True)

    def board_surface(self, width, height):
        size = width, height
        if size not in self.board_surfaces:
            corner = min(12, width // 2, height // 2)
            grain = pygame.Surface(size)
            for row in range(height):
                vertical = row / height
                tone = round(8 - 15 * vertical + 2.2 * sin(row * 0.17) + 1.1 * sin(row * 0.61))
                color = tuple(channel + tone for channel in BOARD)
                pygame.draw.line(grain, color, (0, row), (width - 1, row))
            surface = grain.convert_alpha()
            mask = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=corner)
            surface.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            for offset, color in ((0, (175, 128, 78)), (4, (237, 206, 154))):
                outline = surface.get_rect().inflate(-2 * offset, -2 * offset)
                if outline.width > 0 and outline.height > 0:
                    pygame.draw.rect(surface, color, outline, 1, border_radius=max(0, corner - offset))
            self.board_surfaces[size] = surface.convert_alpha()
        return self.board_surfaces[size]

    def stone_sprite(self, radius, black):
        key = radius, black
        if key not in self.stone_sprites:
            scale = 3
            diameter = 2 * radius + 6
            sprite = pygame.Surface((diameter * scale, diameter * scale), pygame.SRCALPHA)
            center = diameter * scale // 2
            span = radius * scale
            pygame.draw.circle(sprite, (70, 48, 29, 52), (center + scale, center + 2 * scale), span)
            rim, base, light = ((15, 21, 19), (26, 32, 30), (69, 76, 69)) if black else (
                (135, 109, 77), (218, 207, 187), (255, 252, 241))
            pygame.draw.circle(sprite, rim, (center, center), span)
            for length in range(span - 2, 0, -1):
                proportion = 1 - length / span
                shift = round(proportion * span * 0.29)
                color = tuple(round(a + (b - a) * proportion) for a, b in zip(base, light))
                pygame.draw.circle(sprite, color, (center - shift, center - shift), length)
            self.stone_sprites[key] = pygame.transform.smoothscale(sprite, (diameter, diameter))
        return self.stone_sprites[key]

    def draw_board(self, app, rect, sandbox=False):
        lesson = app.lesson if self.workspace == "lesson" else None
        if self.workspace == "replay":
            env = app.replay_env
        elif self.workspace == "practice":
            env = app.practice_env
        else:
            env = None if lesson else app.env
        branch = getattr(app, "replay_branch", None) if self.workspace == "replay" else None
        board = lesson.board if lesson else env.board if env is not None else None
        size = len(board) if board is not None else 15
        pygame.draw.rect(self.screen, (225, 214, 194), rect.move(0, 5), border_radius=12)
        self.screen.blit(self.board_surface(*rect.size), rect)
        x0, y0, step = self.grid_geometry(rect, size)
        edge = (size - 1) * step
        for i in range(size):
            x, y = round(x0 + i * step), round(y0 + i * step)
            pygame.draw.line(self.screen, GRID, (x, round(y0)), (x, round(y0 + edge)))
            pygame.draw.line(self.screen, GRID, (round(x0), y), (round(x0 + edge), y))
            if size <= 26 or i % 5 == 0:
                column = coord((i, 0))[:-1]
                column_width = self.font(11).size(column)[0]
                self.text(column, x - column_width // 2, rect.y + 5, 11, BOARD_INK)
                self.text(i + 1, rect.x + 7, y - 7, 11, BOARD_INK)
        if size == 15:
            for x, y in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
                pygame.draw.circle(self.screen, BOARD_INK, (round(x0 + x * step), round(y0 + y * step)), 3)
        if board is None:
            return
        if (self.workspace == "match" and not sandbox and app.human_turn and env.opening and
                env.phase == "place" and len(env.history_log) < len(TARAGUCHI_RADII)):
            center = (size - 1) / 2
            radius_at_stage = TARAGUCHI_RADII[len(env.history_log)] + 0.44
            span = round(2 * radius_at_stage * step)
            frame = pygame.Rect(round(x0 + (center - radius_at_stage) * step),
                                round(y0 + (center - radius_at_stage) * step), span, span)
            pygame.draw.rect(self.screen, ACCENT, frame, 2, border_radius=5)
        show_numbers = app.show_numbers and not sandbox and env is not None and step >= 12
        numbers = {tuple(action["move"]): i for i, action in enumerate(env.history_log, 1)} if show_numbers else {}
        radius = max(5, int(step * 0.41))
        last_move = env.last_move if env is not None else None
        branch_points = {tuple(action["move"]) for action in branch.actions if "move" in action} if branch else set()
        for x in range(size):
            for y in range(size):
                stone = board[x, y]
                if not stone:
                    continue
                center = round(x0 + x * step), round(y0 + y * step)
                if last_move == (x, y):
                    if (x, y) in branch_points:
                        pygame.draw.circle(self.screen, CYAN, center, radius + 2, 2)
                elif (x, y) in branch_points:
                    pygame.draw.circle(self.screen, CYAN, center, radius + 1, 2)
                sprite = self.stone_sprite(radius, stone == 1)
                self.screen.blit(sprite, sprite.get_rect(center=center))
                if last_move == (x, y) and (x, y) not in branch_points:
                    pin = (center[0] + radius - 2, center[1] - radius + 2) if show_numbers else center
                    pygame.draw.circle(self.screen, RED, pin, 4 if show_numbers else max(3, radius // 4))
                if show_numbers:
                    label = self.font(max(10, min(14, radius))).render(
                        str(numbers.get((x, y), "")), True, PAPER if stone == 1 else INK)
                    self.screen.blit(label, label.get_rect(center=center))
        if env is not None and env.game_over and env.reason == "five" and last_move is not None:
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cells = [last_move]
                for sign in (-1, 1):
                    x, y = last_move
                    while True:
                        x, y = x + sign * dx, y + sign * dy
                        if not (0 <= x < size and 0 <= y < size) or board[x, y] != env.winner:
                            break
                        cells.append((x, y))
                if len(cells) == 5 or (len(cells) > 5 and (env.rules == "freestyle" or env.winner == -1)):
                    cells.sort()
                    a, b = cells[0], cells[-1]
                    pygame.draw.line(self.screen, AMBER, (x0 + a[0] * step, y0 + a[1] * step),
                                     (x0 + b[0] * step, y0 + b[1] * step), 3)
                    break
        def mark(move, color, label=None, dashed=False):
            x, y = move
            center = round(x0 + x * step), round(y0 + y * step)
            if dashed:
                outline = pygame.Rect(center[0] - radius, center[1] - radius, radius * 2 + 1, radius * 2 + 1)
                for i in range(6):
                    pygame.draw.arc(self.screen, color, outline, i * pi / 3, i * pi / 3 + pi / 5, 2)
            else:
                pygame.draw.circle(self.screen, color, center, radius, 2)
            if label is not None:
                text = self.font(max(10, min(12, radius)), True).render(str(label), True, color)
                self.screen.blit(text, text.get_rect(center=center))

        if lesson:
            if not lesson.solved:
                for i, move in enumerate(lesson.marked_moves, 1):
                    mark(move, (31, 93, 97), i)
            for i, move in enumerate(lesson.offered_moves, 1):
                mark(move, (31, 93, 97), i)
            if lesson.selected_move:
                mark(lesson.selected_move, (39, 115, 110) if lesson.solved else (156, 49, 41))
            return
        if self.workspace == "practice":
            item, attempt = app.practice_item, app.practice_attempt
            if attempt is not None:
                mark(item.played_move, (156, 49, 41), "实")
                mark(item.better_move, (31, 93, 97), "荐")
                if attempt not in (item.played_move, item.better_move):
                    color = (31, 93, 97) if attempt in item.answers else (116, 82, 55)
                    mark(attempt, color, "答")
            elif app.hover_move is not None and env.can_place(*app.hover_move):
                mark(app.hover_move, (27, 106, 104))
            return
        if not sandbox:
            offers = app.offer_draft if self.workspace == "match" and app.offer_draft is not None else env.offered_moves
            for i, move in enumerate(offers, 1):
                mark(move, (35, 100, 101), i)
        if self.workspace == "replay":
            if branch is not None and app.hover_move is not None and env.can_place(*app.hover_move):
                mark(app.hover_move, (27, 106, 104))
            if app.replay_hint_row is not None:
                mark(app.replay_hint_row["move"], ACCENT, dashed=True)
            return
        candidates = app.analysis["results"] if sandbox else [
            row for row in app.analysis["results"] if row["move"] == app.preview_move]
        if not app.env.game_over and not app.timed_live:
            for i, row in enumerate(candidates):
                x, y = row["move"]
                if not board[x, y]:
                    mark((x, y), GREEN, i + 1)
            if not sandbox and app.hint_row is not None:
                mark(app.hint_row["move"], ACCENT, dashed=True)
        if (not sandbox and app.human_turn and app.pending_action is None and
                app.offer_draft is None and app.hover_move is not None):
            x, y = app.hover_move
            if env.can_place(x, y):
                ghost = pygame.Surface((2 * radius + 2, 2 * radius + 2), pygame.SRCALPHA)
                color = (34, 26, 20, 105) if env.current_player == 1 else (255, 249, 238, 155)
                pygame.draw.circle(ghost, color, (radius + 1, radius + 1), radius)
                self.screen.blit(ghost, (x0 + x * step - radius - 1, y0 + y * step - radius - 1))

    def draw_workbench_header(self, app):
        w = self.width
        self.brand(22)
        focus_x = w - 286 if self.compact else 132
        self.button("board_focus", "展开设置" if self.board_focus else "专注棋盘", (focus_x, 20, 75, 34), self.board_focus)
        mode_x = 146 if self.compact else 268
        self.button("mode_play", "人机对战", (mode_x, 20, 94, 34), app.mode == "play")
        self.button("mode_selfplay", "AI 自对弈", (mode_x + 100, 20, 98, 34), app.mode == "selfplay")
        if app.mode == "selfplay":
            self.button("pause", "继续" if app.paused else "暂停", (w - 204, 20, 78, 34))
        else:
            self.button("undo", "悔棋", (w - 204, 20, 78, 34), enabled=app.can_undo)
        self.button("new", "新对局", (w - 114, 20, 94, 34), primary=True)
        if self.board_focus:
            rule = "国际连珠" if app.rules == "renju" else "自由五子棋"
            seconds = app.search_settings["seconds"]
            self.text(f"{rule} · {app.model_button_label} · 每手 {seconds:g} 秒", 24, 85, 14, MUTED, max_width=w - 166)
            self.button("numbers", "序号：开" if app.show_numbers else "序号：关", (w - 124, 77, 104, 30), app.show_numbers)
            if self.compact:
                self.draw_compact_tabs(app, 116)
            return
        self.text("电脑执子", 24, 91, 14, MUTED)
        computer_black = app.computer_seat == 0 if app.rules == "renju" else app.ai_color == 1
        self.button("ai_black", "黑棋 · 先手", (100, 84, 114, 34), computer_black or app.mode == "selfplay", app.mode == "play")
        self.button("ai_white", "白棋 · 后手", (220, 84, 114, 34), not computer_black or app.mode == "selfplay", app.mode == "play")
        level_x, level_y = (100, 132) if self.compact else (470, 84)
        self.text("思考时间", 24 if self.compact else 392, level_y + 7, 14, MUTED)
        for index, (name, _, seconds) in enumerate(app.levels):
            self.button(f"level_{index}", f"{name} {seconds:g}s",
                        (level_x + index * 99, level_y, 93, 34),
                        app.level == index and "seconds" not in app.search_overrides, not app.timed_live)
        self.button("numbers", "序号：开" if app.show_numbers else "序号：关",
                    (w - 124, level_y, 104, 34), app.show_numbers)
        if self.compact:
            self.draw_compact_tabs(app, 180)
        options = (("rules_freestyle", "自由五子棋", app.rules == "freestyle", True),
                   ("rules_renju", "国际连珠", app.rules == "renju", True),
                   ("workspace_lesson", "规则教学", False, not app.timed_live))
        x, y = (482, 20) if w >= 1120 else (20, 219 if self.compact else 132)
        for key, label, selected, enabled in options:
            self.button(key, label, (x, y, 87, 29), selected, enabled)
            x += 92
        self.model_anchor = pygame.Rect(x, y, 111, 29)
        model_mode = "固定" if app.rules == "freestyle" and app.model_selection != "difficulty" else "模型"
        self.button("model_picker", f"{model_mode} · {app.model_button_label}", self.model_anchor, self.model_menu)
        if app.rules == "renju" and app.mode == "play":
            manual = app.env.adjudication == "manual"
            ruling_x, ruling_y = (780, 84) if w >= 1120 else (x + 116, y)
            self.button("adjudication", "手动裁定" if manual else "自动裁定",
                        (ruling_x, ruling_y, 77, 29), manual)
        practice_x, practice_y = (w - 211, 84) if w >= 1120 else (w - 105, y)
        self.button("workspace_practice", "实战题", (practice_x, practice_y, 82, 29), enabled=not app.timed_live)
        self.draw_difficulty(app)

    def draw_compact_tabs(self, app, y):
        tab_width = (self.width - 40) // 4
        self.panel(pygame.Rect(20, y, self.width - 40, 30), RAISED, 8)
        tabs = (("board", "对局"), ("analysis", "计时" if app.timed_live else "分析"), ("history", "棋谱"), ("sandbox", "沙盘"))
        for i, (key, label) in enumerate(tabs):
            self.button("tab_" + key, label, (23 + i * tab_width, y + 2, tab_width - 6, 26),
                        self.compact_tab == key, enabled=key != "sandbox" or not app.timed_live, quiet=True)

    def draw_difficulty(self, app):
        w = self.width
        y = 255 if self.compact else 125 if w >= 1120 else 170
        if app.rules == "renju" or app.model_selection != "difficulty":
            label = "搜索档位"
        else:
            label = "对手难度" if app.mode == "play" else "自弈难度"
        self.text(label, 24, y + 5, 14, MUTED)
        choices = [(key, item) for key, item in app.difficulties.items() if key != "max" or app.rules != "renju"]
        spacing = 60 if self.compact and len(choices) == 4 else 78
        for index, (key, (label, _, _, _)) in enumerate(choices):
            self.button(f"difficulty_{key}", label, (100 + index * spacing, y, spacing - 6, 28),
                        app.active_difficulty == key, not app.timed_live)
        search_x = 110 + len(choices) * spacing
        self.search_anchor = pygame.Rect(search_x, y, 106, 28)
        self.button("search_picker", "搜索调校" + (" · 自定" if app.search_overrides else ""),
                    self.search_anchor, self.search_menu, not app.timed_live)
        if app.requested_model == "max" or app.requested_model.startswith("distilled-"):
            message_x = self.search_anchor.right + 14
            self.text(app.model_message, message_x, y + 5, 12, MUTED, max_width=w - message_x - 22)

    def draw_header(self, app):
        left, right = self.margin, self.width - self.margin
        self.brand(left)
        start = left + (111 if self.compact else 138)
        for i, (key, label) in enumerate((("match", "对弈"), ("lesson", "闯关"), ("replay", "复盘"),
                                          ("practice", "实战题"))):
            self.button(f"workspace_{key}", label, (start + i * 76, 15, 66, 50), self.workspace == key,
                        enabled=key == "match" or not app.timed_live, flat=True)
        if self.workspace == "replay":
            self.button("numbers", "序号：开" if app.show_numbers else "序号：关",
                        (right - 92, 20, 92, 34), app.show_numbers)
        elif self.workspace == "practice":
            self.button("review_latest", "最近复盘", (right - 96, 20, 96, 34),
                        enabled=app.post_game_record is not None)

    def draw_model_menu(self, app):
        if not self.model_menu or self.model_anchor is None:
            return
        self.model_choices = app.model_options()
        right = self.model_anchor.right
        height = 99 + 33 * len(self.model_choices)
        top = min(self.model_anchor.bottom + 7, self.height - height - 12)
        rect = pygame.Rect(right - 278, top, 278, height)
        self.panel(rect.move(2, 4), (220, 229, 215))
        self.panel(rect)
        self.controls = {key: control for key, control in self.controls.items()
                         if control is None or not rect.colliderect(control)}
        self.text("对弈模型", rect.x + 13, rect.y + 10, 14, INK, True)
        self.text(app.model_message, rect.x + 13, rect.y + 33, 12, MUTED, max_width=rect.width - 26)
        for i, (profile, label) in enumerate(self.model_choices):
            row = pygame.Rect(rect.x + 11, rect.y + 57 + i * 33, rect.width - 22, 29)
            self.button("model_select_" + profile, label, row, app.model_selection == profile)
        self.button("open_model_folder", "打开模型目录", (rect.x + 11, rect.bottom - 34, rect.width - 22, 28))

    def draw_search_menu(self, app):
        if not self.search_menu or self.search_anchor is None:
            return
        rect = pygame.Rect(self.search_anchor.right - 396, self.search_anchor.bottom + 7, 396, 263)
        self.panel(rect.move(2, 4), (220, 229, 215))
        self.panel(rect)
        self.controls = {key: control for key, control in self.controls.items()
                         if control is None or not rect.colliderect(control)}
        self.text("搜索调校", rect.x + 13, rect.y + 10, 17, INK, True)
        self.text("经典深度用于经典引擎，神经树深度限制每条变化。", rect.x + 13, rect.y + 35, 12, MUTED)
        settings = app.search_settings
        for index, (key, (label, choices)) in enumerate(app.search_adjustments.items()):
            y = rect.y + 58 + 41 * index
            value = settings[key]
            self.text(label, rect.x + 13, y + 5, 14, INK)
            if key == "seconds":
                display = f"{value:g} 秒"
            elif value is None:
                display = "不限"
            else:
                display = f"{value:,} " + ("次" if key == "simulations" else "手")
            self.button(f"search_{key}_less", "−", (rect.x + 202, y, 32, 30), enabled=value != choices[0])
            value_width = self.font(15, bold=True).size(display)[0]
            self.text(display, rect.x + 290 - value_width // 2, y + 5, 15, INK, True)
            self.button(f"search_{key}_more", "+", (rect.right - 44, y, 32, 30), enabled=value != choices[-1])
        self.button("search_reset", "恢复预设", (rect.x + 13, rect.bottom - 38, 100, 28),
                    enabled=bool(app.search_overrides))

    def draw_index_history(self, values, x, y, width, height):
        pygame.draw.rect(self.screen, RAISED, (x, y, width + 1, height + 1), border_radius=3)
        for level in (0.25, 0.5, 0.75):
            guide = round(y + height * level)
            pygame.draw.line(self.screen, LINE if level == 0.5 else FAINT, (x, guide), (x + width, guide))
        previous = None
        for i, value in enumerate(values):
            if value is None:
                previous = None
                continue
            point = (round(x + i * width / max(1, len(values) - 1)), round(y + height * (1 - value / 100)))
            if previous is not None:
                pygame.draw.line(self.screen, ACCENT, previous, point, 2)
            pygame.draw.circle(self.screen, ACCENT, point, 2)
            previous = point

    @staticmethod
    def previous_index(values, cursor):
        return next(((i, values[i]) for i in range(cursor - 1, -1, -1) if values[i] is not None), (None, None))

    def position_meter(self, x, y, width, index):
        pygame.draw.rect(self.screen, FAINT, (x, y, width, 7), border_radius=4)
        middle = x + width // 2
        if index is not None:
            end = x + int(5 + (width - 10) * index / 100)
            color = ACCENT if end >= middle else AMBER
            pygame.draw.rect(self.screen, color, (min(end, middle), y, max(1, abs(end - middle)), 7), border_radius=4)
            pygame.draw.circle(self.screen, color, (end, y + 3), 5)
        pygame.draw.line(self.screen, MUTED, (middle, y - 2), (middle, y + 8))

    def draw_analysis(self, app, rect):
        short = rect.height < 400
        x, y, width = rect.x + 18, rect.y + (46 if short else 56), rect.width - 36
        if app.analysis["error"]:
            self.text("分析暂时中断", x, y, 18, RED, True)
            self.text(app.analysis["error"], x, y + 34, 13, MUTED, max_width=width)
            self.button("retry", "重新分析", (x, y + 75, width, 36), primary=True)
            return
        index = app.ai_index()
        side = "黑棋" if app.ai_color == 1 else "白棋"
        self.text(f"AI 优势指数 / {side}", x, y, 14, MUTED)
        self.text(f"{index:.1f}" if index is not None else "—", x + width - 60, y - 7, 23, GREEN, True)
        pygame.draw.rect(self.screen, LINE, (x, y + 30, width, 6), border_radius=3)
        if index is not None:
            pygame.draw.rect(self.screen, GREEN, (x, y + 30, max(1, round(width * index / 100)), 6), border_radius=3)
        best = app.analysis["results"][0] if app.analysis["results"] else {}
        neural = app.analysis.get("search_kind") == "neural" or best.get("source") == "neural_puct"
        cap = app.analysis.get("target_depth")
        depth = app.analysis["live_depth"]
        depth_text = "开局" if best.get("source") == "opening" else f"{depth} / {cap}" if cap else str(depth)
        visits = app.analysis.get("simulations_completed", best.get("simulations", 0)) or 0
        visit_cap = app.analysis.get("target_simulations")
        visit_text = f"{visits:,} / {visit_cap:,}" if visit_cap else f"{visits:,}"
        metrics = (("树深 / 上限" if neural and cap else "已探索深度", depth_text),
                   ("神经模拟" if neural else "搜索节点", visit_text if neural else f"{best.get('nodes', 0):,}"),
                   ("用时", f"{app.search_elapsed:.1f}s"))
        for i, (label, value) in enumerate(metrics):
            mx = x + i * width // 3
            self.text(label, mx, y + (44 if short else 52), 12, MUTED)
            self.text(value, mx, y + (63 if short else 73), 18, INK, True, max_width=width // 3 - 4)
        candidate_y = y + (95 if short else 112)
        self.text("候选落点", x, candidate_y, 14, INK, True)
        player = "黑方" if app.env.current_player == 1 else "白方"
        self.text(player + "视角", x + width - 68, candidate_y + 2, 12, MUTED)
        rows = app.analysis["results"][:5]
        row_top = candidate_y + 26
        footer_y = rect.bottom - 24
        row_height = min(37, max(23, (footer_y - row_top - 5) // 5))
        for i, row in enumerate(rows):
            ry = row_top + i * row_height
            target = pygame.Rect(x, ry, width, row_height - 3)
            self.controls[f"candidate_{i}"] = target
            if i == 0 or app.preview_move == row["move"]:
                pygame.draw.rect(self.screen, TINT, target, border_radius=6)
                pygame.draw.rect(self.screen, BRASS, (x, ry + 5, 3, target.height - 10), border_radius=2)
            elif target.collidepoint(pygame.mouse.get_pos()):
                pygame.draw.rect(self.screen, HOVER, target, border_radius=6)
            self.text(f"{i + 1:02d}", x + 10, ry + 4, 13, GREEN if i == 0 else MUTED, True)
            self.text(coord(row["move"]), x + 48, ry + 2, 16 if short else 17, INK, True)
            sign = "<= " if row.get("bound") == "upper" else ""
            self.text(f"{sign}{row['win_rate']:.1f}", x + width - 75, ry + 4, 14, GREEN if i == 0 else MUTED)
        if not rows:
            if app.analysis.get("model_loading"):
                message = "正在加载模型…"
            else:
                message = "正在搜索…" if app.analysis["is_computing"] else "暂无候选"
            self.text(message, x, row_top + 8, 14, MUTED)
        pv = best.get("pv", [])
        if rect.height >= 470:
            self.text("主变化", x, y + 338, 12, MUTED)
            self.text(" > ".join(coord(move) for move in pv[:5]) or "--",
                      x, y + 359, 14, INK, max_width=width)
        if rect.height >= 568 and sum(value is not None for value in app.index_history) >= 2:
            gy, gh = rect.bottom - 91, 50
            self.text("AI 指数走势", x, gy - 22, 12, MUTED)
            values = [v if v is None or app.ai_color == 1 else 100 - v for v in app.index_history]
            self.draw_index_history(values, x, gy, width, gh)
        odds = app.black_wdl()
        if odds is not None:
            text = "黑方 " + " / ".join(f"{tag}{p * 100:.1f}%" for tag, p in zip("胜和负", odds))
        elif app.analysis.get("model_error"):
            text = "模型读取失败，当前使用经典引擎"
        elif app.analysis.get("fast_hints"):
            text = "当前为快速提示 · Max 用于电脑回合"
        else:
            text = "优势指数，非统计胜率"
        self.text(text, x, footer_y, 11, MUTED, max_width=width)

    def draw_match_clocks(self, app, rect):
        env = app.env
        clock = env.match_clock
        times = app.match_times()
        x, y, width = rect.x + 18, rect.y + 50, rect.width - 36
        for row, (owner, color) in enumerate((("你", app.human_color), ("电脑", app.ai_color))):
            seat = env.seat_for_color(color)
            active = not clock.paused and seat == clock.active
            tile = pygame.Rect(x, y + row * 59, width, 50)
            self.panel(tile, TINT if active else RAISED, 7)
            side = "黑棋" if color == 1 else "白棋"
            flag = " · 超时" if times[seat] == 0 else " · 计时中" if active else ""
            self.text(f"{owner} · {side}{flag}", tile.x + 12, tile.y + 16, 14, INK)
            value = clock_text(times[seat])
            value_width = self.font(26, bold=True, serif=True).size(value)[0]
            self.text(value, tile.right - value_width - 12, tile.y + 8, 26,
                      RED if times[seat] == 0 else ACCENT if active else INK, True, serif=True)
        self.text("换色后，剩余时间随座位保留。", x, y + 129, 13, MUTED, max_width=width)
        self.text("行动后按钟，将计时交给对方。", x, y + 155, 13, MUTED, max_width=width)

    def draw_history(self, app, rect):
        self.draw_record_buttons(app, rect.x + 12, rect.y + 50, rect.width - 24)
        self.button("workspace_replay", "复盘本局", (rect.x + 12, rect.y + 86, 90, 28),
                    enabled=bool(app.env.actions) and not app.timed_live)
        x, y = rect.x + 18, rect.y + 126
        width = rect.width - 36
        self.text("手数", x, y, 13, MUTED)
        self.text("执棋", x + width // 3, y, 13, MUTED)
        self.text("坐标", x + 2 * width // 3, y, 13, MUTED)
        history = app.env.history_log
        positions = app.match_move_positions
        count = len(history)
        visible = max(1, (rect.height - 185) // 30)
        app.history_scroll = min(max(0, app.history_scroll), max(0, count - visible))
        start = max(0, count - visible - app.history_scroll)
        for row in range(start, min(count, start + visible)):
            yy = y + 26 + (row - start) * 30
            if not app.timed_live and row < len(positions):
                target = pygame.Rect(x - 4, yy - 2, width + 8, 27)
                self.controls[f"review_move_{positions[row]}"] = target
                if target.collidepoint(pygame.mouse.get_pos()):
                    pygame.draw.rect(self.screen, HOVER, target, border_radius=4)
            pygame.draw.line(self.screen, LINE, (x, yy + 25), (x + width, yy + 25))
            move = history[row]
            color = AMBER if row == count - 1 else INK
            self.text(row + 1, x, yy, 14, MUTED)
            self.text("黑棋" if move["player"] == 1 else "白棋", x + width // 3, yy, 14, color)
            self.text(coord(move["move"]), x + 2 * width // 3, yy, 15, color, True)
        if not history:
            self.text("等待第一手落子", x, y + 55, 14, MUTED)
        tail = " · 点棋步查看落子前的局面" if history and not app.timed_live else ""
        self.text(f"共 {len(history)} 手{tail}", x, rect.bottom - 27, 12, MUTED, max_width=width)

    def draw_side(self, app):
        tab = self.compact_tab if self.compact else self.tab
        if app.timed_live and tab == "sandbox":
            tab = "analysis"
        rect = self.side.copy()
        if tab == "analysis" and not self.compact:
            rect.height = min(rect.height, 590)
        self.panel(rect, elevated=True)
        if not self.compact:
            tab_width = (rect.width - 34) // 3
            for i, (key, label) in enumerate((("analysis", "比赛计时" if app.timed_live else "局势分析"),
                                             ("history", "棋谱"), ("sandbox", "沙盘"))):
                self.button("tab_" + key, label, (rect.x + 12 + i * (tab_width + 5), rect.y + 10, tab_width, 32),
                            tab == key, enabled=key != "sandbox" or not app.timed_live, quiet=True)
            pygame.draw.line(self.screen, LINE, (rect.x + 13, rect.y + 47), (rect.right - 13, rect.y + 47))
        else:
            self.text({"analysis": "比赛计时" if app.timed_live else "局势分析", "history": "对局棋谱", "sandbox": "候选沙盘"}[tab],
                      rect.x + 18, rect.y + 14, 18, INK, True)
        if tab == "analysis" and app.timed_live:
            self.draw_match_clocks(app, rect)
        elif tab == "analysis":
            self.draw_analysis(app, rect)
        elif tab == "history":
            self.draw_history(app, rect)
        else:
            size = min(rect.width - 24, rect.height - 126)
            sandbox = pygame.Rect(rect.centerx - size // 2, rect.y + 60, size, size)
            self.draw_board(app, sandbox, True)
            self.text("候选落点预览 · 下棋请用主棋盘", rect.x + 18, sandbox.bottom + 20, 13, MUTED,
                      max_width=rect.width - 36)

    def action_row(self, actions, x, y, width, *, accent=ACCENT, emphasize=()):
        cell = (width - 5 * (len(actions) - 1)) // len(actions)
        for i, (key, label, enabled) in enumerate(actions):
            self.button(key, label, (x + i * (cell + 5), y, cell, 29),
                        selected=key in emphasize, enabled=enabled, accent=accent)

    def draw_record_buttons(self, app, x, y, width):
        available = app.record is not None if self.workspace == "replay" else bool(app.env.actions)
        self.action_row((("record_export_json", "导出 JSON", available), ("record_export_sgf", "导出 SGF", available),
                         ("record_import", "导入 JSON", not app.timed_live), ("open_record_folder", "打开目录", True)), x, y, width)

    def draw_match(self, app):
        if not self.compact or self.compact_tab == "board":
            area = self.play_area
            env = app.env
            clock = env.match_clock
            status = "有一局尚未下完" if app.resume_session is not None else app.status_text
            if app.offer_draft is not None and app.human_turn:
                status = f"点击空点选择候选，再点一次可取消 · {len(app.offer_draft)}/10"
            width = area.width - (203 if env.adjudication == "manual" else 112)
            status_color = RED if app.analysis["error"] else GREEN
            pygame.draw.circle(self.screen, status_color, (area.x + 11, area.y + 17), 4)
            self.text(status, area.x + 22, area.y + 5, 19, status_color, True, max_width=width - 14)
            subtitle = app.computer_swap_notice or app.opening_prompt or app.match_hint_text
            if clock is not None:
                times = app.match_times()
                subtitle = "   /   ".join(label + " " + clock_text(times[env.seat_for_color(color)])
                                         for label, color in (("黑", 1), ("白", -1))) + (
                                             f"  ·  {app.computer_swap_notice}" if app.computer_swap_notice else "")
            elif app.opening_prompt and app.notice:
                subtitle = f"{app.notice} {app.opening_prompt}"
            if subtitle:
                self.text(subtitle, area.x + 8, area.y + 29, 13, MUTED,
                          max_width=area.width - (105 if app.can_request_hint else 16))
            if app.can_request_hint and app.resume_session is None:
                self.button("match_hint", "收起提示" if app.show_hint else "提示 H",
                            (area.right - 86, area.y + 24, 78, 23), app.show_hint)
            if env.adjudication == "manual":
                self.button("clock_toggle", "计时对弈" if clock is None else "改为不限时",
                            (area.right - 198, area.y + 7, 92, 29), clock is not None)
            if app.analysis["error"]:
                self.button("retry_board", "重试", (area.right - 100, area.y + 2, 92, 32))
            else:
                moves = len(env.history_log)
                move_label = f"共 {moves} 手" if env.game_over else f"第 {moves + 1} 手"
                self.text(move_label, area.right - 80, area.y + 10, 13, MUTED)
                if app.human_turn and env.rules == "renju" and not env.opening:
                    self.button("pass", "停着", (area.right - 145, area.y + 2, 54, 27))
            opening_actions = ()
            if app.human_turn and app.offer_draft is not None:
                opening_actions = (("offer_cancel", "取消提案", True), ("offer_submit", "提交十个候选", len(app.offer_draft) == 10))
            elif app.human_turn and env.phase in ("swap", "fifth"):
                opening_actions = (("swap_yes", "换色", True), ("swap_no", "保留颜色", True))
                if env.phase == "fifth":
                    opening_actions += (("offer_start", "提十个候选", True),)
            if env.adjudication == "manual" and not env.game_over:
                labels = {"five": "报胜：五连", "double_four": "报胜：双四", "double_three": "报胜：双三",
                          "overline": "报胜：黑方长连", "timeout": "申告超时"}
                opening_actions += tuple((f"claim_{reason}", labels[reason], True) for reason in app.human_claims)
                if app.post_move_claim and clock is None:
                    opening_actions += (("continue_match", "继续行棋", True),)
                elif app.human_turn and not env.opening:
                    draw_offer = "取消随手提和" if app.offer_draw_on_move else "随下一手提和"
                    opening_actions += (("draw_next", draw_offer, env.phase == "place"), ("resign", "认输", True))
                    if env.draw_offer == app.ai_color:
                        opening_actions += (("accept_draw", "同意和棋", True),)
            if app.timed_live:
                if not clock.paused and clock.next_seat is not None and clock.active != app.computer_seat:
                    opening_actions += (("clock_press", "按钟", True),)
                opening_actions += (("clock_pause", "恢复计时" if clock.paused else "裁判停钟", True),)
            if opening_actions:
                self.action_row(opening_actions, area.x, area.y + 56, min(590, area.width),
                                emphasize=("swap_yes", "swap_no", "offer_start"))
            if env.game_over:
                actions = (("review_final_move", "复盘末着", bool(app.match_move_positions)),
                           ("board_replay", "查看棋谱", bool(env.actions)))
                has_review = app.post_game_origin is env
                if has_review and app.post_game_record is not None:
                    actions = (("review_latest", "赛后复盘", True),) + actions
                self.action_row(actions, area.x + 8, area.y + 29, min(108 * len(actions), area.width - 16),
                                emphasize=("review_latest",) if len(actions) == 3 else ("review_final_move",))
                if has_review:
                    self.text(app.post_game_text, area.x + 8, area.y + 63, 13, CYAN, max_width=area.width - 16)
                self.place_board(84 if has_review else 65)
            if env.rules == "renju":
                self.place_board(100)
            if app.resume_session is not None:
                saved = app.resume_session.record
                rule = "国际连珠" if saved.rules == "renju" else "自由五子棋"
                self.button("resume_match", "继续上局", (area.x + 8, area.y + 33, 102, 29), primary=True)
                self.text(f"{rule} · 已下 {app.resume_session.move_count} 手", area.x + 120, area.y + 40, 13, MUTED,
                          max_width=area.width - 130)
                self.place_board(69)
            self.draw_board(app, self.board_rect)
        if not self.compact or self.compact_tab != "board":
            self.draw_side(app)

    def paragraph(self, value, x, y, width, limit, color=MUTED):
        font = self.font(14)
        lines, line = [], ""
        for character in value:
            if line and font.size(line + character)[0] > width:
                lines.append(line)
                line = character
            else:
                line += character
        if line:
            lines.append(line)
        for i, row in enumerate(lines[:limit]):
            if i == limit - 1 and len(lines) > limit:
                row += "…"
            self.text(row, x, y + i * 18, 14, color, max_width=width)

    def draw_lesson(self, app):
        lesson = app.lesson
        rect = self.play_area if self.compact else self.side
        x, y, width = rect.x + 13, rect.y + 10, rect.width - 26
        self.panel(rect)
        label = f"第 {lesson.index + 1} / {len(LESSONS)} 关 · {lesson.title}"
        self.text(label, x, y, 23, INK, True, serif=True)
        self.paragraph(lesson.instruction, x, y + 32, width, 2 if self.compact else 3, INK)
        if getattr(app, "lesson_hint", False):
            self.paragraph(lesson.hint, x, y + (69 if self.compact else 92), width, 2 if self.compact else 3)
        self.paragraph(lesson.feedback, x, y + (106 if self.compact else 152), width,
                         2 if self.compact else 3, CYAN if lesson.solved else INK)
        buttons_y = y + (144 if self.compact else 215)
        if lesson.phase == "swap" and not lesson.solved:
            self.action_row((("lesson_swap_yes", "换色", True), ("lesson_swap_no", "保留颜色", True)), x, buttons_y, width)
            buttons_y += 35
            if self.compact:
                self.place_board(225)
        self.action_row((("lesson_prev", "上一关", lesson.index > 0), ("lesson_retry", "重试", True),
                         ("lesson_hint", "收起提示" if getattr(app, "lesson_hint", False) else "提示", True),
                         ("lesson_next", "下一关", lesson.solved and lesson.index < len(LESSONS) - 1)), x, buttons_y, width)
        if not self.compact:
            label = "课程已完成" if lesson.finished else "已通过" if lesson.solved else "连珠规则练习"
            self.text(label, self.play_area.x + 8, self.play_area.y + 8, 18, CYAN, True, serif=True)
            path_y = buttons_y + 55
            pygame.draw.line(self.screen, LINE, (x, path_y - 11), (x + width, path_y - 11))
            self.text("课程路线", x, path_y, 17, INK, True, serif=True)
            for i, item in enumerate(LESSONS):
                stage_y = path_y + 31 + i * 23
                if stage_y + 20 > rect.bottom - 12:
                    break
                color = AMBER if i == lesson.index else CYAN if item.key in lesson.completed else MUTED
                pygame.draw.circle(self.screen, color, (x + 6, stage_y + 10), 4, 0 if i == lesson.index else 1)
                self.text(item.title, x + 22, stage_y, 14, color)
        self.draw_board(app, self.board_rect)

    def draw_practice(self, app):
        item, answer = app.practice_item, app.practice_attempt
        rect = (self.play_area if self.compact else self.side).copy()
        if not self.compact:
            rect.height = 154 if item is None else 224 if answer is None else 304
        x, y, width = rect.x + 14, rect.y + 11, rect.width - 28
        self.panel(rect, elevated=not self.compact)
        self.text("实战题", x, y, 23, INK, True, serif=True)
        if item is None:
            self.paragraph("完成人机对局后，可以重做复盘找到的关键失误。", x, y + 38, width, 2, INK)
            self.text(app.post_game_text, x, y + 78, 13, CYAN, max_width=width)
            self.button("practice_back", "返回", (x, y + 105, 81, 29))
            return
        items = app.practice_items
        index = next(i for i, entry in enumerate(items) if entry.id == item.id)
        color = "黑" if item.player == 1 else "白"
        solved = " · 已答对" if app.practice_book.solved(item.id) else ""
        label = f"{index + 1}/{len(items)} · 实战第 {item.move_number} 手 · {color}先{solved}"
        self.text(label, x + 85, y + 8, 13, MUTED, max_width=width - 85)
        completed = sum(app.practice_book.solved(entry.id) for entry in items)
        attempts = app.practice_book.attempts(item.id)
        progress = f"已完成 {completed}/{len(items)} · 待练 {len(items) - completed} · 本题已答 {attempts} 次"
        self.text(progress, x, y + 31, 12, MUTED, max_width=width)
        self.paragraph(item.prompt, x, y + 53, width, 2, INK)
        if answer is not None:
            correct = answer in item.answers
            if correct:
                feedback = "命中复盘建议" if item.category == "search" else "答对了"
                details = f"{feedback} {coord(answer)} · 实战 {coord(item.played_move)}"
                alternative = next((move for move in item.answers if move != answer), None)
                if alternative is not None:
                    details += f" · 也可下 {coord(alternative)}"
            else:
                feedback = "未命中本次复盘建议" if item.category == "search" else "这一手还未化解局面"
                details = f"{feedback} · 实战 {coord(item.played_move)} · 建议 {coord(item.better_move)}"
            if item.opponent_reply is not None:
                details += f" · 原着让对手可下 {coord(item.opponent_reply)}"
            if not self.compact:
                pygame.draw.rect(self.screen, TINT if correct else RAISED, (x - 3, y + 83, width + 6, 43), border_radius=6)
            self.paragraph(details, x, y + 89, width, 2, CYAN if correct else INK)
            self.paragraph(item.explanation, x, y + (129 if self.compact else 135), width, 2 if self.compact else 4)
        else:
            self.text("在棋盘上选一手，作答后看实战与建议。", x, y + 92, 13, MUTED, max_width=width)
        buttons_y = y + (166 if self.compact else 132 if answer is None else 211)
        has_next = index + 1 < len(items)
        has_unsolved = app.next_unsolved_practice is not None
        correct = answer in item.answers
        actions = (("practice_back", "返回", True), ("practice_prev", "上一题", index > 0),
                   ("practice_retry", "重试", answer is not None), ("practice_next", "下一题", has_next))
        if self.compact:
            actions += (("practice_unsolved", "下一待练", has_unsolved),)
            self.place_board(212)
        else:
            self.button("practice_unsolved", "下一待练", (x + width - 112, buttons_y + 36, 112, 29),
                        enabled=has_unsolved, primary=correct)
        emphasized = "practice_unsolved" if has_unsolved else "practice_next" if has_next else None
        self.action_row(actions, x, buttons_y, width, emphasize=(emphasized,) if correct else ())
        self.draw_board(app, self.board_rect)

    @staticmethod
    def replay_label(cursor, actions):
        if cursor == 0:
            return "初始局面"
        action = actions[cursor - 1]
        kind = action["kind"]
        if kind == "move":
            message = "落子 " + coord(action["move"])
        elif kind == "select":
            message = "选五 " + coord(action["move"])
        elif kind == "swap":
            message = "换色" if action["swap"] else "保留颜色"
        elif kind == "clock":
            if action["op"] == "elapsed":
                message = f"用时 {action['ms'] / 1000:.2f} 秒"
            else:
                message = {"press": "按钟", "pause": "停钟", "resume": "恢复计时"}[action["op"]]
        else:
            message = {"offer": "提十个候选", "pass": "停着", "claim": "申告胜利", "offer_draw": "提和",
                       "accept_draw": "同意和棋", "resign": "认输"}[kind]
        return f"{cursor}  {message}"

    def replay_rows(self, app, rect, actions, variations, active):
        cursor = app.replay_cursor
        total = len(actions)
        x, y = rect.x + 22, rect.y + (170 if app.replay_post_game else 130)
        self.text("实战主线", x + 24, y, 17, INK, True, serif=True)
        pygame.draw.circle(self.screen, AMBER, (x + 5, y + 13), 6, 1)
        pygame.draw.circle(self.screen, AMBER, (x + 5, y + 13), 2)
        rows_y = y + 31
        available = rect.bottom - rows_y - 30
        reserved = min(len(variations), 4) * 29 + 26 if variations else 0
        if active is not None and active.actions:
            reserved += 29
        shown = min(total + 1, 8, max(2, (available - reserved) // 29))
        start = min(max(0, cursor - shown // 2), max(0, total + 1 - shown))
        rows = range(start, start + shown)
        last_y = rows_y + shown * 29 - 15
        pygame.draw.line(self.screen, (128, 96, 60), (x + 5, y + 22), (x + 5, last_y))
        for i, index in enumerate(rows):
            row = pygame.Rect(x + 25, rows_y + i * 29, rect.right - x - 43, 26)
            selected = index == cursor
            self.controls[f"replay_{index}"] = row
            hovered = row.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, TINT if selected else HOVER if hovered else RAISED if i % 2 == 0 else PAPER,
                             row, border_radius=5)
            if selected:
                pygame.draw.rect(self.screen, (152, 110, 65), row, 1, border_radius=5)
                pygame.draw.line(self.screen, AMBER, (x + 5, row.centery), (row.left - 7, row.centery))
                pygame.draw.circle(self.screen, AMBER, (row.left - 7, row.centery), 4)
            self.text(self.replay_label(index, actions), row.left + 13, row.top + 4,
                      14, AMBER if selected else INK, serif=True)
        if not variations:
            return
        variations_y = rows_y + shown * 29 + 12
        pygame.draw.line(self.screen, (66, 114, 111), (x + 5, last_y), (x + 5, variations_y + 8))
        budget = rect.bottom - 26 - (variations_y + 26) - (23 if active is not None and active.actions else 0)
        capacity = max(1, budget // 29)
        title = "试走变化 · 滚轮浏览" if len(variations) > capacity else "试走变化"
        self.text(title, x + 24, variations_y, 16, CYAN, True, serif=True)
        variations_y += 26
        for i in self.variation_indexes(app.history_scroll, len(variations), capacity):
            variation = variations[i]
            if variations_y + 25 > rect.bottom - 26:
                break
            row = pygame.Rect(x + 25, variations_y, rect.right - x - 43, 25)
            pygame.draw.line(self.screen, (66, 114, 111), (x + 5, row.centery), (row.left - 7, row.centery))
            pygame.draw.line(self.screen, (66, 114, 111), (x + 5, variations_y - 17), (x + 5, row.centery))
            pygame.draw.circle(self.screen, CYAN, (row.left - 7, row.centery), 4, 1)
            title = f"{variation.name} · 从 {variation.base} 起 · {len(variation.actions)} 手"
            self.button(f"variation_{i}", title, row, active is variation, accent=CYAN)
            variations_y += 29
            if active is variation and variation.actions and variations_y + 23 < rect.bottom - 26:
                steps = " › ".join(coord(action["move"]) for action in variation.actions if "move" in action)
                self.text(steps, row.left + 10, variations_y + 1, 13, MUTED, max_width=row.width - 20)
                variations_y += 23

    @staticmethod
    def variation_indexes(scroll, count, capacity):
        start = max(0, count - capacity - scroll // 3)
        return range(start, min(count, start + capacity))

    def snapshot(self, record, env, index, rect, label, selected):
        if index not in self.snapshots:
            board = env.board if env is not None else record.position_at(index).board
            size = len(board)
            tile = pygame.Surface((56, 56))
            tile.fill(BOARD)
            step = 48 / max(1, size - 1)
            for i in range(size):
                offset = round(4 + i * step)
                pygame.draw.line(tile, GRID, (offset, 4), (offset, 52))
                pygame.draw.line(tile, GRID, (4, offset), (52, offset))
            for x, y in np.argwhere(board):
                color = (37, 30, 25) if board[x, y] == 1 else (248, 242, 230)
                pygame.draw.circle(tile, color, (round(4 + x * step), round(4 + y * step)), 2)
            self.snapshots[index] = tile
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        self.panel(rect, TINT if selected else HOVER if hovered else RAISED, 8)
        if selected:
            pygame.draw.rect(self.screen, (152, 110, 65), rect, 1, border_radius=8)
        self.screen.blit(self.snapshots[index], (rect.x + 5, rect.y + 5))
        self.text(f"操作 {index}", rect.x + 71, rect.y + 12, 15, AMBER if selected else INK, True, serif=True)
        self.text(label, rect.x + 71, rect.y + 34, 12, MUTED, max_width=rect.width - 77)
        self.controls[f"replay_snapshot_{index}"] = rect

    def draw_replay_dock(self, app, actions, variations, active):
        rect = self.replay_dock
        self.panel(rect)
        cursor, total = app.replay_cursor, len(actions)
        nav_width = 173 if self.compact else 202
        self.action_row((("replay_first", "起点", cursor > 0), ("replay_prev", "上一步", cursor > 0),
                         ("replay_next", "下一步", cursor < total), ("replay_last", "末尾", cursor < total)),
                        rect.x + 13, rect.y + 12, nav_width)
        x = rect.x + nav_width + 36
        graph_right = rect.right - 20
        graph_width = graph_right - x
        if not total:
            self.text("落子后，时间轴会记录棋局进程。", x, rect.y + 18, 14, MUTED)
            return
        self.replay_timeline = pygame.Rect(x, rect.y + 7, graph_width + 1, 37)
        center_y = rect.y + 22
        scale = graph_width / total

        def point(index):
            return round(x + scale * index)

        pygame.draw.line(self.screen, (123, 117, 106), (x, center_y), (graph_right, center_y))
        for index in range(0, total + 1, max(1, round(4 / scale))):
            pygame.draw.circle(self.screen, MUTED, (point(index), center_y), 2)
        pygame.draw.circle(self.screen, MUTED, (graph_right, center_y), 2)
        if app.replay_post_game:
            for item in app.post_game_puzzles:
                pygame.draw.circle(self.screen, RED, (point(item.cursor), center_y - 8), 3)
        for i, variation in enumerate(variations):
            branch_x = point(variation.base)
            branch_end = min(graph_right, max(branch_x + 3, point(variation.base + len(variation.actions))))
            branch_y = center_y - 7 - i % 3 * 3
            pygame.draw.line(self.screen, CYAN if active is variation else (92, 139, 137),
                             (branch_x, branch_y), (branch_end, branch_y), 2)
            pygame.draw.circle(self.screen, CYAN, (branch_x, branch_y), 2)
        checkpoint = max(1, cursor // 2) if cursor > 1 else total // 2
        if rect.height >= 190 and checkpoint != cursor and 0 < checkpoint < total:
            flag_x = point(checkpoint)
            pygame.draw.line(self.screen, CYAN, (flag_x, center_y - 13), (flag_x, center_y - 4))
            pygame.draw.polygon(self.screen, CYAN, ((flag_x, center_y - 13), (flag_x + 7, center_y - 13),
                                                   (flag_x + 5, center_y - 8), (flag_x, center_y - 8)))
        step = max(1, (total * 58 + graph_width - 1) // graph_width)
        current_x = point(cursor)
        for index in sorted({*range(0, total + 1, step), total, cursor}):
            px = point(index)
            if index == cursor or abs(px - current_x) >= 24:
                self.text(index, px - (4 * len(str(index))), center_y + 10, 11,
                          AMBER if index == cursor else MUTED, index == cursor, serif=True)
        pygame.draw.circle(self.screen, TINT, (current_x, center_y), 8)
        pygame.draw.circle(self.screen, AMBER, (current_x, center_y), 5)
        if self.replay_timeline.collidepoint(pygame.mouse.get_pos()):
            hover_x = point(self.replay_ply_at(pygame.mouse.get_pos(), total))
            if hover_x != current_x:
                pygame.draw.circle(self.screen, INK, (hover_x, center_y), 5, 1)

        graph_y = rect.y + 55
        chart_height = 44 if self.compact else 55
        self.text("黑方优势走势", rect.x + 16, graph_y + 8, 14, INK, True, serif=True)
        values = [action.get("win_rate_before_move") if action["kind"] == "move" else None for action in actions]
        values.append(None if app.record.winner is None else 50 + 50 * app.record.winner)
        self.draw_index_history(values, x, graph_y, graph_width, chart_height)
        pygame.draw.line(self.screen, (148, 111, 65), (current_x, graph_y), (current_x, graph_y + chart_height))
        current = values[cursor]
        prior_cursor, prior = self.previous_index(values, cursor)
        if current is not None:
            summary = f"指数 {current:.1f}" if prior is None else f"指数 {current:.1f} · {current - prior:+.1f} 分"
        else:
            summary = "此处未记录评估" if prior is None else f"上次操作 {prior_cursor} · {prior:.1f}"
        self.text(summary, rect.x + 16, graph_y + 30, 11, MUTED, max_width=nav_width)
        if not any(v is not None for v in values):
            self.text("棋谱尚无已保存的优势评估", x + 10, graph_y + 12, 12, MUTED)

        if rect.height >= 190:
            if self.snapshot_record is not app.record:
                self.snapshot_record = app.record
                self.snapshots.clear()
            snapshots_y = rect.y + 124
            self.text("局面快照", rect.x + 16, snapshots_y + 21, 14, INK, True, serif=True)
            card_width = min(211, (graph_width - 14) // 2)
            indexes = sorted({checkpoint, cursor})
            left = [min(max(x, point(index) - card_width // 2), graph_right - card_width) for index in indexes]
            if len(left) == 2 and left[1] - left[0] < card_width + 12:
                left[0] = min(left[0], graph_right - 2 * card_width - 12)
                left[1] = left[0] + card_width + 12
            for index, position in zip(indexes, left):
                card = pygame.Rect(position, snapshots_y, card_width, 66)
                active_main = app.replay_env if index == cursor and active is None else None
                label = "当前位置" if index == cursor else "较早局面"
                anchor_x = point(index)
                accent = (148, 111, 65) if index == cursor else (82, 117, 115)
                pygame.draw.line(self.screen, accent, (anchor_x, graph_y + chart_height),
                                 (anchor_x, snapshots_y - 6))
                self.snapshot(app.record, active_main, index, card, label, index == cursor)

    def draw_replay(self, app):
        rect = self.play_area if self.compact else self.side
        x, y, width = rect.x + 14, rect.y + 9, rect.width - 28
        self.panel(rect)
        record, env, cursor = app.record, app.replay_env, app.replay_cursor
        actions = record.actions if record is not None else []
        variations = getattr(app, "variations", [])
        active = getattr(app, "replay_branch", None)
        rule = "国际连珠" if record is not None and record.rules == "renju" else "自由五子棋"
        self.text("棋谱", x, y - 1, 25, INK, True, serif=True)
        count = f"{rule} · 操作 {cursor}/{len(actions)}" if record is not None else "导入 JSON 棋谱"
        self.text(count, x + 67, y + 9, 13, MUTED, max_width=width - 67)
        study_y = y + 34
        self.draw_record_buttons(app, x, y + 69, width)
        suggestion = app.replay_suggestion_move
        branch_width = 104 if active is None else 174
        study_width = 0
        if env is not None:
            pending = app.replay_analysis.get("is_computing", False)
            study_actions = 2 if suggestion is not None else 1
            action_width = min(100, (width - branch_width) // study_actions - 6)
            analyze_label = "分析 A" if action_width < 84 else "分析此处 A"
            self.button("replay_study", "分析中" if pending else analyze_label,
                        (x, study_y, action_width, 29), enabled=app.can_analyze_replay and not pending,
                        primary=app.replay_hint_row is None and suggestion is None)
            study_width = action_width + 6
            if suggestion is not None:
                self.button("replay_try", "试走建议", (x + study_width, study_y, action_width, 29), primary=True)
                study_width += action_width + 6
        if active is None:
            self.button("variation_start", "新建试走", (x + study_width, study_y, branch_width, 29),
                        enabled=app.can_start_variation)
        else:
            self.action_row((("variation_undo", "撤回试走", bool(active.actions)), ("variation_exit", "返回实战", True)),
                            x + study_width, study_y, branch_width, accent=CYAN)
        variation_width = study_width + branch_width + 6
        if env is not None and env.match_clock is not None:
            times = "   /   ".join(label + " " + clock_text(env.match_clock.remaining[env.seat_for_color(color)])
                                   for label, color in (("黑", 1), ("白", -1)))
            self.text(times, x + variation_width, study_y + 5, 13, MUTED, max_width=width - variation_width)

        if self.compact:
            capacity = max(0, (width - variation_width) // 92)
            if len(variations) > capacity:
                self.text("滚轮浏览变化", rect.right - 107, y + 9, 12, CYAN)
            for position, i in enumerate(self.variation_indexes(app.history_scroll, len(variations), capacity)):
                variation = variations[i]
                self.button(f"variation_{i}", variation.name, (x + variation_width + position * 92, study_y, 86, 29),
                            active is variation, accent=CYAN)
        elif record is not None:
            self.replay_rows(app, rect, actions, variations, active)
            result = {None: "棋局未结束", 0: "和棋", 1: "黑胜", -1: "白胜"}[record.winner]
            if record.reason == "timeout":
                result += " · 对方超时"
            elif record.reason == "both_flags":
                result += " · 双方超时"
            self.text(result, x, rect.bottom - 24, 12, MUTED)
            title = f"{active.name} · 试走 {len(active.actions)} 手" if active is not None else "棋局复盘"
            self.text(title, self.play_area.x, self.play_area.y + 6, 23,
                      CYAN if active is not None else INK, True, serif=True)
        if app.replay_post_game:
            item = app.current_review_puzzle
            label = app.post_game_text
            if item is not None:
                kind = "复盘建议" if item.category == "search" else "关键失误"
                label = f"{kind} · 第 {item.move_number} 手实战下在 {coord(item.played_move)}"
            self.text(label, x, y + 104, 13, CYAN, max_width=width)
            cursors = [item.cursor for item in app.post_game_puzzles]
            if cursors:
                self.action_row((("review_mistake_prev", "上一处", any(base < cursor for base in cursors)),
                                 ("review_mistake_next", "下一处", any(base > cursor for base in cursors)),
                                 ("review_practice", "练这题", item is not None)),
                                x, y + 125, min(width, 267), emphasize=("review_practice",) if item else ())
            if self.compact:
                self.place_board(184 if cursors else 148)
        if not self.compact:
            self.place_board(62)
        self.draw_board(app, self.board_rect)
        hint_offset = 110
        if app.replay_post_game:
            hint_offset = 166 if app.post_game_puzzles else 130
        hint_y = self.play_area.y + (hint_offset if self.compact else 42)
        self.text(app.replay_hint_text, self.play_area.x + 8, hint_y, 13, CYAN, max_width=self.play_area.width - 16)
        self.draw_replay_dock(app, actions, variations, active)

    def draw(self, app):
        self.layout(app.workspace)
        shown_env = app.replay_env if self.workspace == "replay" else app.practice_env if self.workspace == "practice" else None
        self.board_size = shown_env.board_size if shown_env is not None else 15
        self.controls = {}
        self.replay_timeline = pygame.Rect(0, 0, 0, 0)
        self.model_anchor = None
        self.search_anchor = None
        self.screen.fill(BG)
        self.screen.fill(PINE, (0, 0, self.width, BAR_HEIGHT))
        pygame.draw.line(self.screen, BRASS, (0, BAR_HEIGHT), (self.width, BAR_HEIGHT))
        if app.workspace == "match":
            self.draw_workbench_header(app)
        else:
            self.draw_header(app)
        if self.workspace == "lesson":
            self.draw_lesson(app)
        elif self.workspace == "practice":
            self.draw_practice(app)
        elif self.workspace == "replay":
            self.draw_replay(app)
        else:
            self.draw_match(app)
        footer = "国际连珠 · Taraguchi-10" if app.env.rules == "renju" else "自由五子棋 · 黑先 · 无禁手"
        if self.workspace == "match" and app.mode == "selfplay":
            footer += f"   黑胜 {app.counts[1]} / 白胜 {app.counts[-1]} / 和棋 {app.counts[0]}"
        if self.workspace != "match":
            footer = {"replay": "拖动时间轴查看局面 · ← / → 逐步复盘", "lesson": "国际连珠 · 规则闯关",
                      "practice": "从你的实战局面重练 · Esc 返回"}[self.workspace]
            if self.workspace == "practice" and shown_env is not None:
                rule = "国际连珠" if shown_env.rules == "renju" else "自由五子棋"
                footer = f"{rule} · {footer}"
        pygame.draw.line(self.screen, LINE, (20, self.height - 34), (self.width - 20, self.height - 34))
        show_shortcut = self.workspace == "match" and self.width >= 800
        self.text(app.notice or footer, 22, self.height - 26, 12, MUTED,
                  max_width=self.width - 180 if show_shortcut else self.width - 44)
        if show_shortcut:
            self.text("F  展开设置" if self.board_focus else "F  专注棋盘", self.width - 110, self.height - 26, 12, MUTED)
        self.draw_model_menu(app)
        self.draw_search_menu(app)
        if app.pending_action is not None:
            shade = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
            shade.fill((49, 65, 55, 98))
            self.screen.blit(shade, (0, 0))
            box = pygame.Rect(self.width // 2 - 210, self.height // 2 - 96, 420, 192)
            self.panel(box)
            self.text("开始新对局？", box.x + 24, box.y + 23, 26, INK, True, serif=True)
            warning = "上次保存的对局将由新对局替换。" if app.resume_session is not None else "当前棋局将结束，执子与模式按新选择设置。"
            self.text(warning, box.x + 24, box.y + 70, 14, MUTED)
            self.controls = {}
            keep_label = "保留上次存档" if app.resume_session is not None else "保留当前棋局"
            self.button("cancel", keep_label, (box.x + 24, box.bottom - 60, 168, 36))
            self.button("confirm", "开始新对局", (box.x + 212, box.bottom - 60, 184, 36), primary=True)
        pygame.display.flip()
