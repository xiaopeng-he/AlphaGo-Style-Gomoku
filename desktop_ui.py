"""Desktop board, lesson, practice, and replay views for 弈鉴."""
from math import pi, sin

import numpy as np
import pygame

from env import TARAGUCHI_RADII
from lessons import LESSONS

# Palette: Refined Pine, Warm Parchment & Kaya Wood
BG = (244, 240, 231)
PAPER = (255, 253, 248)
RAISED = (249, 246, 238)
TROUGH = (237, 231, 219)
HOVER = (239, 234, 222)
SHADOW_SOFT = (230, 223, 209)
SHADOW_DEEP = (218, 210, 194)

INK = (24, 42, 36)
MUTED = (92, 106, 96)
SUBTLE = (132, 143, 134)
LINE = (220, 212, 196)
FAINT = (234, 228, 215)

PINE = (17, 44, 37)
PINE_SURFACE = (28, 61, 52)
PINE_HOVER = (40, 79, 67)
PINE_EDGE = (60, 92, 80)

BRASS = (188, 145, 84)
GOLD = (236, 208, 162)
GOLD_HOVER = (245, 222, 182)

GREEN = (28, 96, 72)
ACCENT = GREEN
TINT = (225, 239, 230)
TINT_EDGE = (146, 179, 159)

AMBER = (156, 88, 42)
AMBER_SOFT = (248, 237, 223)
AMBER_EDGE = (212, 168, 122)

CYAN = (46, 108, 102)
CYAN_TINT = (226, 240, 238)
CYAN_EDGE = (132, 176, 170)

RED = (176, 54, 48)
RED_SOFT = (250, 234, 232)

BOARD = (228, 191, 132)
BOARD_FRAME = (158, 114, 66)
BOARD_BEVEL = (244, 217, 168)
GRID = (114, 86, 54)
BOARD_INK = (94, 67, 38)

BAR_HEIGHT = 62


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
        pygame.display.set_caption("弈鉴 · 五子棋对弈与复盘")
        self.fonts = {}
        self.board_surfaces = {}
        self.stone_sprites = {}
        self.snapshot_record = None
        self.snapshots = {}
        self.controls = {}
        self.advanced_menu = False
        self.advanced_anchor = None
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
            family = "simsun,mingliu,microsoftyahei" if serif and size >= 20 else "microsoftyahei,simhei"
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

    def pill(self, label, x, y, *, bg=RAISED, color=MUTED, edge=LINE, size=12, bold=False, pad_x=10, height=24):
        font = self.font(size, bold)
        tw = font.size(label)[0]
        rect = pygame.Rect(int(x), int(y), tw + pad_x * 2, height)
        pygame.draw.rect(self.screen, bg, rect, border_radius=height // 2)
        if edge is not None:
            pygame.draw.rect(self.screen, edge, rect, 1, border_radius=height // 2)
        surf = font.render(label, True, color)
        self.screen.blit(surf, surf.get_rect(center=rect.center))
        return rect

    def mini_stone(self, center, black, radius=6):
        cx, cy = int(center[0]), int(center[1])
        pygame.draw.circle(self.screen, (180, 170, 154), (cx, cy + 1), radius)
        if black:
            pygame.draw.circle(self.screen, (22, 30, 27), (cx, cy), radius)
            pygame.draw.circle(self.screen, (78, 92, 85), (cx - radius // 3, cy - radius // 3), max(1, radius // 3))
        else:
            pygame.draw.circle(self.screen, (152, 138, 118), (cx, cy), radius)
            pygame.draw.circle(self.screen, (250, 247, 240), (cx, cy), max(1, radius - 1))
            pygame.draw.circle(self.screen, (255, 255, 255), (cx - radius // 3, cy - radius // 3), max(1, radius // 3))

    def button(self, key, label, rect, selected=False, enabled=True, primary=False, *, accent=ACCENT, flat=False, quiet=False):
        rect = pygame.Rect(rect)
        self.controls[key] = rect if enabled else None
        primary = primary and enabled
        hover = enabled and rect.collidepoint(pygame.mouse.get_pos())
        in_header = rect.bottom <= BAR_HEIGHT
        radius = 8 if rect.height >= 30 else 6
        if in_header:
            if flat:
                background = PINE_SURFACE if hover and not selected else PINE
                outline = None
                color = GOLD if selected else PAPER if (enabled and hover) else (228, 234, 229) if enabled else (112, 134, 125)
            else:
                background = GOLD_HOVER if primary and hover else GOLD if primary else (
                    PINE_HOVER if selected or hover else PINE_SURFACE)
                outline = BRASS if selected else PINE_EDGE
                color = PINE if primary else GOLD if selected else PAPER if enabled else (120, 142, 132)
        else:
            active_bg = CYAN_TINT if accent == CYAN else TINT
            active_edge = CYAN_EDGE if accent == CYAN else TINT_EDGE
            if primary:
                background = (22, 82, 60) if hover and accent == ACCENT else accent
                outline = None
                color = PAPER
            elif quiet:
                background = PAPER if selected else HOVER if hover else TROUGH
                outline = LINE if selected else None
                color = accent if selected else INK if enabled else SUBTLE
            else:
                background = active_bg if selected else HOVER if hover else PAPER
                outline = active_edge if selected else LINE
                color = accent if selected else INK if enabled else SUBTLE

        if not flat or hover:
            if not (quiet and not selected and not hover):
                pygame.draw.rect(self.screen, background, rect, border_radius=radius)
        if flat:
            if selected:
                underline = pygame.Rect(rect.left + 10, rect.bottom - 3, rect.width - 20, 3)
                pygame.draw.rect(self.screen, GOLD if in_header else accent, underline, border_radius=2)
        elif outline is not None:
            pygame.draw.rect(self.screen, outline, rect, 1, border_radius=radius)

        size = 15 if flat else 13 if rect.height <= 28 else 14
        font = self.font(size, selected or primary, False)
        while size > 10 and font.size(label)[0] > rect.width - 10:
            size -= 1
            font = self.font(size, selected or primary, False)
        text = font.render(label, True, color)
        self.screen.blit(text, text.get_rect(center=rect.center))

    def segmented(self, rect, items, *, accent=ACCENT):
        """Render a pill-trough segmented control. items: [(key, label, selected, enabled), ...]."""
        rect = pygame.Rect(rect)
        pygame.draw.rect(self.screen, TROUGH, rect, border_radius=8)
        pygame.draw.rect(self.screen, LINE, rect, 1, border_radius=8)
        count = len(items)
        if count == 0:
            return
        pad = 3
        inner_w = rect.width - pad * 2
        inner_h = rect.height - pad * 2
        for i, (key, label, selected, enabled) in enumerate(items):
            x0 = rect.x + pad + (inner_w * i) // count
            x1 = rect.x + pad + (inner_w * (i + 1)) // count
            cell = pygame.Rect(x0, rect.y + pad, max(1, x1 - x0), inner_h)
            self.button(key, label, cell, selected=selected, enabled=enabled, accent=accent, quiet=True)

    def panel(self, rect, color=PAPER, radius=12, *, elevated=False, edge=LINE):
        rect = pygame.Rect(rect)
        if elevated:
            pygame.draw.rect(self.screen, SHADOW_SOFT, rect.move(0, 4), border_radius=radius)
            pygame.draw.rect(self.screen, SHADOW_DEEP, rect.move(0, 2), border_radius=radius)
        pygame.draw.rect(self.screen, color, rect, border_radius=radius)
        if edge is not None:
            pygame.draw.rect(self.screen, edge, rect, 1, border_radius=radius)

    def layout(self, workspace=None):
        if workspace is not None:
            self.workspace = workspace
        self.width, self.height = self.screen.get_size()
        self.compact = self.width < 940
        self.margin = 16 if self.compact else min(36, round(self.width * 0.028))
        if self.workspace == "match":
            self.margin = 16 if self.compact else 20
            if self.board_focus:
                self.content_top = 108 if self.compact else 112
            else:
                self.content_top = 204 if self.compact else 128
        else:
            self.content_top = 76
        bottom = self.height - 36
        if self.workspace == "replay":
            dock_height = 118 if self.compact else 168 if self.height < 800 else 198
            self.replay_dock = pygame.Rect(self.margin, self.height - dock_height - 32, self.width - 2 * self.margin, dock_height)
            bottom = self.replay_dock.top - 12
        self.content = pygame.Rect(self.margin, self.content_top, self.width - 2 * self.margin, bottom - self.content_top)
        if self.compact:
            self.play_area = self.content.copy()
            self.side = self.content.copy()
        else:
            side_width = (336 if self.workspace == "match" else round(self.width * 0.34)
                          if self.workspace == "replay" else max(316, round(self.width * 0.28)))
            gutter = 22
            self.play_area = pygame.Rect(self.margin, self.content_top, self.content.width - side_width - gutter, self.content.height)
            self.side = pygame.Rect(self.width - side_width - self.margin, self.content_top, side_width, self.content.height)
        offset = 46 if (self.compact and self.board_focus and self.workspace == "match") else 58
        if self.compact and self.workspace != "match":
            offset = {"lesson": 192, "replay": 130, "practice": 182}.get(self.workspace, offset)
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
        margin = max(22, int(rect.width * 0.056))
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
        icon = pygame.Rect(x, 16, 30, 30)
        pygame.draw.rect(self.screen, PINE_SURFACE, icon, border_radius=8)
        pygame.draw.rect(self.screen, BRASS, icon, 1, border_radius=8)
        for dx, dy in ((10, 10), (20, 10), (10, 20), (20, 20)):
            pygame.draw.circle(self.screen, GOLD, (icon.x + dx, icon.y + dy), 3, 1 if dx == dy == 20 else 0)
        self.text("弈鉴", x + 39, 14, 27, PAPER, True, serif=True)

    def board_surface(self, width, height):
        size = width, height
        if size not in self.board_surfaces:
            corner = min(13, width // 2, height // 2)
            grain = pygame.Surface(size)
            for row in range(height):
                vertical = row / max(1, height)
                tone = round(9 - 16 * vertical + 2.4 * sin(row * 0.14) + 1.2 * sin(row * 0.53) + 0.6 * sin(row * 1.13))
                color = tuple(max(0, min(255, channel + tone)) for channel in BOARD)
                pygame.draw.line(grain, color, (0, row), (width - 1, row))
            surface = grain.convert_alpha()
            mask = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=corner)
            surface.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            # Outer walnut frame + inner warm bevel highlight
            for offset, color, thickness in (
                (0, BOARD_FRAME, 2),
                (3, BOARD_BEVEL, 1),
                (5, (196, 155, 100), 1),
            ):
                outline = surface.get_rect().inflate(-2 * offset, -2 * offset)
                if outline.width > 0 and outline.height > 0:
                    pygame.draw.rect(surface, color, outline, thickness, border_radius=max(0, corner - offset))
            self.board_surfaces[size] = surface.convert_alpha()
        return self.board_surfaces[size]

    def stone_sprite(self, radius, black):
        key = radius, black
        if key not in self.stone_sprites:
            scale = 3
            diameter = 2 * radius + 8
            sprite = pygame.Surface((diameter * scale, diameter * scale), pygame.SRCALPHA)
            center = diameter * scale // 2
            span = radius * scale
            # Layered soft contact shadow
            pygame.draw.circle(sprite, (64, 44, 25, 34), (center + scale, center + 2 * scale), span + scale // 2)
            pygame.draw.circle(sprite, (58, 38, 20, 44), (center + scale, center + 2 * scale), span)
            if black:
                rim, base, light = (12, 18, 16), (24, 32, 29), (86, 98, 92)
            else:
                rim, base, light = (146, 122, 92), (222, 213, 196), (255, 253, 246)
            pygame.draw.circle(sprite, rim, (center, center), span)
            for length in range(span - 2, 0, -1):
                proportion = 1 - length / span
                eased = proportion ** 0.85
                shift = round(proportion * span * 0.28)
                color = tuple(round(a + (b - a) * eased) for a, b in zip(base, light))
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
        # Soft multi-layer elevation shadow under board
        pygame.draw.rect(self.screen, SHADOW_SOFT, rect.move(0, 7), border_radius=13)
        pygame.draw.rect(self.screen, SHADOW_DEEP, rect.move(0, 4), border_radius=13)
        self.screen.blit(self.board_surface(*rect.size), rect)
        x0, y0, step = self.grid_geometry(rect, size)
        edge = (size - 1) * step
        for i in range(size):
            x, y = round(x0 + i * step), round(y0 + i * step)
            line_w = 2 if i in (0, size - 1) else 1
            pygame.draw.line(self.screen, GRID, (x, round(y0)), (x, round(y0 + edge)), line_w)
            pygame.draw.line(self.screen, GRID, (round(x0), y), (round(x0 + edge), y), line_w)
            if size <= 26 or i % 5 == 0:
                column = coord((i, 0))[:-1]
                column_width = self.font(11).size(column)[0]
                self.text(column, x - column_width // 2, rect.y + 5, 11, BOARD_INK)
                row_label = str(i + 1)
                row_width = self.font(11).size(row_label)[0]
                self.text(row_label, rect.x + max(5, 13 - row_width // 2), y - 7, 11, BOARD_INK)
        if size == 15:
            star_r = 4 if step >= 34 else 3
            for x, y in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
                pygame.draw.circle(self.screen, BOARD_INK, (round(x0 + x * step), round(y0 + y * step)), star_r)
        if board is None:
            return
        if (self.workspace == "match" and not sandbox and app.human_turn and env.opening and
                env.phase == "place" and len(env.history_log) < len(TARAGUCHI_RADII)):
            center = (size - 1) / 2
            radius_at_stage = TARAGUCHI_RADII[len(env.history_log)] + 0.44
            span = round(2 * radius_at_stage * step)
            frame = pygame.Rect(round(x0 + (center - radius_at_stage) * step),
                                round(y0 + (center - radius_at_stage) * step), span, span)
            pygame.draw.rect(self.screen, ACCENT, frame, 2, border_radius=6)
        show_numbers = app.show_numbers and not sandbox and env is not None and step >= 12
        numbers = {tuple(action["move"]): i for i, action in enumerate(env.history_log, 1)} if show_numbers else {}
        radius = max(5, int(step * 0.42))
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
                    if show_numbers:
                        pin = (center[0] + radius - 2, center[1] - radius + 2)
                        pygame.draw.circle(self.screen, RED, pin, 4)
                    else:
                        ring_r = max(4, int(radius * 0.42))
                        pygame.draw.circle(self.screen, RED, center, ring_r, 2)
                        pygame.draw.circle(self.screen, RED, center, max(2, ring_r // 2))
                if show_numbers:
                    label = self.font(max(10, min(14, radius)), bold=True).render(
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
                    p1 = (round(x0 + a[0] * step), round(y0 + a[1] * step))
                    p2 = (round(x0 + b[0] * step), round(y0 + b[1] * step))
                    glow = pygame.Surface(rect.size, pygame.SRCALPHA)
                    gp1 = (p1[0] - rect.x, p1[1] - rect.y)
                    gp2 = (p2[0] - rect.x, p2[1] - rect.y)
                    pygame.draw.line(glow, (236, 178, 88, 120), gp1, gp2, 9)
                    self.screen.blit(glow, rect.topleft)
                    pygame.draw.line(self.screen, AMBER, p1, p2, 3)
                    pygame.draw.circle(self.screen, GOLD, p1, 4)
                    pygame.draw.circle(self.screen, GOLD, p2, 4)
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
                    mark(move, CYAN, i)
            for i, move in enumerate(lesson.offered_moves, 1):
                mark(move, CYAN, i)
            if lesson.selected_move:
                mark(lesson.selected_move, GREEN if lesson.solved else RED)
            return
        if self.workspace == "practice":
            item, attempt = app.practice_item, app.practice_attempt
            if attempt is not None:
                mark(item.played_move, RED, "实")
                mark(item.better_move, CYAN, "荐")
                if attempt not in (item.played_move, item.better_move):
                    color = CYAN if attempt in item.answers else AMBER
                    mark(attempt, color, "答")
            elif app.hover_move is not None and env.can_place(*app.hover_move):
                mark(app.hover_move, CYAN)
            return
        if not sandbox:
            offers = app.offer_draft if self.workspace == "match" and app.offer_draft is not None else env.offered_moves
            for i, move in enumerate(offers, 1):
                mark(move, CYAN, i)
        if self.workspace == "replay":
            if branch is not None and app.hover_move is not None and env.can_place(*app.hover_move):
                mark(app.hover_move, CYAN)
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
                app.offer_draft is None and app.hover_move is not None and
                not (self.advanced_menu or self.model_menu or self.search_menu)):
            x, y = app.hover_move
            if env.can_place(x, y):
                ghost = pygame.Surface((2 * radius + 4, 2 * radius + 4), pygame.SRCALPHA)
                fill = (28, 34, 31, 95) if env.current_player == 1 else (255, 252, 244, 155)
                ring = (28, 96, 72, 160)
                pygame.draw.circle(ghost, fill, (radius + 2, radius + 2), radius)
                pygame.draw.circle(ghost, ring, (radius + 2, radius + 2), radius, 1)
                self.screen.blit(ghost, (x0 + x * step - radius - 2, y0 + y * step - radius - 2))

    def draw_top_bar(self, app):
        """Unified top navigation bar across all 4 workspaces."""
        w = self.width
        left = 16 if self.compact else 20
        right = w - left
        self.brand(left)

        nav_start = left + (106 if self.compact else 132)
        nav_w = 50 if self.compact else 66
        nav_step = 54 if self.compact else 74
        for i, (key, label) in enumerate((("match", "对弈"), ("lesson", "闯关"), ("replay", "复盘"), ("practice", "实战题"))):
            self.button(
                f"workspace_{key}",
                label,
                (nav_start + i * nav_step, 10, nav_w, 46),
                selected=self.workspace == key,
                enabled=key == "match" or not app.timed_live,
                flat=True,
            )

        if self.workspace == "match":
            new_w = 72 if self.compact else 88
            undo_w = 58 if self.compact else 74
            focus_w = 60 if self.compact else 86
            gap = 6 if self.compact else 8
            new_x = right - new_w
            undo_x = new_x - gap - undo_w
            focus_x = undo_x - gap - focus_w
            focus_label = "展开" if (self.compact and self.board_focus) else (
                "展开设置" if self.board_focus else ("专注" if self.compact else "专注棋盘"))
            self.button("board_focus", focus_label, (focus_x, 15, focus_w, 32), selected=self.board_focus)
            if app.mode == "selfplay":
                self.button("pause", "继续" if app.paused else "暂停", (undo_x, 15, undo_w, 32))
            else:
                self.button("undo", "悔棋", (undo_x, 15, undo_w, 32), enabled=app.can_undo)
            self.button("new", "新对局", (new_x, 15, new_w, 32), primary=True)
        elif self.workspace == "replay":
            self.button("numbers", "序号：开" if app.show_numbers else "序号：关",
                        (right - 92, 15, 92, 32), selected=app.show_numbers)
        elif self.workspace == "practice":
            self.button("review_latest", "最近复盘", (right - 96, 15, 96, 32),
                        enabled=app.post_game_record is not None)
        elif self.workspace == "lesson":
            progress = f"第 {app.lesson.index + 1} / {len(LESSONS)} 关"
            pw = self.font(12, bold=True).size(progress)[0] + 22
            self.pill(progress, right - pw, 19, bg=PINE_SURFACE, color=GOLD, edge=PINE_EDGE, size=12, bold=True, height=24)

    def draw_match_ribbon(self, app):
        """Streamlined control ribbon below the unified top bar in Match workspace."""
        w = self.width
        rule = "国际连珠" if app.rules == "renju" else "自由五子棋"
        seconds = app.search_settings["seconds"]
        summary_text = f"{rule} · {app.model_button_label} · {seconds:g}s"
        if self.board_focus:
            if self.compact:
                self.draw_compact_tabs(app, 70)
            else:
                bar = pygame.Rect(self.margin, 72, w - 2 * self.margin, 32)
                self.panel(bar, RAISED, 9)
                self.text(f"专注模式  ·  {summary_text}", bar.x + 14, bar.y + 8, 13, MUTED, max_width=bar.width - 130)
                self.button("numbers", "序号：开" if app.show_numbers else "序号：关",
                            (bar.right - 96, bar.y + 3, 90, 26), selected=app.show_numbers)
            return

        computer_black = app.computer_seat == 0 if app.rules == "renju" else app.ai_color == 1
        choices = [(key, item) for key, item in app.difficulties.items() if key != "max" or app.rules != "renju"]
        adv_active = self.advanced_menu or self.model_menu or self.search_menu
        adv_dot = " · 自定" if app.search_overrides else ""

        if self.compact:
            # Row 1: Mode + Computer side + Numbers + Advanced
            r1 = pygame.Rect(self.margin, 70, w - 2 * self.margin, 40)
            self.panel(r1, PAPER, 10)
            self.segmented(
                (r1.x + 6, r1.y + 5, 104, 30),
                (("mode_play", "人机", app.mode == "play", True),
                 ("mode_selfplay", "自弈", app.mode == "selfplay", True)),
            )
            self.segmented(
                (r1.x + 116, r1.y + 5, 132, 30),
                (("ai_black", "电脑黑先", computer_black or app.mode == "selfplay", app.mode == "play"),
                 ("ai_white", "电脑白后", not computer_black or app.mode == "selfplay", app.mode == "play")),
            )
            adv_w = 88
            num_w = 76
            self.advanced_anchor = pygame.Rect(r1.right - adv_w - 6, r1.y + 5, adv_w, 30)
            self.button("numbers", "序号:开" if app.show_numbers else "序号:关",
                        (self.advanced_anchor.left - num_w - 6, r1.y + 5, num_w, 30), selected=app.show_numbers)
            self.button("advanced_menu", "高级", self.advanced_anchor, selected=adv_active)
            # Crisp vector chevron
            cx, cy = self.advanced_anchor.right - 14, self.advanced_anchor.centery
            chev_color = ACCENT if adv_active else MUTED
            pygame.draw.polygon(self.screen, chev_color, ((cx - 4, cy - 2), (cx + 4, cy - 2), (cx, cy + 3)))

            # Row 2: Difficulty + concise rule/time summary
            r2 = pygame.Rect(self.margin, 116, w - 2 * self.margin, 38)
            self.panel(r2, PAPER, 10)
            diff_label = "搜索" if (app.rules == "renju" or app.model_selection != "difficulty") else "难度"
            self.text(diff_label, r2.x + 12, r2.y + 10, 13, MUTED)
            diff_w = min(232, 58 * len(choices))
            self.segmented(
                (r2.x + 48, r2.y + 4, diff_w, 30),
                [(f"difficulty_{key}", label, app.active_difficulty == key, not app.timed_live)
                 for key, (label, _, _, _) in choices],
            )
            info_x = r2.x + 56 + diff_w
            self.text(summary_text, info_x, r2.y + 11, 12, MUTED, max_width=r2.right - info_x - 10)

            # Row 3: Compact view tabs
            self.draw_compact_tabs(app, 162)
            return

        # Wide single-bar ribbon
        bar = pygame.Rect(self.margin, 72, w - 2 * self.margin, 46)
        self.panel(bar, PAPER, 11, elevated=False)
        x = bar.x + 8
        wide_full = w >= 1120

        mode_w = 152 if wide_full else 112
        self.segmented(
            (x, bar.y + 7, mode_w, 32),
            (("mode_play", "人机对战" if wide_full else "人机", app.mode == "play", True),
             ("mode_selfplay", "AI 自对弈" if wide_full else "自弈", app.mode == "selfplay", True)),
        )
        x += mode_w + 10
        pygame.draw.line(self.screen, FAINT, (x, bar.y + 11), (x, bar.bottom - 11))
        x += 10

        self.text("电脑", x, bar.y + 14, 13, MUTED)
        x += 34
        side_w = 128 if wide_full else 104
        self.segmented(
            (x, bar.y + 7, side_w, 32),
            (("ai_black", "黑先", computer_black or app.mode == "selfplay", app.mode == "play"),
             ("ai_white", "白后", not computer_black or app.mode == "selfplay", app.mode == "play")),
        )
        x += side_w + 10
        pygame.draw.line(self.screen, FAINT, (x, bar.y + 11), (x, bar.bottom - 11))
        x += 10

        diff_label = "档位" if (app.rules == "renju" or app.model_selection != "difficulty") else "难度"
        self.text(diff_label, x, bar.y + 14, 13, MUTED)
        x += 34
        diff_w = (60 if wide_full else 52) * len(choices)
        self.segmented(
            (x, bar.y + 7, diff_w, 32),
            [(f"difficulty_{key}", label, app.active_difficulty == key, not app.timed_live)
             for key, (label, _, _, _) in choices],
        )
        x += diff_w + 12

        adv_w = 118 if adv_dot else 102
        num_w = 88
        self.advanced_anchor = pygame.Rect(bar.right - adv_w - 8, bar.y + 7, adv_w, 32)
        num_x = self.advanced_anchor.left - num_w - 8
        self.button("numbers", "序号：开" if app.show_numbers else "序号：关",
                    (num_x, bar.y + 7, num_w, 32), selected=app.show_numbers)
        self.button("advanced_menu", f"高级设置{adv_dot}  " if wide_full else "高级  ",
                    self.advanced_anchor, selected=adv_active)
        cx, cy = self.advanced_anchor.right - 13, self.advanced_anchor.centery
        chev_color = ACCENT if adv_active else MUTED
        pygame.draw.polygon(self.screen, chev_color, ((cx - 4, cy - 2), (cx + 4, cy - 2), (cx, cy + 3)))

        avail_summary = num_x - x - 10
        if avail_summary >= 96:
            self.text(summary_text, x, bar.y + 15, 12, MUTED, max_width=avail_summary)

    def draw_compact_tabs(self, app, y):
        rect = pygame.Rect(self.margin, y, self.width - 2 * self.margin, 32)
        tabs = (
            ("tab_board", "对局", self.compact_tab == "board", True),
            ("tab_analysis", "计时" if app.timed_live else "分析", self.compact_tab == "analysis", True),
            ("tab_history", "棋谱", self.compact_tab == "history", True),
            ("tab_sandbox", "沙盘", self.compact_tab == "sandbox", not app.timed_live),
        )
        self.segmented(rect, tabs)

    def draw_advanced_menu(self, app):
        if not self.advanced_menu or self.advanced_anchor is None:
            return
        show_adjudication = app.rules == "renju" and app.mode == "play"
        width = min(364, self.width - 24)
        height = 312 if show_adjudication else 260
        left = max(12, min(self.advanced_anchor.right - width, self.width - width - 12))
        top = min(self.advanced_anchor.bottom + 8, self.height - height - 12)
        rect = pygame.Rect(left, top, width, height)
        self.panel(rect, PAPER, 12, elevated=True)
        self.controls = {key: control for key, control in self.controls.items()
                         if control is None or not rect.colliderect(control)}
        x, y, inner_w = rect.x + 16, rect.y + 14, rect.width - 32
        self.text("高级设置", x, y, 16, INK, True)
        self.text("规则、思考预算与引擎调校", x + 76, y + 3, 12, MUTED, max_width=inner_w - 76)
        y += 32

        # 1. Rules
        self.text("对弈规则", x, y, 12, MUTED, True)
        self.segmented(
            (x, y + 20, inner_w, 32),
            (("rules_freestyle", "自由五子棋", app.rules == "freestyle", True),
             ("rules_renju", "国际连珠 Taraguchi-10", app.rules == "renju", True)),
        )
        y += 62

        # 2. Think time
        self.text("每步思考时间", x, y, 12, MUTED, True)
        self.segmented(
            (x, y + 20, inner_w, 32),
            [(f"level_{index}", f"{name} {seconds:g}s",
              app.level == index and "seconds" not in app.search_overrides, not app.timed_live)
             for index, (name, _, seconds) in enumerate(app.levels)],
        )
        y += 62

        # 3. Model & Search pickers
        self.text("引擎与搜索", x, y, 12, MUTED, True)
        half = (inner_w - 8) // 2
        model_mode = "固定" if app.rules == "freestyle" and app.model_selection != "difficulty" else "模型"
        self.model_anchor = pygame.Rect(x, y + 20, half, 32)
        self.button("model_picker", f"{model_mode} · {app.model_button_label} ›", self.model_anchor, self.model_menu)
        self.search_anchor = pygame.Rect(x + half + 8, y + 20, inner_w - half - 8, 32)
        self.button("search_picker", "搜索调校" + (" · 自定 ›" if app.search_overrides else " ›"),
                    self.search_anchor, self.search_menu, not app.timed_live)
        y += 60

        # 4. Renju adjudication
        if show_adjudication:
            manual = app.env.adjudication == "manual"
            self.text("连珠裁定方式", x, y, 12, MUTED, True)
            self.button("adjudication", "当前：手动裁定（点击切换自动）" if manual else "当前：自动裁定（点击切换手动）",
                        (x, y + 20, inner_w, 30), selected=manual)
            y += 54

        pygame.draw.line(self.screen, FAINT, (x, rect.bottom - 30), (x + inner_w, rect.bottom - 30))
        self.text(app.model_message, x, rect.bottom - 24, 11, MUTED, max_width=inner_w)

    def draw_model_menu(self, app):
        anchor = self.model_anchor or self.advanced_anchor
        if not self.model_menu or anchor is None:
            return
        self.model_choices = app.model_options()
        width = min(304, self.width - 24)
        height = 104 + 34 * len(self.model_choices)
        left = max(12, min(anchor.right - width, self.width - width - 12))
        top = max(BAR_HEIGHT + 8, min(anchor.bottom + 8, self.height - height - 12))
        rect = pygame.Rect(left, top, width, height)
        self.panel(rect, PAPER, 12, elevated=True)
        self.controls = {key: control for key, control in self.controls.items()
                         if control is None or not rect.colliderect(control)}
        self.text("对弈模型", rect.x + 14, rect.y + 12, 15, INK, True)
        self.text(app.model_message, rect.x + 14, rect.y + 35, 12, MUTED, max_width=rect.width - 28)
        for i, (profile, label) in enumerate(self.model_choices):
            row = pygame.Rect(rect.x + 12, rect.y + 60 + i * 34, rect.width - 24, 30)
            self.button("model_select_" + profile, label, row, app.model_selection == profile)
        self.button("open_model_folder", "打开模型目录", (rect.x + 12, rect.bottom - 36, rect.width - 24, 28))

    def draw_search_menu(self, app):
        anchor = self.search_anchor or self.advanced_anchor
        if not self.search_menu or anchor is None:
            return
        width = min(404, self.width - 24)
        height = 268
        left = max(12, min(anchor.right - width, self.width - width - 12))
        top = max(BAR_HEIGHT + 8, min(anchor.bottom + 8, self.height - height - 12))
        rect = pygame.Rect(left, top, width, height)
        self.panel(rect, PAPER, 12, elevated=True)
        self.controls = {key: control for key, control in self.controls.items()
                         if control is None or not rect.colliderect(control)}
        self.text("搜索调校", rect.x + 16, rect.y + 12, 16, INK, True)
        self.text("经典深度用于经典引擎，神经树深度限制每条变化。", rect.x + 16, rect.y + 36, 12, MUTED, max_width=rect.width - 32)
        settings = app.search_settings
        for index, (key, (label, choices)) in enumerate(app.search_adjustments.items()):
            y = rect.y + 60 + 41 * index
            value = settings[key]
            self.text(label, rect.x + 16, y + 6, 14, INK)
            if key == "seconds":
                display = f"{value:g} 秒"
            elif value is None:
                display = "不限"
            else:
                display = f"{value:,} " + ("次" if key == "simulations" else "手")
            less_x = rect.right - 196
            self.button(f"search_{key}_less", "−", (less_x, y, 32, 30), enabled=value != choices[0])
            value_width = self.font(14, bold=True).size(display)[0]
            self.text(display, less_x + 92 - value_width // 2, y + 6, 14, INK, True)
            self.button(f"search_{key}_more", "+", (rect.right - 46, y, 32, 30), enabled=value != choices[-1])
        self.button("search_reset", "恢复预设", (rect.x + 16, rect.bottom - 38, 104, 28),
                    enabled=bool(app.search_overrides))

    def draw_index_history(self, values, x, y, width, height):
        pygame.draw.rect(self.screen, RAISED, (x, y, width + 1, height + 1), border_radius=6)
        pygame.draw.rect(self.screen, FAINT, (x, y, width + 1, height + 1), 1, border_radius=6)
        for level in (0.25, 0.5, 0.75):
            guide = round(y + height * level)
            pygame.draw.line(self.screen, LINE if level == 0.5 else FAINT, (x + 2, guide), (x + width - 2, guide))
        # Build contiguous segments for soft translucent area fill
        segments = []
        current_seg = []
        for i, value in enumerate(values):
            if value is None:
                if current_seg:
                    segments.append(current_seg)
                    current_seg = []
                continue
            pt = (round(x + i * width / max(1, len(values) - 1)), round(y + height * (1 - value / 100)))
            current_seg.append(pt)
        if current_seg:
            segments.append(current_seg)
        if any(len(seg) >= 2 for seg in segments):
            fill_surf = pygame.Surface((width + 2, height + 2), pygame.SRCALPHA)
            base_y = height
            for seg in segments:
                if len(seg) >= 2:
                    poly = [(px - x, py - y) for px, py in seg] + [(seg[-1][0] - x, base_y), (seg[0][0] - x, base_y)]
                    pygame.draw.polygon(fill_surf, (28, 96, 72, 32), poly)
            self.screen.blit(fill_surf, (x, y))
        for seg in segments:
            for a, b in zip(seg, seg[1:]):
                pygame.draw.line(self.screen, ACCENT, a, b, 2)
            for idx, pt in enumerate(seg):
                r = 3 if idx == len(seg) - 1 else 2
                pygame.draw.circle(self.screen, ACCENT, pt, r)

    @staticmethod
    def previous_index(values, cursor):
        return next(((i, values[i]) for i in range(cursor - 1, -1, -1) if values[i] is not None), (None, None))

    def position_meter(self, x, y, width, index):
        pygame.draw.rect(self.screen, TROUGH, (x, y, width, 8), border_radius=4)
        middle = x + width // 2
        if index is not None:
            end = x + int(5 + (width - 10) * index / 100)
            color = ACCENT if end >= middle else AMBER
            pygame.draw.rect(self.screen, color, (min(end, middle), y, max(2, abs(end - middle)), 8), border_radius=4)
            pygame.draw.circle(self.screen, PAPER, (end, y + 4), 5)
            pygame.draw.circle(self.screen, color, (end, y + 4), 4)
        pygame.draw.line(self.screen, MUTED, (middle, y - 2), (middle, y + 9))

    def draw_analysis(self, app, rect):
        short = rect.height < 410
        x, y, width = rect.x + 18, rect.y + (46 if short else 58), rect.width - 36
        if app.analysis["error"]:
            self.panel((x, y, width, 118), RED_SOFT, 10, edge=(228, 178, 174))
            self.text("分析暂时中断", x + 14, y + 14, 16, RED, True)
            self.text(app.analysis["error"], x + 14, y + 42, 12, MUTED, max_width=width - 28)
            self.button("retry", "重新分析", (x + 14, y + 72, width - 28, 34), primary=True)
            return
        index = app.ai_index()
        side = "黑棋" if app.ai_color == 1 else "白棋"
        self.text("AI 优势指数", x, y + 2, 14, INK, True)
        self.pill(side, x + 84, y, bg=RAISED, color=MUTED, edge=LINE, size=11, height=22, pad_x=8)
        score_str = f"{index:.1f}" if index is not None else "—"
        score_w = self.font(24, bold=True).size(score_str)[0]
        self.text(score_str, x + width - score_w, y - 5, 24, GREEN, True)
        self.position_meter(x, y + 32, width, index)

        best = app.analysis["results"][0] if app.analysis["results"] else {}
        neural = app.analysis.get("search_kind") == "neural" or best.get("source") == "neural_puct"
        cap = app.analysis.get("target_depth")
        depth = app.analysis["live_depth"]
        depth_text = "开局" if best.get("source") == "opening" else f"{depth}/{cap}" if cap else str(depth)
        visits = app.analysis.get("simulations_completed", best.get("simulations", 0)) or 0
        visit_cap = app.analysis.get("target_simulations")
        visit_text = f"{visits:,}/{visit_cap:,}" if visit_cap else f"{visits:,}"
        metrics = (
            ("树深/上限" if neural and cap else "探索深度", depth_text),
            ("神经模拟" if neural else "搜索节点", visit_text if neural else f"{best.get('nodes', 0):,}"),
            ("思考用时", f"{app.search_elapsed:.1f}s"),
        )
        tile_y = y + (46 if short else 52)
        tile_h = 46 if short else 54
        gap = 8
        tile_w = (width - gap * 2) // 3
        for i, (label, value) in enumerate(metrics):
            tx = x + i * (tile_w + gap)
            self.panel((tx, tile_y, tile_w, tile_h), RAISED, 8, edge=FAINT)
            self.text(label, tx + 9, tile_y + (5 if short else 7), 11, MUTED, max_width=tile_w - 14)
            self.text(value, tx + 9, tile_y + (22 if short else 26), 15 if short else 16, INK, True, max_width=tile_w - 14)

        candidate_y = tile_y + tile_h + (10 if short else 14)
        self.text("候选落点", x, candidate_y, 14, INK, True)
        player = "黑方" if app.env.current_player == 1 else "白方"
        self.text(player + "视角", x + width - 54, candidate_y + 2, 12, MUTED)
        rows = app.analysis["results"][:5]
        row_top = candidate_y + 24
        footer_y = rect.bottom - 24
        max_rows_h = footer_y - row_top - 6
        if rect.height >= 575 and sum(value is not None for value in app.index_history) >= 2:
            max_rows_h = min(max_rows_h, rect.height - (row_top - rect.y) - 160)
        elif rect.height >= 485:
            max_rows_h = min(max_rows_h, rect.height - (row_top - rect.y) - 86)
        row_height = min(36, max(24, max_rows_h // 5))
        for i, row in enumerate(rows):
            ry = row_top + i * row_height
            target = pygame.Rect(x, ry, width, row_height - 4)
            self.controls[f"candidate_{i}"] = target
            selected = i == 0 or app.preview_move == row["move"]
            hovered = target.collidepoint(pygame.mouse.get_pos())
            if selected:
                pygame.draw.rect(self.screen, TINT, target, border_radius=7)
                pygame.draw.rect(self.screen, BRASS, (x + 2, ry + 5, 3, target.height - 10), border_radius=2)
            elif hovered:
                pygame.draw.rect(self.screen, HOVER, target, border_radius=7)
            else:
                pygame.draw.rect(self.screen, RAISED if i % 2 == 1 else PAPER, target, border_radius=7)
            # Proportional subtle score bar
            ratio = max(0.0, min(1.0, row["win_rate"] / 100.0))
            bar_w = int((target.width - 12) * ratio)
            if bar_w > 4:
                bar_y = target.bottom - 4
                pygame.draw.rect(self.screen, (186, 214, 196) if selected else FAINT, (x + 8, bar_y, bar_w, 2), border_radius=1)
            cy_text = ry + max(2, (target.height - 18) // 2)
            self.text(f"{i + 1:02d}", x + 12, cy_text + 1, 12, GREEN if i == 0 else SUBTLE, True)
            self.text(coord(row["move"]), x + 46, cy_text - 1, 15 if short else 16, INK, True)
            sign = "<= " if row.get("bound") == "upper" else ""
            val_str = f"{sign}{row['win_rate']:.1f}"
            vw = self.font(13, bold=(i == 0)).size(val_str)[0]
            self.text(val_str, target.right - vw - 10, cy_text + 1, 13, GREEN if i == 0 else MUTED, bold=(i == 0))
        if not rows:
            if app.analysis.get("model_loading"):
                message = "正在加载神经网络模型…"
            else:
                message = "正在搜索候选着法…" if app.analysis["is_computing"] else "暂无候选数据"
            self.text(message, x, row_top + 10, 13, MUTED)

        pv = best.get("pv", [])
        pv_y = row_top + 5 * row_height + 6
        if rect.height >= 485 and pv_y + 42 < footer_y:
            self.text("主变化", x, pv_y, 12, MUTED)
            pv_box = pygame.Rect(x, pv_y + 18, width, 26)
            self.panel(pv_box, RAISED, 6, edge=FAINT)
            self.text(" › ".join(coord(move) for move in pv[:6]) or "—",
                      pv_box.x + 10, pv_box.y + 4, 13, INK, max_width=pv_box.width - 20)

        if rect.height >= 575 and sum(value is not None for value in app.index_history) >= 2:
            gy, gh = rect.bottom - 86, 50
            if gy - 20 > pv_y + 44:
                self.text("AI 指数走势", x, gy - 20, 12, MUTED)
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
            text = "优势指数供参考，非统计胜率"
        self.text(text, x, footer_y, 11, SUBTLE, max_width=width)

    def draw_match_clocks(self, app, rect):
        env = app.env
        clock = env.match_clock
        times = app.match_times()
        x, y, width = rect.x + 18, rect.y + 56, rect.width - 36
        for row, (owner, color) in enumerate((("你", app.human_color), ("电脑", app.ai_color))):
            seat = env.seat_for_color(color)
            active = not clock.paused and seat == clock.active
            tile = pygame.Rect(x, y + row * 64, width, 54)
            self.panel(tile, TINT if active else RAISED, 9, edge=TINT_EDGE if active else LINE)
            self.mini_stone((tile.x + 18, tile.centery), color == 1, 7)
            side = "黑棋" if color == 1 else "白棋"
            flag = " · 超时" if times[seat] == 0 else " · 计时中" if active else ""
            self.text(f"{owner} · {side}{flag}", tile.x + 34, tile.y + 18, 14, INK, bold=active)
            value = clock_text(times[seat])
            value_width = self.font(25, bold=True, serif=True).size(value)[0]
            self.text(value, tile.right - value_width - 14, tile.y + 11, 25,
                      RED if times[seat] == 0 else ACCENT if active else INK, True, serif=True)
        self.text("换色后，剩余时间随座位保留。", x, y + 136, 13, MUTED, max_width=width)
        self.text("行动后按钟（Space），将计时交给对方。", x, y + 160, 13, MUTED, max_width=width)

    def draw_history(self, app, rect):
        self.draw_record_buttons(app, rect.x + 14, rect.y + 54, rect.width - 28)
        self.button("board_replay", "进入复盘", (rect.x + 14, rect.y + 90, 96, 28),
                    enabled=bool(app.env.actions) and not app.timed_live, primary=bool(app.env.actions) and not app.timed_live)
        x, y = rect.x + 18, rect.y + 130
        width = rect.width - 36
        self.text("手数", x, y, 12, MUTED, True)
        self.text("执棋", x + width // 3, y, 12, MUTED, True)
        self.text("坐标", x + 2 * width // 3, y, 12, MUTED, True)
        pygame.draw.line(self.screen, LINE, (x, y + 20), (x + width, y + 20))
        history = app.env.history_log
        positions = app.match_move_positions
        count = len(history)
        visible = max(1, (rect.height - 190) // 30)
        app.history_scroll = min(max(0, app.history_scroll), max(0, count - visible))
        start = max(0, count - visible - app.history_scroll)
        for row in range(start, min(count, start + visible)):
            yy = y + 26 + (row - start) * 30
            is_last = row == count - 1
            if not app.timed_live and row < len(positions):
                target = pygame.Rect(x - 6, yy - 2, width + 12, 27)
                self.controls[f"review_move_{positions[row]}"] = target
                if target.collidepoint(pygame.mouse.get_pos()):
                    pygame.draw.rect(self.screen, HOVER, target, border_radius=5)
                elif is_last:
                    pygame.draw.rect(self.screen, AMBER_SOFT, target, border_radius=5)
            pygame.draw.line(self.screen, FAINT, (x, yy + 25), (x + width, yy + 25))
            move = history[row]
            color = AMBER if is_last else INK
            self.text(f"{row + 1:02d}", x, yy + 2, 13, AMBER if is_last else SUBTLE, bold=is_last)
            self.mini_stone((x + width // 3 + 6, yy + 11), move["player"] == 1, 5)
            self.text("黑棋" if move["player"] == 1 else "白棋", x + width // 3 + 18, yy + 1, 13, color)
            self.text(coord(move["move"]), x + 2 * width // 3, yy, 14, color, True)
        if not history:
            self.text("等待第一手落子…", x, y + 54, 14, MUTED)
        tail = " · 点击棋步可跳至复盘" if history and not app.timed_live else ""
        self.text(f"共 {len(history)} 手{tail}", x, rect.bottom - 26, 12, MUTED, max_width=width)

    def draw_side(self, app):
        tab = self.compact_tab if self.compact else self.tab
        if app.timed_live and tab == "sandbox":
            tab = "analysis"
        rect = self.side.copy()
        if tab == "analysis" and not self.compact:
            rect.height = min(rect.height, 610)
        self.panel(rect, PAPER, 13, elevated=True)
        if not self.compact:
            self.segmented(
                (rect.x + 12, rect.y + 10, rect.width - 24, 34),
                (("tab_analysis", "比赛计时" if app.timed_live else "局势分析", tab == "analysis", True),
                 ("tab_history", "棋谱", tab == "history", True),
                 ("tab_sandbox", "沙盘", tab == "sandbox", not app.timed_live)),
            )
        else:
            title = {"analysis": "比赛计时" if app.timed_live else "局势分析", "history": "对局棋谱", "sandbox": "候选沙盘"}[tab]
            self.text(title, rect.x + 18, rect.y + 14, 17, INK, True)
            pygame.draw.line(self.screen, FAINT, (rect.x + 16, rect.y + 42), (rect.right - 16, rect.y + 42))
        if tab == "analysis" and app.timed_live:
            self.draw_match_clocks(app, rect)
        elif tab == "analysis":
            self.draw_analysis(app, rect)
        elif tab == "history":
            self.draw_history(app, rect)
        else:
            size = min(rect.width - 28, rect.height - 122)
            sandbox = pygame.Rect(rect.centerx - size // 2, rect.y + 58, size, size)
            self.draw_board(app, sandbox, True)
            self.text("候选落点预览 · 落子请使用主棋盘", rect.x + 18, sandbox.bottom + 18, 12, MUTED,
                      max_width=rect.width - 36)

    def action_row(self, actions, x, y, width, *, accent=ACCENT, emphasize=()):
        cell = (width - 6 * (len(actions) - 1)) // len(actions)
        for i, (key, label, enabled) in enumerate(actions):
            self.button(key, label, (x + i * (cell + 6), y, cell, 29),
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
            compact_focus = self.compact and self.board_focus
            card_h = 38 if compact_focus else 48
            card = pygame.Rect(area.x, area.y, area.width, card_h)
            self.panel(card, PAPER, 10, edge=LINE)

            status = "有一局尚未下完" if app.resume_session is not None else app.status_text
            if app.offer_draft is not None and app.human_turn:
                status = f"点击空点选择候选，再点一次取消 · {len(app.offer_draft)}/10"

            subtitle = app.computer_swap_notice or app.opening_prompt or app.match_hint_text
            if clock is not None:
                times = app.match_times()
                subtitle = "   /   ".join(label + " " + clock_text(times[env.seat_for_color(color)])
                                         for label, color in (("黑", 1), ("白", -1))) + (
                                             f"  ·  {app.computer_swap_notice}" if app.computer_swap_notice else "")
            elif app.opening_prompt and app.notice:
                subtitle = f"{app.notice} {app.opening_prompt}"
            has_sub = bool(subtitle) and not compact_focus

            # Left: Stone/state indicator + status + subtitle
            dot_y = card.y + (17 if has_sub else card_h // 2)
            if app.analysis["error"]:
                pygame.draw.circle(self.screen, RED, (card.x + 18, dot_y), 5)
                status_color = RED
            elif app.resume_session is not None:
                pygame.draw.circle(self.screen, AMBER, (card.x + 18, dot_y), 5)
                status_color = AMBER
            else:
                self.mini_stone((card.x + 18, dot_y), env.current_player == 1, 7)
                status_color = INK if env.game_over else GREEN

            # Right side buttons inside status card
            rx = card.right - 10
            if app.analysis["error"]:
                rx -= 76
                self.button("retry_board", "重试", (rx, card.y + (5 if compact_focus else 10), 76, 28), primary=True)
                rx -= 8
            else:
                moves = len(env.history_log)
                move_label = f"共 {moves} 手" if env.game_over else f"第 {moves + 1} 手"
                pill_w = self.font(12, bold=True).size(move_label)[0] + 18
                rx -= pill_w
                self.pill(move_label, rx, card.y + (7 if compact_focus else 12),
                          bg=RAISED, color=MUTED, edge=LINE, size=12, bold=True, pad_x=9, height=24)
                rx -= 8
                if app.can_request_hint and app.resume_session is None:
                    hw = 74
                    rx -= hw
                    self.button("match_hint", "收起提示" if app.show_hint else "提示 H",
                                (rx, card.y + (6 if compact_focus else 10), hw, 26 if compact_focus else 28),
                                selected=app.show_hint)
                    rx -= 6
                if app.human_turn and env.rules == "renju" and not env.opening:
                    pw = 52
                    rx -= pw
                    self.button("pass", "停着", (rx, card.y + (6 if compact_focus else 10), pw, 26 if compact_focus else 28))
                    rx -= 6
                if env.adjudication == "manual":
                    cw = 86
                    rx -= cw
                    self.button("clock_toggle", "计时对弈" if clock is None else "不限时",
                                (rx, card.y + (6 if compact_focus else 10), cw, 26 if compact_focus else 28),
                                selected=clock is not None)
                    rx -= 6

            title_max = max(60, rx - (card.x + 34))
            title_y = card.y + (6 if has_sub else (card_h - 22) // 2)
            self.text(status, card.x + 34, title_y, 16 if compact_focus else 17,
                      status_color, True, max_width=title_max)
            if has_sub:
                self.text(subtitle, card.x + 34, card.y + 28, 12, MUTED, max_width=title_max)

            next_y = card.bottom + 8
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
                self.action_row(opening_actions, area.x, next_y, min(590, area.width),
                                emphasize=("swap_yes", "swap_no", "offer_start"))
                next_y += 37

            # End-game banner
            if env.game_over:
                has_review = app.post_game_origin is env
                banner_h = 58 if has_review else 44
                banner = pygame.Rect(area.x, next_y, area.width, banner_h)
                self.panel(banner, TINT if env.winner != 0 else AMBER_SOFT, 10,
                           edge=TINT_EDGE if env.winner != 0 else AMBER_EDGE)
                actions = (("review_final_move", "复盘末着", bool(app.match_move_positions)),
                           ("board_replay", "查看棋谱", bool(env.actions)))
                if has_review and app.post_game_record is not None:
                    actions = (("review_latest", "赛后复盘", True),) + actions
                btn_w = min(98 * len(actions), area.width - 20)
                self.action_row(actions, banner.x + 10, banner.y + 7, btn_w,
                                emphasize=("review_latest",) if len(actions) == 3 else ("review_final_move",))
                if has_review:
                    self.text(app.post_game_text, banner.x + 12, banner.y + 39, 12, CYAN, max_width=banner.width - 24)
                next_y = banner.bottom + 8

            # Resume banner
            if app.resume_session is not None:
                saved = app.resume_session.record
                rule = "国际连珠" if saved.rules == "renju" else "自由五子棋"
                banner = pygame.Rect(area.x, next_y, area.width, 44)
                self.panel(banner, AMBER_SOFT, 10, edge=AMBER_EDGE)
                self.button("resume_match", "继续上局", (banner.x + 10, banner.y + 7, 98, 30), primary=True)
                self.text(f"未完成对局 · {rule} · 已下 {app.resume_session.move_count} 手",
                          banner.x + 120, banner.y + 13, 13, INK, max_width=banner.width - 132)
                next_y = banner.bottom + 8

            # Keep board geometry stable in renju opening transitions
            if env.rules == "renju" and not env.game_over and app.resume_session is None:
                next_y = max(next_y, area.y + 96)

            self.place_board(next_y - area.y)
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
            self.text(row, x, y + i * 19, 14, color, max_width=width)

    def draw_lesson(self, app):
        lesson = app.lesson
        rect = self.play_area if self.compact else self.side
        x, y, width = rect.x + 16, rect.y + 12, rect.width - 32
        self.panel(rect, PAPER, 13, elevated=not self.compact)
        label = f"第 {lesson.index + 1} / {len(LESSONS)} 关 · {lesson.title}"
        self.text(label, x, y, 21, INK, True, serif=True, max_width=width)
        self.paragraph(lesson.instruction, x, y + 32, width, 2 if self.compact else 3, INK)
        if getattr(app, "lesson_hint", False):
            self.paragraph(lesson.hint, x, y + (70 if self.compact else 94), width, 2 if self.compact else 3)
        self.paragraph(lesson.feedback, x, y + (108 if self.compact else 154), width,
                         2 if self.compact else 3, CYAN if lesson.solved else INK)
        buttons_y = y + (146 if self.compact else 218)
        if lesson.phase == "swap" and not lesson.solved:
            self.action_row((("lesson_swap_yes", "换色", True), ("lesson_swap_no", "保留颜色", True)), x, buttons_y, width)
            buttons_y += 36
            if self.compact:
                self.place_board(228)
        self.action_row((("lesson_prev", "上一关", lesson.index > 0), ("lesson_retry", "重试", True),
                         ("lesson_hint", "收起提示" if getattr(app, "lesson_hint", False) else "提示", True),
                         ("lesson_next", "下一关", lesson.solved and lesson.index < len(LESSONS) - 1)), x, buttons_y, width)
        if not self.compact:
            status_label = "课程已完成" if lesson.finished else "本关已通过" if lesson.solved else "国际连珠规则闯关"
            self.pill(status_label, self.play_area.x + 4, self.play_area.y + 8,
                      bg=TINT if lesson.solved else PAPER, color=GREEN if lesson.solved else CYAN,
                      edge=TINT_EDGE if lesson.solved else LINE, size=13, bold=True, height=28, pad_x=12)
            path_y = buttons_y + 52
            pygame.draw.line(self.screen, FAINT, (x, path_y - 12), (x + width, path_y - 12))
            self.text("闯关路线", x, path_y, 16, INK, True, serif=True)
            for i, item in enumerate(LESSONS):
                stage_y = path_y + 30 + i * 24
                if stage_y + 20 > rect.bottom - 12:
                    break
                color = AMBER if i == lesson.index else CYAN if item.key in lesson.completed else MUTED
                pygame.draw.circle(self.screen, color, (x + 6, stage_y + 10), 4, 0 if i == lesson.index else 1)
                self.text(item.title, x + 22, stage_y, 14, color, bold=(i == lesson.index))
        self.draw_board(app, self.board_rect)

    def draw_practice(self, app):
        item, answer = app.practice_item, app.practice_attempt
        rect = (self.play_area if self.compact else self.side).copy()
        if not self.compact:
            rect.height = 162 if item is None else 234 if answer is None else 318
        x, y, width = rect.x + 16, rect.y + 12, rect.width - 32
        self.panel(rect, PAPER, 13, elevated=not self.compact)
        self.text("实战题", x, y, 22, INK, True, serif=True)
        if item is None:
            self.paragraph("完成人机对局后，可在这里重练复盘发现的关键失误。", x, y + 38, width, 2, INK)
            self.text(app.post_game_text, x, y + 80, 13, CYAN, max_width=width)
            self.button("practice_back", "返回对弈", (x, y + 110, 92, 30))
            return
        items = app.practice_items
        index = next(i for i, entry in enumerate(items) if entry.id == item.id)
        color = "黑" if item.player == 1 else "白"
        solved = " · 已答对" if app.practice_book.solved(item.id) else ""
        label = f"{index + 1}/{len(items)} · 实战第 {item.move_number} 手 · {color}先{solved}"
        self.text(label, x + 80, y + 7, 13, MUTED, max_width=width - 80)
        completed = sum(app.practice_book.solved(entry.id) for entry in items)
        attempts = app.practice_book.attempts(item.id)
        progress = f"已完成 {completed}/{len(items)} · 待练 {len(items) - completed} · 本题已答 {attempts} 次"
        self.text(progress, x, y + 32, 12, SUBTLE, max_width=width)
        self.paragraph(item.prompt, x, y + 54, width, 2, INK)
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
                self.panel((x - 4, y + 86, width + 8, 46), TINT if correct else AMBER_SOFT, 8,
                           edge=TINT_EDGE if correct else AMBER_EDGE)
            self.paragraph(details, x + 2, y + 91, width - 4, 2, GREEN if correct else INK)
            self.paragraph(item.explanation, x, y + (131 if self.compact else 142), width, 2 if self.compact else 4)
        else:
            self.text("在棋盘上落子作答，提交后查看实战与建议对比。", x, y + 96, 13, MUTED, max_width=width)
        buttons_y = y + (168 if self.compact else 138 if answer is None else 222)
        has_next = index + 1 < len(items)
        has_unsolved = app.next_unsolved_practice is not None
        correct = answer in item.answers
        actions = (("practice_back", "返回", True), ("practice_prev", "上一题", index > 0),
                   ("practice_retry", "重试", answer is not None), ("practice_next", "下一题", has_next))
        if self.compact:
            actions += (("practice_unsolved", "下一待练", has_unsolved),)
            self.place_board(214)
        else:
            self.button("practice_unsolved", "下一待练", (x + width - 114, buttons_y + 38, 114, 30),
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
        x, y = rect.x + 20, rect.y + (174 if app.replay_post_game else 132)
        self.text("实战主线", x + 22, y, 16, INK, True, serif=True)
        pygame.draw.circle(self.screen, AMBER, (x + 5, y + 12), 6, 1)
        pygame.draw.circle(self.screen, AMBER, (x + 5, y + 12), 2)
        rows_y = y + 30
        available = rect.bottom - rows_y - 30
        reserved = min(len(variations), 4) * 29 + 26 if variations else 0
        if active is not None and active.actions:
            reserved += 29
        shown = min(total + 1, 8, max(2, (available - reserved) // 29))
        start = min(max(0, cursor - shown // 2), max(0, total + 1 - shown))
        rows = range(start, start + shown)
        last_y = rows_y + shown * 29 - 15
        pygame.draw.line(self.screen, (152, 118, 82), (x + 5, y + 20), (x + 5, last_y))
        for i, index in enumerate(rows):
            row = pygame.Rect(x + 24, rows_y + i * 29, rect.right - x - 42, 26)
            selected = index == cursor
            self.controls[f"replay_{index}"] = row
            hovered = row.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, TINT if selected else HOVER if hovered else RAISED if i % 2 == 0 else PAPER,
                             row, border_radius=6)
            if selected:
                pygame.draw.rect(self.screen, AMBER_EDGE, row, 1, border_radius=6)
                pygame.draw.line(self.screen, AMBER, (x + 5, row.centery), (row.left - 7, row.centery))
                pygame.draw.circle(self.screen, AMBER, (row.left - 7, row.centery), 4)
            self.text(self.replay_label(index, actions), row.left + 12, row.top + 4,
                      14, AMBER if selected else INK, bold=selected)
        if not variations:
            return
        variations_y = rows_y + shown * 29 + 12
        pygame.draw.line(self.screen, CYAN_EDGE, (x + 5, last_y), (x + 5, variations_y + 8))
        budget = rect.bottom - 26 - (variations_y + 26) - (23 if active is not None and active.actions else 0)
        capacity = max(1, budget // 29)
        title = "试走变化 · 滚轮浏览" if len(variations) > capacity else "试走变化"
        self.text(title, x + 22, variations_y, 15, CYAN, True, serif=True)
        variations_y += 26
        for i in self.variation_indexes(app.history_scroll, len(variations), capacity):
            variation = variations[i]
            if variations_y + 25 > rect.bottom - 26:
                break
            row = pygame.Rect(x + 24, variations_y, rect.right - x - 42, 25)
            pygame.draw.line(self.screen, CYAN_EDGE, (x + 5, row.centery), (row.left - 7, row.centery))
            pygame.draw.line(self.screen, CYAN_EDGE, (x + 5, variations_y - 17), (x + 5, row.centery))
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
                color = (30, 34, 32) if board[x, y] == 1 else (250, 246, 236)
                pygame.draw.circle(tile, color, (round(4 + x * step), round(4 + y * step)), 2)
            self.snapshots[index] = tile
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        self.panel(rect, TINT if selected else HOVER if hovered else RAISED, 9,
                   edge=AMBER_EDGE if selected else LINE)
        self.screen.blit(self.snapshots[index], (rect.x + 5, rect.y + 5))
        self.text(f"操作 {index}", rect.x + 70, rect.y + 12, 14, AMBER if selected else INK, True)
        self.text(label, rect.x + 70, rect.y + 34, 12, MUTED, max_width=rect.width - 76)
        self.controls[f"replay_snapshot_{index}"] = rect

    def draw_replay_dock(self, app, actions, variations, active):
        rect = self.replay_dock
        self.panel(rect, PAPER, 13, elevated=True)
        cursor, total = app.replay_cursor, len(actions)
        nav_width = 176 if self.compact else 208
        self.action_row((("replay_first", "起点", cursor > 0), ("replay_prev", "上一步", cursor > 0),
                         ("replay_next", "下一步", cursor < total), ("replay_last", "末尾", cursor < total)),
                        rect.x + 14, rect.y + 12, nav_width)
        x = rect.x + nav_width + 32
        graph_right = rect.right - 20
        graph_width = graph_right - x
        if not total:
            self.text("落子后，时间轴会记录完整棋局进程。", x, rect.y + 18, 13, MUTED)
            return
        self.replay_timeline = pygame.Rect(x, rect.y + 7, graph_width + 1, 37)
        center_y = rect.y + 22
        scale = graph_width / total

        def point(index):
            return round(x + scale * index)

        pygame.draw.line(self.screen, LINE, (x, center_y), (graph_right, center_y), 2)
        if cursor > 0:
            pygame.draw.line(self.screen, ACCENT, (x, center_y), (point(cursor), center_y), 2)
        for index in range(0, total + 1, max(1, round(4 / scale))):
            pygame.draw.circle(self.screen, ACCENT if index <= cursor else SUBTLE, (point(index), center_y), 2)
        pygame.draw.circle(self.screen, SUBTLE, (graph_right, center_y), 2)
        if app.replay_post_game:
            for item in app.post_game_puzzles:
                pygame.draw.circle(self.screen, RED, (point(item.cursor), center_y - 8), 3)
        for i, variation in enumerate(variations):
            branch_x = point(variation.base)
            branch_end = min(graph_right, max(branch_x + 3, point(variation.base + len(variation.actions))))
            branch_y = center_y - 7 - i % 3 * 3
            pygame.draw.line(self.screen, CYAN if active is variation else CYAN_EDGE,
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
                          AMBER if index == cursor else MUTED, index == cursor)
        pygame.draw.circle(self.screen, PAPER, (current_x, center_y), 8)
        pygame.draw.circle(self.screen, AMBER, (current_x, center_y), 6)
        if self.replay_timeline.collidepoint(pygame.mouse.get_pos()):
            hover_x = point(self.replay_ply_at(pygame.mouse.get_pos(), total))
            if hover_x != current_x:
                pygame.draw.circle(self.screen, INK, (hover_x, center_y), 5, 1)

        graph_y = rect.y + 54
        chart_height = 44 if self.compact else 54
        self.text("黑方优势走势", rect.x + 16, graph_y + 7, 14, INK, True)
        values = [action.get("win_rate_before_move") if action["kind"] == "move" else None for action in actions]
        values.append(None if app.record.winner is None else 50 + 50 * app.record.winner)
        self.draw_index_history(values, x, graph_y, graph_width, chart_height)
        pygame.draw.line(self.screen, AMBER_EDGE, (current_x, graph_y), (current_x, graph_y + chart_height))
        current = values[cursor]
        prior_cursor, prior = self.previous_index(values, cursor)
        if current is not None:
            summary = f"指数 {current:.1f}" if prior is None else f"指数 {current:.1f} · {current - prior:+.1f} 分"
        else:
            summary = "此处未记录评估" if prior is None else f"上次操作 {prior_cursor} · {prior:.1f}"
        self.text(summary, rect.x + 16, graph_y + 29, 11, MUTED, max_width=nav_width)
        if not any(v is not None for v in values):
            self.text("棋谱尚无已保存的优势评估", x + 10, graph_y + 14, 12, MUTED)

        if rect.height >= 190:
            if self.snapshot_record is not app.record:
                self.snapshot_record = app.record
                self.snapshots.clear()
            snapshots_y = rect.y + 122
            self.text("局面快照", rect.x + 16, snapshots_y + 21, 14, INK, True)
            card_width = min(214, (graph_width - 14) // 2)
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
                accent = AMBER_EDGE if index == cursor else CYAN_EDGE
                pygame.draw.line(self.screen, accent, (anchor_x, graph_y + chart_height),
                                 (anchor_x, snapshots_y - 5))
                self.snapshot(app.record, active_main, index, card, label, index == cursor)

    def draw_replay(self, app):
        rect = self.play_area if self.compact else self.side
        x, y, width = rect.x + 16, rect.y + 10, rect.width - 32
        self.panel(rect, PAPER, 13, elevated=not self.compact)
        record, env, cursor = app.record, app.replay_env, app.replay_cursor
        actions = record.actions if record is not None else []
        variations = getattr(app, "variations", [])
        active = getattr(app, "replay_branch", None)
        rule = "国际连珠" if record is not None and record.rules == "renju" else "自由五子棋"
        self.text("棋谱复盘", x, y, 21, INK, True, serif=True)
        count = f"{rule} · 操作 {cursor}/{len(actions)}" if record is not None else "导入 JSON 棋谱"
        self.text(count, x + 92, y + 6, 12, MUTED, max_width=width - 92)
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
            self.text(times, x + variation_width, study_y + 6, 12, MUTED, max_width=width - variation_width)

        if self.compact:
            capacity = max(0, (width - variation_width) // 92)
            if len(variations) > capacity:
                self.text("滚轮浏览变化", rect.right - 104, y + 7, 12, CYAN)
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
            self.text(title, self.play_area.x + 2, self.play_area.y + 6, 22,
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
                                x, y + 126, min(width, 267), emphasize=("review_practice",) if item else ())
            if self.compact:
                self.place_board(186 if cursors else 150)
        if not self.compact:
            self.place_board(62)
        self.draw_board(app, self.board_rect)
        hint_offset = 112
        if app.replay_post_game:
            hint_offset = 168 if app.post_game_puzzles else 132
        hint_y = self.play_area.y + (hint_offset if self.compact else 40)
        self.text(app.replay_hint_text, self.play_area.x + 4, hint_y, 13, CYAN, max_width=self.play_area.width - 8)
        self.draw_replay_dock(app, actions, variations, active)

    def draw(self, app):
        self.layout(app.workspace)
        shown_env = app.replay_env if self.workspace == "replay" else app.practice_env if self.workspace == "practice" else None
        self.board_size = shown_env.board_size if shown_env is not None else 15
        self.controls = {}
        self.replay_timeline = pygame.Rect(0, 0, 0, 0)
        self.advanced_anchor = None
        self.model_anchor = None
        self.search_anchor = None

        self.screen.fill(BG)
        self.screen.fill(PINE, (0, 0, self.width, BAR_HEIGHT))
        pygame.draw.line(self.screen, BRASS, (0, BAR_HEIGHT), (self.width, BAR_HEIGHT), 2)

        self.draw_top_bar(app)
        if self.workspace == "match":
            self.draw_match_ribbon(app)
            self.draw_match(app)
        elif self.workspace == "lesson":
            self.draw_lesson(app)
        elif self.workspace == "practice":
            self.draw_practice(app)
        elif self.workspace == "replay":
            self.draw_replay(app)

        footer = "国际连珠 · Taraguchi-10" if app.env.rules == "renju" else "自由五子棋 · 黑先 · 无禁手"
        if self.workspace == "match" and app.mode == "selfplay":
            footer += f"   黑胜 {app.counts[1]} / 白胜 {app.counts[-1]} / 和棋 {app.counts[0]}"
        if self.workspace != "match":
            footer = {"replay": "拖动时间轴查看局面 · ← / → 逐步复盘 · A 分析当前局面",
                      "lesson": "国际连珠 · 规则闯关 · 在棋盘上直接试答",
                      "practice": "从实战失误中巩固棋感 · Esc 返回"}[self.workspace]
            if self.workspace == "practice" and shown_env is not None:
                rule = "国际连珠" if shown_env.rules == "renju" else "自由五子棋"
                footer = f"{rule} · {footer}"
        pygame.draw.line(self.screen, LINE, (self.margin, self.height - 32), (self.width - self.margin, self.height - 32))
        show_shortcut = self.workspace == "match" and self.width >= 760
        self.text(app.notice or footer, self.margin + 2, self.height - 25, 12, MUTED,
                  max_width=self.width - 210 if show_shortcut else self.width - 2 * self.margin - 4)
        if show_shortcut:
            hint_right = "F 展开设置 · H 提示 · N 新局" if self.board_focus else "F 专注棋盘 · H 提示 · N 新局"
            hw = self.font(12).size(hint_right)[0]
            self.text(hint_right, self.width - self.margin - hw - 2, self.height - 25, 12, SUBTLE)

        self.draw_advanced_menu(app)
        self.draw_model_menu(app)
        self.draw_search_menu(app)
        if app.pending_action is not None:
            shade = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
            shade.fill((22, 36, 31, 118))
            self.screen.blit(shade, (0, 0))
            box = pygame.Rect(self.width // 2 - 214, self.height // 2 - 98, 428, 196)
            self.panel(box, PAPER, 14, elevated=False)
            pygame.draw.rect(self.screen, BRASS, (box.x, box.y, box.width, 4), border_top_left_radius=14, border_top_right_radius=14)
            self.text("开始新对局？", box.x + 24, box.y + 24, 24, INK, True, serif=True)
            warning = "上次保存的对局将由新对局替换。" if app.resume_session is not None else "当前棋局将结束，执子与模式按新选择设置。"
            self.text(warning, box.x + 24, box.y + 68, 14, MUTED, max_width=box.width - 48)
            self.controls = {}
            keep_label = "保留上次存档" if app.resume_session is not None else "保留当前棋局"
            self.button("cancel", keep_label, (box.x + 24, box.bottom - 58, 174, 36))
            self.button("confirm", "开始新对局", (box.x + 214, box.bottom - 58, 190, 36), primary=True)
        pygame.display.flip()
