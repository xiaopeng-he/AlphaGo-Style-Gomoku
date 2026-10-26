"""Responsive Pygame rendering and hit targets for the desktop match workspace."""
import pygame

BG = (243, 246, 246)
PAPER = (255, 255, 255)
INK = (30, 40, 42)
MUTED = (99, 114, 119)
LINE = (217, 226, 224)
GREEN = (0, 116, 96)
TINT = (225, 244, 236)
RED = (211, 65, 78)
BOARD = (235, 244, 239)


def coord(move):
    return f"{chr(65 + move[0])}{move[1] + 1}"


class MatchView:
    def __init__(self, size=(1160, 820)):
        self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption("五子棋 · 对弈工作台 | xiaopeng_he")
        self.fonts = {}
        self.controls = {}
        self.board_rect = pygame.Rect(0, 0, 0, 0)
        self.tab = "analysis"
        self.compact_tab = "board"
        self.layout()

    def font(self, size=15, bold=False):
        key = size, bold
        if key not in self.fonts:
            self.fonts[key] = pygame.font.SysFont("microsoftyahei,simhei", size, bold=bold)
        return self.fonts[key]

    def text(self, value, x, y, size=15, color=INK, bold=False, max_width=None):
        font = self.font(size, bold)
        value = str(value)
        if max_width is not None:
            while value and font.size(value)[0] > max_width:
                value = value[:-2] + "…" if len(value) > 2 else ""
        surface = font.render(value, True, color)
        self.screen.blit(surface, (int(x), int(y)))
        return surface.get_rect(topleft=(int(x), int(y)))

    def button(self, key, label, rect, selected=False, enabled=True, primary=False):
        rect = pygame.Rect(rect)
        self.controls[key] = rect if enabled else None
        hover = enabled and rect.collidepoint(pygame.mouse.get_pos())
        background = GREEN if primary else TINT if selected else (232, 239, 237) if hover else PAPER
        pygame.draw.rect(self.screen, background, rect, border_radius=5)
        if not primary:
            pygame.draw.rect(self.screen, GREEN if selected else LINE, rect, 1, border_radius=5)
        color = PAPER if primary else GREEN if selected else INK if enabled else (162, 173, 175)
        text = self.font(14, selected or primary).render(label, True, color)
        self.screen.blit(text, text.get_rect(center=rect.center))

    def layout(self):
        self.width, self.height = self.screen.get_size()
        self.compact = self.width < 940
        self.content_top = 220 if self.compact else 158
        self.content = pygame.Rect(20, self.content_top, self.width - 40, self.height - self.content_top - 40)
        if self.compact:
            self.play_area = self.content.copy()
            self.side = self.content.copy()
        else:
            self.play_area = pygame.Rect(20, self.content_top, self.width - 388, self.content.height)
            self.side = pygame.Rect(self.width - 344, self.content_top, 324, self.content.height)
        size = min(self.play_area.width, self.play_area.height - 48)
        self.board_rect = pygame.Rect(self.play_area.centerx - size // 2, self.play_area.y + 48, size, size)

    def resize(self, size):
        self.screen = pygame.display.set_mode((max(640, size[0]), max(660, size[1])), pygame.RESIZABLE)
        self.layout()

    @staticmethod
    def grid_geometry(rect):
        margin = max(22, int(rect.width * 0.055))
        return rect.left + margin, rect.top + margin, (rect.width - margin * 2) / 14

    def board_point(self, move):
        x, y, step = self.grid_geometry(self.board_rect)
        return round(x + move[0] * step), round(y + move[1] * step)

    def move_at(self, point):
        if not self.board_rect.collidepoint(point):
            return None
        x, y, step = self.grid_geometry(self.board_rect)
        mx, my = round((point[0] - x) / step), round((point[1] - y) / step)
        if 0 <= mx < 15 and 0 <= my < 15:
            if abs(point[0] - x - mx * step) <= step * 0.48 and abs(point[1] - y - my * step) <= step * 0.48:
                return mx, my
        return None

    def draw_board(self, app, rect, sandbox=False):
        pygame.draw.rect(self.screen, BOARD, rect)
        x0, y0, step = self.grid_geometry(rect)
        for i in range(15):
            x, y = round(x0 + i * step), round(y0 + i * step)
            pygame.draw.line(self.screen, (158, 181, 173), (x, round(y0)), (x, round(y0 + 14 * step)))
            pygame.draw.line(self.screen, (158, 181, 173), (round(x0), y), (round(x0 + 14 * step), y))
            self.text(chr(65 + i), x - 4, rect.y + 4, 11, MUTED)
            self.text(i + 1, rect.x + 5, y - 7, 11, MUTED)
        for x, y in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
            pygame.draw.circle(self.screen, (109, 140, 128), (round(x0 + x * step), round(y0 + y * step)), 3)
        numbers = {tuple(action["move"]): i for i, action in enumerate(app.env.history_log, 1)}
        radius = max(5, int(step * 0.41))
        for x in range(15):
            for y in range(15):
                stone = app.env.board[x, y]
                if not stone:
                    continue
                center = round(x0 + x * step), round(y0 + y * step)
                pygame.draw.circle(self.screen, (186, 203, 195), (center[0] + 1, center[1] + 2), radius)
                pygame.draw.circle(self.screen, INK if stone == 1 else PAPER, center, radius)
                pygame.draw.circle(self.screen, (21, 28, 30) if stone == 1 else (146, 166, 157), center, radius, 1)
                if app.show_numbers and not sandbox:
                    label = self.font(max(10, min(14, radius))).render(
                        str(numbers.get((x, y), "")), True, PAPER if stone == 1 else INK)
                    self.screen.blit(label, label.get_rect(center=center))
                if app.env.last_move == (x, y):
                    if app.show_numbers and not sandbox:
                        pygame.draw.circle(self.screen, RED, (center[0] + radius - 2, center[1] - radius + 2), 4)
                    else:
                        pygame.draw.circle(self.screen, RED, center, max(3, radius // 4))
        if app.env.game_over and app.env.winner:
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cells = [app.env.last_move]
                for sign in (-1, 1):
                    x, y = app.env.last_move
                    while True:
                        x, y = x + sign * dx, y + sign * dy
                        if not (0 <= x < 15 and 0 <= y < 15) or app.env.board[x, y] != app.env.winner:
                            break
                        cells.append((x, y))
                if len(cells) >= 5:
                    cells.sort()
                    a, b = cells[0], cells[-1]
                    pygame.draw.line(self.screen, RED, (x0 + a[0] * step, y0 + a[1] * step),
                                     (x0 + b[0] * step, y0 + b[1] * step), 3)
                    break
        candidates = app.analysis["results"] if sandbox else [
            row for row in app.analysis["results"] if row["move"] == app.preview_move]
        if not app.env.game_over:
            for i, row in enumerate(candidates):
                x, y = row["move"]
                if app.env.board[x, y]:
                    continue
                center = round(x0 + x * step), round(y0 + y * step)
                pygame.draw.circle(self.screen, GREEN, center, radius, 2)
                label = self.font(12, True).render(str(i + 1), True, GREEN)
                self.screen.blit(label, label.get_rect(center=center))
        if not sandbox and app.human_turn and app.pending_action is None and app.hover_move is not None:
            x, y = app.hover_move
            if app.env.board[x, y] == 0:
                ghost = pygame.Surface((2 * radius + 2, 2 * radius + 2), pygame.SRCALPHA)
                color = (*INK, 85) if app.human_color == 1 else (255, 255, 255, 190)
                pygame.draw.circle(ghost, color, (radius + 1, radius + 1), radius)
                self.screen.blit(ghost, (x0 + x * step - radius - 1, y0 + y * step - radius - 1))

    def draw_header(self, app):
        w = self.width
        self.text("五子棋", 22, 19, 24, INK, True)
        if not self.compact:
            self.text("GOMOKU / 03", 117, 28, 12, GREEN, True)
        mode_x = 146 if self.compact else 268
        self.button("mode_play", "人机对战", (mode_x, 20, 94, 34), app.mode == "play")
        self.button("mode_selfplay", "AI 自对弈", (mode_x + 100, 20, 98, 34), app.mode == "selfplay")
        if app.mode == "selfplay":
            self.button("pause", "继续" if app.paused else "暂停", (w - 204, 20, 78, 34))
        else:
            self.button("undo", "悔棋", (w - 204, 20, 78, 34), enabled=app.can_undo)
        self.button("new", "新对局", (w - 114, 20, 94, 34), primary=True)
        pygame.draw.line(self.screen, LINE, (20, 70), (w - 20, 70))
        self.text("电脑执子", 24, 91, 14, MUTED)
        self.button("ai_black", "黑棋 · 先手", (100, 84, 114, 34), app.ai_color == 1 or app.mode == "selfplay", app.mode == "play")
        self.button("ai_white", "白棋 · 后手", (220, 84, 114, 34), app.ai_color == -1 or app.mode == "selfplay", app.mode == "play")
        level_x, level_y = (100, 132) if self.compact else (470, 84)
        self.text("搜索档位", 24 if self.compact else 392, level_y + 7, 14, MUTED)
        for index, (name, _, seconds) in enumerate(app.levels):
            self.button(f"level_{index}", f"{name} {seconds:g}s",
                        (level_x + index * 99, level_y, 93, 34), app.level == index)
        self.button("numbers", "序号：开" if app.show_numbers else "序号：关",
                    (w - 124, level_y, 104, 34), app.show_numbers)
        if self.compact:
            for i, (key, label) in enumerate((("board", "对局"), ("analysis", "分析"), ("history", "棋谱"), ("sandbox", "沙盘"))):
                self.button("tab_" + key, label, (20 + i * ((w - 40) // 4), 180, (w - 40) // 4 - 5, 30),
                            self.compact_tab == key)

    def draw_analysis(self, app, rect):
        x, y, width = rect.x + 18, rect.y + 56, rect.width - 36
        if app.analysis["error"]:
            self.text("分析暂时中断", x, y, 18, RED, True)
            self.text(app.analysis["error"], x, y + 34, 13, MUTED, max_width=width)
            self.button("retry", "重新分析", (x, y + 75, width, 36), primary=True)
            return
        index = app.ai_index()
        if index is None:
            index = app.index_history[-1] if app.index_history else 50.0
        side = "黑棋" if app.ai_color == 1 else "白棋"
        self.text(f"AI 优势指数 / {side}", x, y, 14, MUTED)
        self.text(f"{index:.1f}", x + width - 60, y - 7, 23, GREEN, True)
        pygame.draw.rect(self.screen, LINE, (x, y + 30, width, 6), border_radius=3)
        pygame.draw.rect(self.screen, GREEN, (x, y + 30, max(1, round(width * index / 100)), 6), border_radius=3)
        best = app.analysis["results"][0] if app.analysis["results"] else {}
        metrics = (("完成深度", "开局" if best.get("source") == "opening" else str(app.analysis["live_depth"])),
                   ("搜索节点", f"{best.get('nodes', 0):,}"),
                   ("用时", f"{app.search_elapsed:.1f}s"))
        for i, (label, value) in enumerate(metrics):
            mx = x + i * width // 3
            self.text(label, mx, y + 52, 12, MUTED)
            self.text(value, mx, y + 73, 18, INK, True, max_width=width // 3 - 4)
        self.text("候选落点", x, y + 112, 14, INK, True)
        player = "黑方" if app.env.current_player == 1 else "白方"
        self.text(player + "视角", x + width - 68, y + 114, 12, MUTED)
        rows = app.analysis["results"][:5]
        row_height = 32 if rect.height < 470 else 37
        for i, row in enumerate(rows):
            ry = y + 140 + i * row_height
            target = pygame.Rect(x, ry, width, row_height - 3)
            self.controls[f"candidate_{i}"] = target
            if i == 0 or app.preview_move == row["move"]:
                pygame.draw.rect(self.screen, TINT, target, border_radius=4)
            self.text(f"{i + 1:02d}", x + 8, ry + 6, 13, GREEN if i == 0 else MUTED, True)
            self.text(coord(row["move"]), x + 48, ry + 4, 17, INK, True)
            sign = "<= " if row.get("bound") == "upper" else ""
            self.text(f"{sign}{row['win_rate']:.1f}", x + width - 75, ry + 6, 14, GREEN if i == 0 else MUTED)
        if not rows:
            self.text("正在搜索…" if app.analysis["is_computing"] else "暂无候选", x, y + 152, 14, MUTED)
        pv = best.get("pv", [])
        if rect.height >= 470:
            self.text("主变化", x, y + 338, 12, MUTED)
            self.text(" > ".join(coord(move) for move in pv[:5]) or "--",
                      x, y + 359, 14, INK, max_width=width)
        if rect.height >= 540:
            gy, gh = rect.bottom - 91, 50
            self.text("AI 指数走势", x, gy - 22, 12, MUTED)
            pygame.draw.line(self.screen, LINE, (x, gy + gh // 2), (x + width, gy + gh // 2))
            values = app.index_history
            if len(values) > 1:
                points = [(x + i * width / max(8, len(values) - 1), gy + gh * (1 - value / 100))
                          for i, value in enumerate(values)]
                pygame.draw.lines(self.screen, GREEN, False, points, 2)
        self.text("启发式评分，非统计胜率", x, rect.bottom - 24, 11, MUTED)

    def draw_history(self, app, rect):
        x, y = rect.x + 18, rect.y + 58
        width = rect.width - 36
        self.text("回合", x, y, 13, MUTED)
        self.text("黑棋", x + width // 3, y, 13, INK, True)
        self.text("白棋", x + 2 * width // 3, y, 13, MUTED, True)
        history = app.env.history_log
        count = (len(history) + 1) // 2
        visible = max(1, (rect.height - 105) // 33)
        app.history_scroll = min(max(0, app.history_scroll), max(0, count - visible))
        start = max(0, count - visible - app.history_scroll)
        for row in range(start, min(count, start + visible)):
            yy = y + 33 + (row - start) * 33
            pygame.draw.line(self.screen, LINE, (x, yy + 26), (x + width, yy + 26))
            self.text(f"{row + 1:02d}", x, yy, 14, MUTED)
            for side in (0, 1):
                index = row * 2 + side
                if index < len(history):
                    self.text(coord(history[index]["move"]), x + (side + 1) * width // 3,
                              yy, 15, GREEN if index == len(history) - 1 else INK, True)
        if not history:
            self.text("等待第一手落子", x, y + 55, 14, MUTED)
        self.text(f"共 {len(history)} 手", x, rect.bottom - 27, 12, MUTED)

    def draw_side(self, app):
        rect = self.side
        pygame.draw.rect(self.screen, PAPER, rect)
        tab = self.compact_tab if self.compact else self.tab
        if not self.compact:
            for i, (key, label) in enumerate((("analysis", "局势分析"), ("history", "棋谱"), ("sandbox", "沙盘"))):
                self.button("tab_" + key, label, (rect.x + 12 + i * 101, rect.y + 10, 96, 32), tab == key)
        else:
            self.text({"analysis": "局势分析", "history": "对局棋谱", "sandbox": "候选沙盘"}[tab],
                      rect.x + 18, rect.y + 14, 18, INK, True)
        if tab == "analysis":
            self.draw_analysis(app, rect)
        elif tab == "history":
            self.draw_history(app, rect)
        else:
            size = min(rect.width - 24, rect.height - 126)
            sandbox = pygame.Rect(rect.centerx - size // 2, rect.y + 60, size, size)
            self.draw_board(app, sandbox, True)
            self.text("候选编号与分析列表一致", rect.x + 18, sandbox.bottom + 20, 13, MUTED)

    def draw(self, app):
        self.layout()
        self.controls = {}
        self.screen.fill(BG)
        self.draw_header(app)
        if not self.compact or self.compact_tab == "board":
            area = self.play_area
            self.text(app.status_text, area.x + 8, area.y + 6, 18,
                      RED if app.analysis["error"] else GREEN, True, max_width=area.width - 155)
            if app.analysis["error"]:
                self.button("retry_board", "重试", (area.right - 100, area.y + 2, 92, 32))
            else:
                moves = len(app.env.history_log)
                move_label = f"共 {moves} 手" if app.env.game_over else f"第 {moves + 1} 手"
                self.text(move_label, area.right - 80, area.y + 10, 13, MUTED)
            self.draw_board(app, self.board_rect)
        if not self.compact or self.compact_tab != "board":
            self.draw_side(app)
        footer = ("自由五子棋 · 黑先 · 无禁手" if app.mode == "play" else
                  f"自对弈  黑胜 {app.counts[1]} / 白胜 {app.counts[-1]} / 和棋 {app.counts[0]}")
        self.text(app.notice or footer, 22, self.height - 27, 12, MUTED, max_width=self.width - 360 if self.width >= 800 else self.width - 44)
        if self.width >= 800:
            self.text("xiaopeng_he · he_xp815@hotmail.com", self.width - 308, self.height - 25, 11, MUTED)
        if app.pending_action is not None:
            shade = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
            shade.fill((25, 40, 36, 115))
            self.screen.blit(shade, (0, 0))
            box = pygame.Rect(self.width // 2 - 210, self.height // 2 - 96, 420, 192)
            pygame.draw.rect(self.screen, PAPER, box, border_radius=8)
            self.text("开始新对局？", box.x + 24, box.y + 23, 22, INK, True)
            self.text("当前棋局将结束，执子与模式按新选择设置。", box.x + 24, box.y + 70, 14, MUTED)
            self.controls = {}
            self.button("cancel", "保留当前棋局", (box.x + 24, box.bottom - 60, 168, 36))
            self.button("confirm", "开始新对局", (box.x + 212, box.bottom - 60, 184, 36), primary=True)
        pygame.display.flip()
