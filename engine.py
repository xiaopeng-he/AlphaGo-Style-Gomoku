# ==============================================================================
#    ___   __      __       __             _____     ____        __         
#   / _ | / /___  / /  ___ / /  ___  ___  / __/ /_  __\ \  __ __/ /__       
#  / __ |/ / / / / _ \/ _ `/ _ \/ _ \/___/\ \/ __/ / -_)_\ \/ // / / -_)      
# /_/ |_/_/_/ /_/_//_/\_,_/_//_/\___/   /___/\__/  \__//_/\_, /_/\__/       
#                                                        /___/              
# ==============================================================================
# Project: AlphaGo-Style 五子棋对弈平台 (AlphaGo-Style Gomoku Platform)
# Author:  he_xp815
# Contact: he_xp815@hotmail.com
# 
# Copyright (c) 2026 he_xp815. All rights reserved.
# 本系统架构受版权保护。保留原作者署名权，禁止恶意抹除或篡改核心版权信息。
# ==============================================================================

"""Timed freestyle Gomoku search. No GUI calls are made by the engine."""
import functools
import json
import math
import os
from pathlib import Path
import random
import threading
import time

import numpy as np
from app_paths import data_directory

ENGINE_VERSION = 3
MEMORY_FILE = str(data_directory(__file__) / "brain_memory_v3.json")
MATE = 100_000_000
FIVE = 10_000_000
OPEN_FOUR = 200_000
FOUR = 20_000
THREE = 3_000
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
memory_db = {}
memory_lock = threading.RLock()


def load_memory():
    global memory_db
    memory_db = {}
    try:
        with open(MEMORY_FILE, encoding="utf-8") as stream:
            data = json.load(stream)
        if data.get("version") == ENGINE_VERSION and isinstance(data.get("positions"), dict):
            memory_db = dict(list(data["positions"].items())[-2048:])
    except (OSError, ValueError, AttributeError):
        memory_db = {}


def save_memory():
    # Serialize writers as well as snapshots. A failed save must not lose a move.
    with memory_lock:
        temporary = MEMORY_FILE + f".{os.getpid()}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as stream:
                json.dump({"version": ENGINE_VERSION, "positions": memory_db}, stream)
            os.replace(temporary, MEMORY_FILE)
        except OSError:
            return False
    return True


def get_board_hash(board, player=1):
    return f"{ENGINE_VERSION}:{board.shape[0]}:{player}:" + np.asarray(board, dtype=np.int8).tobytes().hex()


@functools.lru_cache(maxsize=65536)
def _point_line(line):
    # The center is the proposed stone; only threats involving it count.
    if "11111" in line:
        return FIVE, 1, 0, 0
    completions = set()
    for start in range(5):
        window = line[start:start + 5]
        if window.count("1") == 4 and window.count("0") == 1:
            completions.add(start + window.index("0"))
    if completions:
        return (OPEN_FOUR if len(completions) > 1 else FOUR), 0, len(completions), 0
    for pattern in ("01110", "010110", "011010"):
        start = line.find(pattern)
        while start >= 0:
            if start < 4 < start + len(pattern) - 1:
                return THREE, 0, 0, 1
            start = line.find(pattern, start + 1)
    score = 0
    for start in range(5):
        window = line[start:start + 5]
        if "2" not in window:
            score = max(score, (0, 2, 35, 250, FOUR, FIVE)[window.count("1")])
    return score, 0, 0, 0


@functools.lru_cache(maxsize=32768)
def _line_score(line):
    score = 0
    for player, sign in (("1", 1), ("2", -1)):
        opponent = "2" if player == "1" else "1"
        for start in range(len(line) - 4):
            part = line[start:start + 5]
            if opponent not in part:
                score += sign * (0, 2, 30, 350, FOUR, FIVE)[part.count(player)]
        score += sign * line.count("0" + player * 3 + "0") * THREE
        score += sign * line.count("0" + player * 4 + "0") * OPEN_FOUR
        for pattern in ("010110", "011010"):
            score += sign * line.count(pattern.replace("1", player)) * THREE
    return score


@functools.lru_cache(maxsize=65536)
def _window_features(code):
    digits = [(code >> (2 * index)) & 3 for index in range(9)]
    black = "".join("1" if index == 4 else "0122"[digit] for index, digit in enumerate(digits))
    white = "".join("1" if index == 4 else "0212"[digit] for index, digit in enumerate(digits))
    return _point_line(black), _point_line(white)


@functools.lru_cache(maxsize=8)
def _geometry(size):
    lines = []
    memberships = [[] for _ in range(size * size)]
    windows = [[None] * 4 for _ in range(size * size)]
    affected = [[] for _ in range(size * size)]
    neighbors = [[] for _ in range(size * size)]
    for x in range(size):
        for y in range(size):
            cell = x * size + y
            for axis, (dx, dy) in enumerate(DIRECTIONS):
                windows[cell][axis] = tuple(
                    (x + step * dx) * size + y + step * dy
                    if 0 <= x + step * dx < size and 0 <= y + step * dy < size else -1
                    for step in range(-4, 5))
                for step in range(-4, 5):
                    nx, ny = x + step * dx, y + step * dy
                    if step and 0 <= nx < size and 0 <= ny < size:
                        affected[cell].append((nx * size + ny, axis, 2 * (4 - step)))
                if not (0 <= x - dx < size and 0 <= y - dy < size):
                    line = []
                    nx, ny = x, y
                    while 0 <= nx < size and 0 <= ny < size:
                        line.append(nx * size + ny)
                        nx, ny = nx + dx, ny + dy
                    if len(line) >= 5:
                        for sq in line:
                            memberships[sq].append(len(lines))
                        lines.append(tuple(line))
            neighbors[cell] = [
                nx * size + ny
                for nx in range(max(0, x - 2), min(size, x + 3))
                for ny in range(max(0, y - 2), min(size, y + 3))
                if (nx, ny) != (x, y)]
    rng = random.Random(20260926 + size)
    zobrist = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(size * size)]
    return lines, memberships, windows, affected, neighbors, zobrist


@functools.lru_cache(maxsize=8)
def _symmetries(size):
    mappings = []
    for reflect in (False, True):
        for rotations in range(4):
            mapping = []
            for sq in range(size * size):
                x, y = divmod(sq, size)
                if reflect:
                    x = size - 1 - x
                for _ in range(rotations):
                    x, y = size - 1 - y, x
                mapping.append(x * size + y)
            mappings.append(tuple(mapping))
    return mappings


class Position:
    """Incrementally update only the four lines touched by a move."""
    def __init__(self, board):
        self.size = board.shape[0]
        self.cells = [int(value) for value in board.flat]
        (self.lines, self.memberships, self.windows, self.affected,
         self.neighbors, self.zobrist) = _geometry(self.size)
        self.count = sum(value != 0 for value in self.cells)
        self.hash = 0
        self.near = [0] * len(self.cells)
        for sq, value in enumerate(self.cells):
            if value:
                self.hash ^= self.zobrist[sq][0 if value == 1 else 1]
                for other in self.neighbors[sq]:
                    self.near[other] += 1
        self.line_scores = [self.score_line(line) for line in self.lines]
        self.total = sum(self.line_scores)
        # Two bits per square: empty, black, white, off-board. A move changes
        # one field in each affected window, instead of rebuilding both strings.
        self.window_codes = [[
            sum((3 if sq < 0 else 1 if self.cells[sq] == 1 else
                 2 if self.cells[sq] == -1 else 0) << (2 * index)
                for index, sq in enumerate(window)) for window in axes]
            for axes in self.windows]
        self.features = [[[(0, 0, 0, 0)] * 4 for _ in self.cells] for _ in range(2)]
        self.points = [[(0, 0, 0, 0)] * len(self.cells) for _ in range(2)]
        for sq, value in enumerate(self.cells):
            if not value:
                for side in range(2):
                    self.features[side][sq] = [self.feature(sq, axis, side) for axis in range(4)]
                    self.points[side][sq] = self.combine(side, sq)

    def feature(self, sq, axis, side):
        return _window_features(self.window_codes[sq][axis])[side]

    def combine(self, side, sq):
        a, b, c, d = self.features[side][sq]
        score = a[0] + b[0] + c[0] + d[0]
        wins = a[1] + b[1] + c[1] + d[1]
        fours = a[2] + b[2] + c[2] + d[2]
        threes = a[3] + b[3] + c[3] + d[3]
        if fours >= 2:
            score += OPEN_FOUR
        elif fours and threes:
            score += 100_000
        elif threes >= 2:
            score += 40_000
        return score, wins, fours, threes

    def score_line(self, line):
        return _line_score("".join("0" if self.cells[sq] == 0 else
                                   "1" if self.cells[sq] == 1 else "2" for sq in line))

    def push(self, sq, player):
        assert self.cells[sq] == 0
        saved_lines = [(idx, self.line_scores[idx]) for idx in self.memberships[sq]]
        self.cells[sq] = player
        self.count += 1
        self.hash ^= self.zobrist[sq][0 if player == 1 else 1]
        for other in self.neighbors[sq]:
            self.near[other] += 1
        for idx, previous in saved_lines:
            self.line_scores[idx] = self.score_line(self.lines[idx])
            self.total += self.line_scores[idx] - previous
        saved_features, saved_points, saved_codes = [], [], []
        changed = set()
        for cell, axis, shift in self.affected[sq]:
            if self.cells[cell]:
                continue
            changed.add(cell)
            previous_code = self.window_codes[cell][axis]
            saved_codes.append((cell, axis, previous_code))
            self.window_codes[cell][axis] = previous_code | ((1 if player == 1 else 2) << shift)
            updated = _window_features(self.window_codes[cell][axis])
            for side in range(2):
                saved_features.append((side, cell, axis, self.features[side][cell][axis]))
                self.features[side][cell][axis] = updated[side]
        for cell in changed:
            for side in range(2):
                saved_points.append((side, cell, self.points[side][cell]))
                self.points[side][cell] = self.combine(side, cell)
        return sq, player, saved_lines, saved_features, saved_points, saved_codes

    def pop(self, saved):
        sq, player, saved_lines, saved_features, saved_points, saved_codes = saved
        self.cells[sq] = 0
        self.count -= 1
        self.hash ^= self.zobrist[sq][0 if player == 1 else 1]
        for other in self.neighbors[sq]:
            self.near[other] -= 1
        for idx, previous in saved_lines:
            self.total += previous - self.line_scores[idx]
            self.line_scores[idx] = previous
        for side, cell, axis, previous in saved_features:
            self.features[side][cell][axis] = previous
        for side, cell, previous in saved_points:
            self.points[side][cell] = previous
        for cell, axis, previous in saved_codes:
            self.window_codes[cell][axis] = previous

    def candidates(self):
        if not self.count:
            return [(self.size // 2) * self.size + self.size // 2]
        return [sq for sq, value in enumerate(self.cells) if not value and self.near[sq]]

    def ordered(self, player, limit=16, preferred=None):
        side = 0 if player == 1 else 1
        own, opp = self.points[side], self.points[1 - side]
        candidates = self.candidates()
        wins = [sq for sq in candidates if own[sq][1]]
        if wins:
            return sorted(wins), "win"
        blocks = [sq for sq in candidates if opp[sq][1]]
        if blocks:
            return sorted(blocks), "block" if len(blocks) == 1 else "loss"
        forks = [sq for sq in candidates if own[sq][2] >= 2]
        if forks:
            return sorted(forks), "fork"
        center = (self.size - 1) / 2
        candidates.sort(key=lambda sq: (
            sq == preferred, own[sq][0] + opp[sq][0] * 1.1,
            -abs(sq // self.size - center) - abs(sq % self.size - center), -sq), reverse=True)
        # Never drop forcing moves just because they fall outside the quiet width.
        forcing = [sq for sq in candidates if own[sq][2] or opp[sq][2]]
        return list(dict.fromkeys(forcing + candidates[:limit])), "quiet"

    def unique_moves(self, moves):
        occupied = [sq for sq, stone in enumerate(self.cells) if stone]
        symmetries = [mapping for mapping in _symmetries(self.size)
                      if all(self.cells[sq] == self.cells[mapping[sq]] for sq in occupied)]
        seen, unique = set(), []
        for sq in moves:
            if sq not in seen:
                unique.append(sq)
                seen.update(mapping[sq] for mapping in symmetries)
        return unique


class SearchStopped(Exception):
    pass


class Search:
    def __init__(self, position, time_limit, cancel_event, table=None):
        self.position = position
        self.start = time.perf_counter()
        self.deadline = self.start + time_limit if time_limit is not None else float("inf")
        self.cancel_event = cancel_event
        self.nodes = 0
        self.tt_hits = 0
        self.table = table if table is not None else {}

    def check_stop(self):
        if ((self.cancel_event is not None and self.cancel_event.is_set()) or
                time.perf_counter() >= self.deadline):
            raise SearchStopped

    def negamax(self, depth, alpha, beta, player, ply, extension=6):
        self.check_stop()
        self.nodes += 1
        pos = self.position
        if pos.count == len(pos.cells):
            return 0
        key = (pos.hash, player)
        entry = self.table.get(key) if depth > 0 else None
        alpha_original = alpha
        preferred = entry[3] if entry else None
        if entry and entry[0] >= depth:
            value = entry[1]
            if value > MATE // 2:
                value -= ply
            elif value < -MATE // 2:
                value += ply
            self.tt_hits += 1
            if entry[2] == "exact":
                return value
            if entry[2] == "lower":
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value
        moves, kind = pos.ordered(player, 12 if depth >= 3 else 16, preferred)
        if not moves:
            return 0
        if kind == "win":
            return MATE - ply - 1
        if kind == "loss":
            return -MATE + ply + 2
        if kind == "fork":
            return MATE - ply - 3
        if depth <= 0:
            stand_pat = max(-MATE // 4, min(MATE // 4, pos.total * player))
            if extension <= 0:
                return stand_pat
            side = 0 if player == 1 else 1
            # Passing is not legal when the opponent can create an open/double four.
            # Search the defenses too; attack-only quiescence hides these losses.
            danger = any(pos.points[1 - side][sq][2] >= 2 for sq in moves)
            if kind == "quiet" and not danger:
                if stand_pat >= beta:
                    return stand_pat
                alpha = max(alpha, stand_pat)
                moves = [sq for sq in moves if pos.points[side][sq][2]]
                if not moves:
                    return stand_pat
                best = stand_pat
            else:
                best = -MATE
        else:
            best = -MATE
        best_move = moves[0]
        for sq in moves:
            saved = pos.push(sq, player)
            try:
                value = -self.negamax(depth - 1, -beta, -alpha, -player, ply + 1,
                                      extension - 1 if depth <= 0 else extension)
            finally:
                pos.pop(saved)
            if value > best:
                best, best_move = value, sq
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        if depth > 0:
            bound = "upper" if best <= alpha_original else "lower" if best >= beta else "exact"
            stored = best + ply if best > MATE // 2 else best - ply if best < -MATE // 2 else best
            if len(self.table) < 100_000:
                self.table[key] = (depth, stored, bound, best_move)
        return best

    def root(self, moves, depth, player, callback, previous, target, full_window=False):
        results = []
        alpha = -MATE
        for sq in moves:
            self.check_stop()
            move = divmod(sq, self.position.size)
            if callback:
                callback(previous[:5], depth - 1, target, move, False)
            saved = self.position.push(sq, player)
            try:
                score = -self.negamax(depth - 1, -MATE, MATE if full_window else -alpha, -player, 1)
            finally:
                self.position.pop(saved)
            results.append(_result(move, score, depth, "upper" if score <= alpha and not full_window else "exact"))
            alpha = max(alpha, score)
        results.sort(key=lambda res: res["score"], reverse=True)
        return results

    def principal_variation(self, move, player, depth):
        pos = self.position
        sq = move[0] * pos.size + move[1]
        path, saved = [], []
        try:
            for _ in range(min(depth, 8)):
                if pos.cells[sq]:
                    break
                won = pos.points[0 if player == 1 else 1][sq][1]
                path.append(divmod(sq, pos.size))
                saved.append(pos.push(sq, player))
                if won:
                    break
                player = -player
                entry = self.table.get((pos.hash, player))
                if not entry or entry[2] != "exact":
                    break
                sq = entry[3]
        finally:
            for state in reversed(saved):
                pos.pop(state)
        return path


def _result(move, score, depth=0, bound="exact"):
    # Kept for API compatibility; this is an evaluation index, not calibrated odds.
    index = 100.0 / (1.0 + math.exp(-max(-10, min(10, score / 6000.0))))
    return {"move": tuple(int(v) for v in move), "score": int(score),
            "win_rate": index, "depth": depth, "bound": bound}


def _validate_board(board, player):
    board = np.asarray(board)
    if board.ndim != 2 or board.shape[0] != board.shape[1] or not 5 <= board.shape[0] <= 25:
        raise ValueError("Expected a square board with size 5..25.")
    if player not in (1, -1) or not np.isin(board, (-1, 0, 1)).all():
        raise ValueError("Board values must be -1, 0, 1; player must be -1 or 1.")
    return np.array(board, dtype=np.int8, copy=True)


def check_game_over_engine(board):
    size = len(board)
    for x in range(size):
        for y in range(size):
            player = int(board[x, y])
            if not player:
                continue
            for dx, dy in DIRECTIONS:
                if (0 <= x + 4 * dx < size and 0 <= y + 4 * dy < size and
                        all(board[x + i * dx, y + i * dy] == player for i in range(1, 5))):
                    return player
    return -2 if np.any(board == 0) else 0


def get_alphago_analysis_live(board, max_capacity_depth, ai_color, progress_callback=None,
                             diversity_mode=False, time_limit=3.0, cancel_event=None,
                             use_cache=True, persist=False, stats=None, transposition_table=None):
    started = time.perf_counter()
    board = _validate_board(board, ai_color)
    if max_capacity_depth < 1:
        raise ValueError("Search depth must be positive.")
    if time_limit is not None and time_limit < 0:
        raise ValueError("Time limit cannot be negative.")
    target = int(max_capacity_depth)
    completed = 0
    search = None
    results = []
    cancelled = False
    cache_hit = False
    symmetry_pruned = 0
    key = get_board_hash(board, ai_color)
    terminal = check_game_over_engine(board) != -2
    if not terminal and not (cancel_event is not None and cancel_event.is_set()):
        if use_cache and not diversity_mode:
            with memory_lock:
                entry = memory_db.get(key)
                if (isinstance(entry, dict) and isinstance(entry.get("depth"), int) and
                        entry["depth"] >= target):
                    try:
                        cached = [dict(item, move=tuple(item["move"])) for item in entry["analysis"]]
                        if cached and all(len(r["move"]) == 2 and
                                          all(isinstance(v, int) and 0 <= v < len(board) for v in r["move"]) and
                                          board[r["move"]] == 0 and math.isfinite(r["score"]) and
                                          math.isfinite(r["win_rate"]) for r in cached):
                            results, completed, cache_hit = cached, entry["depth"], True
                    except (KeyError, TypeError, ValueError, IndexError):
                        pass
        if not results:
            pos = Position(board)
            remaining = None if time_limit is None else max(0, time_limit - (time.perf_counter() - started))
            if transposition_table is not None and len(transposition_table) > 80000:
                transposition_table.clear()
            search = Search(pos, remaining, cancel_event, transposition_table)
            moves, kind = pos.ordered(ai_color, 20)
            if not diversity_mode:
                unique = pos.unique_moves(moves)
                symmetry_pruned = len(moves) - len(unique)
                moves = unique
            side = 0 if ai_color == 1 else 1
            results = [_result(divmod(sq, pos.size),
                               pos.points[side][sq][0] - pos.points[1 - side][sq][0])
                       for sq in moves]
            lone_opponent = pos.count == 1 and -ai_color in pos.cells
            if not pos.count or lone_opponent:
                if lone_opponent:
                    stone = pos.cells.index(-ai_color)
                    sx, sy = divmod(stone, pos.size)
                    center = pos.size // 2
                    replies = [(x, y) for x in range(max(0, sx - 1), min(pos.size, sx + 2))
                               for y in range(max(0, sy - 1), min(pos.size, sy + 2)) if (x, y) != (sx, sy)]
                    # Contest the opening locally; at the center prefer a diagonal.
                    opening = min(replies, key=lambda m: (
                        max(abs(m[0] - center), abs(m[1] - center)),
                        not (abs(m[0] - sx) == abs(m[1] - sy) == 1), m))
                else:
                    opening = divmod(moves[0], pos.size)
                results = [dict(_result(opening, 0, 1), source="opening")]
                completed = 1
            elif kind == "win":
                results = [_result(divmod(sq, pos.size), MATE - 1, 1) for sq in moves]
                completed = 1
            elif kind == "fork":
                results = [_result(divmod(sq, pos.size), MATE - 3, 1) for sq in moves]
                completed = 1
            elif kind == "loss":
                results = [_result(divmod(sq, pos.size), -MATE + 2, 1) for sq in moves]
                completed = 1
            else:
                try:
                    for depth in range(1, target + 1):
                        current = search.root(moves, depth, ai_color, progress_callback, results, target,
                                              diversity_mode and pos.count < 8)
                        results, completed = current, depth
                        for item in results[:5]:
                            item.update(nodes=search.nodes, tt_hits=search.tt_hits,
                                        elapsed=time.perf_counter() - started,
                                        pv=search.principal_variation(item["move"], ai_color, depth))
                        moves = [r["move"][0] * pos.size + r["move"][1] for r in results]
                        if progress_callback:
                            progress_callback(results[:5], depth, target, None, False)
                        if abs(results[0]["score"]) > MATE // 2:
                            break
                except SearchStopped:
                    pass
            for item in results[:5]:
                item.setdefault("pv", [item["move"]])
            cancelled = cancel_event is not None and cancel_event.is_set()
            if completed and use_cache and not cancelled:
                with memory_lock:
                    old = memory_db.get(key, {})
                    old_depth = old.get("depth", 0) if isinstance(old, dict) else 0
                    if not isinstance(old_depth, int) or completed >= old_depth:
                        memory_db[key] = {"depth": completed, "analysis": [dict(r) for r in results[:5]]}
                    while len(memory_db) > 2048:
                        memory_db.pop(next(iter(memory_db)))
                if persist:
                    save_memory()
        # Only training openings may explore near-equal, fully evaluated choices.
        if diversity_mode and completed and np.count_nonzero(board) < 8 and results:
            choices = [r for r in results if r["bound"] == "exact" and
                       results[0]["score"] - r["score"] <= 100 and abs(r["score"]) < MATE // 2]
            if len(choices) > 1:
                selected = random.choice(choices)
                results = [selected] + [r for r in results if r is not selected]
    cancelled = cancelled or (cancel_event is not None and cancel_event.is_set())
    if cancelled:
        results = []
    metadata = {"depth": completed, "nodes": search.nodes if search else 0,
                "tt_hits": search.tt_hits if search else 0,
                "elapsed": time.perf_counter() - started, "cancelled": cancelled,
                "cache_hit": cache_hit, "target_depth": target}
    metadata.update(symmetry_pruned=symmetry_pruned)
    if stats is not None:
        stats.update(metadata)
    results = [dict(item, **metadata) for item in results[:5]]
    if progress_callback:
        progress_callback(results, completed, target, None, True)
    return results


def evaluate_board_numpy(board, player):
    return Position(_validate_board(board, player)).total * player


def get_ordered_moves_smart(board, top_k=15, player=1):
    pos = Position(_validate_board(board, player))
    moves, _ = pos.ordered(player, top_k)
    return [divmod(sq, pos.size) for sq in moves]


def minimax_alpha_beta(board, depth, alpha, beta, is_maximizing, max_player_color):
    winner = check_game_over_engine(board)
    if winner != -2:
        return None, MATE if winner == max_player_color else -MATE if winner == -max_player_color else 0
    if depth <= 0:
        return None, evaluate_board_numpy(board, max_player_color)
    player = max_player_color if is_maximizing else -max_player_color
    results = get_alphago_analysis_live(board, max(1, depth), player,
                                        time_limit=None, use_cache=False)
    if not results:
        winner = check_game_over_engine(board)
        return None, MATE if winner == max_player_color else -MATE if winner == -max_player_color else 0
    return results[0]["move"], results[0]["score"] * (1 if is_maximizing else -1)


load_memory()
