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

"""Timed Gomoku search. No GUI calls are made by the engine."""
import functools
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import NamedTuple

import numpy as np
from app_paths import data_directory
from env import FREESTYLE, RENJU, TARAGUCHI_RADII, renju_forbidden, move_result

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
    def __init__(self, board, rules=FREESTYLE):
        self.size = board.shape[0]
        self.rules = rules
        self.renju_board = board.copy() if rules == RENJU else None
        self.forbidden = {}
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
        if self.renju_board is not None:
            self.renju_board[divmod(sq, self.size)] = player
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
        if self.renju_board is not None:
            self.renju_board[divmod(sq, self.size)] = 0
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

    def key(self, player):
        return self.rules, self.hash, player

    def allowed(self, sq, player):
        if player != 1 or self.renju_board is None:
            return True
        key = (self.hash, sq)
        if key not in self.forbidden:
            if len(self.forbidden) >= 20_000:
                self.forbidden.clear()
            self.forbidden[key] = renju_forbidden(self.renju_board, *divmod(sq, self.size)) is None
        return self.forbidden[key]

    def wins(self, sq, player):
        if not self.points[0 if player == 1 else 1][sq][1]:
            return False
        if player == 1 and self.renju_board is not None:
            x, y = divmod(sq, self.size)
            winner, _ = move_result(self.renju_board, x, y, player, RENJU, check_full_board=False)
            return winner == player
        return True

    def ordered(self, player, limit=16, preferred=None, policy=None):
        side = 0 if player == 1 else 1
        own, opp = self.points[side], self.points[1 - side]
        candidates = self.candidates()
        wins = [sq for sq in candidates if self.wins(sq, player)]
        if wins:
            return sorted(wins), "win"
        blocks = [sq for sq in candidates if self.wins(sq, -player)]
        if blocks:
            legal_blocks = [sq for sq in blocks if self.allowed(sq, player)]
            if legal_blocks:
                return sorted(legal_blocks), "block" if len(blocks) == 1 else "loss"
            legal_moves = [sq for sq in candidates if self.allowed(sq, player)]
            return legal_moves[:limit], "loss"
        forks = [sq for sq in candidates if own[sq][2] >= 2] if self.rules == FREESTYLE else []
        if forks:
            return sorted(forks), "fork"
        center = (self.size - 1) / 2
        candidates = [sq for sq in candidates if self.allowed(sq, player)]
        if not candidates and self.count and self.count < len(self.cells):
            candidates = [sq for sq, stone in enumerate(self.cells) if not stone and self.allowed(sq, player)]
        candidates.sort(key=lambda sq: (
            sq == preferred, float(policy[sq]) if policy is not None else 0.0,
            own[sq][0] + opp[sq][0] * 1.1,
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


def center_opening_policy(mask, size):
    points = np.flatnonzero(mask)
    x, y = np.divmod(points, size)
    distance = np.maximum(abs(x - size // 2), abs(y - size // 2))
    weight = np.exp(-0.7 * distance)
    policy = np.zeros(size * size, dtype=np.float64)
    policy[points] = weight / weight.sum()
    return policy


def sample_renju_opening_action(game, rng, offer_rate=0.15):
    """Sample one legal Taraguchi-10 action for the seat currently deciding."""
    size = game.board_size
    if game.phase == 'fifth' and rng.random() < offer_rate:
        empty = np.flatnonzero(game.board.reshape(-1) == 0)
        position = Position(game.board, RENJU)
        moves = position.unique_moves(rng.permutation(empty).tolist())[:10]
        return {'kind': 'offer', 'moves': [divmod(point, size) for point in moves]}
    if game.phase in ('swap', 'fifth'):
        return {'kind': 'swap', 'swap': bool(rng.integers(2))}
    if game.phase == 'select':
        return {'kind': 'select', 'move': game.offered_moves[int(rng.integers(len(game.offered_moves)))]}
    mask = np.fromiter((game.can_place(*divmod(point, size)) for point in range(size * size)),
                       dtype=bool, count=size * size)
    point = int(rng.choice(size * size, p=center_opening_policy(mask, size)))
    return {'kind': 'move', 'move': divmod(point, size)}


def white_sixth_candidates(game, rng):
    """Keep the usual sampled sixth move first, then sample seven alternatives."""
    if not (game.rules == RENJU and game.phase == 'place' and len(game.history_log) == 5
            and game.current_player == -1 and game.actor == game.seat_for_color(-1)):
        raise ValueError('Expected White to place the sixth stone after the final opening decision.')
    return white_sixth_candidates_from_board(game.board, rng)


def white_sixth_candidates_from_board(board, rng):
    remaining = (board == 0).ravel()
    size = len(board)
    first = int(rng.choice(remaining.size, p=center_opening_policy(remaining, size)))
    remaining[first] = False
    extra = rng.choice(remaining.size, size=7, replace=False, p=center_opening_policy(remaining, size))
    return [divmod(int(point), size) for point in (first, *extra)]


def white_sixth_scores(board, moves, model):
    """Evaluate regular six-stone positions from the next player's (Black's) view."""
    boards = np.repeat(board[None, :, :], len(moves), axis=0)
    for child, move in zip(boards, moves):
        child[move] = -1
    masks = np.stack([legal_move_mask(child, 1, RENJU) for child in boards])
    _, wdl = model.predict_batch(boards, np.ones(len(moves), dtype=int), masks, np.asarray(moves))
    wdl = np.asarray(wdl)
    return wdl[:, 2] + 0.5 * wdl[:, 1]


def rank_white_sixth(board, moves, model):
    return moves[int(np.argmax(white_sixth_scores(board, moves, model)))]


def renju_swap_placement_mask(board, stage):
    """Legal placements by the acting color after retaining it in the ordinary branch."""
    if not 1 <= stage <= len(TARAGUCHI_RADII):
        raise ValueError('A swap decision needs one through five stones.')
    mask = np.asarray(board) == 0
    if stage < len(TARAGUCHI_RADII):
        distance = np.abs(np.arange(len(board)) - len(board) // 2)
        allowed = distance <= TARAGUCHI_RADII[stage]
        mask &= allowed[:, None] & allowed[None, :]
    return mask.ravel()


def rank_renju_swap(board, stage, color, last_move, model):
    """Compare keep and swap for the same physical seat using mover-relative WDL."""
    mask = renju_swap_placement_mask(board, stage)
    _, (win, draw, loss) = model.predict(board, color, mask, last_move)
    return loss + 0.5 * draw > win + 0.5 * draw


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
        key = pos.key(player)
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
        if kind == "win":
            return MATE - ply - 1
        if kind == "loss":
            return -MATE + ply + 2
        if kind == "fork":
            return MATE - ply - 3
        if not moves:
            return 0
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
                if pos.cells[sq] or not pos.allowed(sq, player):
                    break
                won = pos.wins(sq, player)
                path.append(divmod(sq, pos.size))
                saved.append(pos.push(sq, player))
                if won:
                    break
                player = -player
                entry = self.table.get(pos.key(player))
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


def check_game_over_engine(board, rules=FREESTYLE):
    size = len(board)
    for x in range(size):
        for y in range(size):
            player = int(board[x, y])
            if not player:
                continue
            for dx, dy in DIRECTIONS:
                if (0 <= x + 4 * dx < size and 0 <= y + 4 * dy < size and
                        all(board[x + i * dx, y + i * dy] == player for i in range(1, 5))):
                    if rules == RENJU and player == 1 and any(
                            0 <= x + i * dx < size and 0 <= y + i * dy < size and
                            board[x + i * dx, y + i * dy] == player for i in (-1, 5)):
                        continue
                    return player
    return -2 if np.any(board == 0) else 0


def get_alphago_analysis_live(board, max_capacity_depth, ai_color, progress_callback=None,
                             diversity_mode=False, time_limit=3.0, cancel_event=None,
                             use_cache=True, persist=False, stats=None, transposition_table=None,
                             rules=FREESTYLE, policy=None, assume_in_progress=False, full_root_scores=False):
    started = time.perf_counter()
    board = _validate_board(board, ai_color)
    if rules not in (FREESTYLE, RENJU) or (rules == RENJU and len(board) != 15):
        raise ValueError("Unsupported Gomoku rule or board size.")
    if policy is not None:
        policy = np.asarray(policy).reshape(-1)
        if policy.size != board.size or not np.isfinite(policy).all():
            raise ValueError("Expected one finite policy score per square.")
        use_cache = False
    if full_root_scores:
        # The normal move-selection cache can contain fail-low upper bounds.
        use_cache = False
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
    if rules != FREESTYLE:
        key = f"{rules}:{key}"
    terminal = not assume_in_progress and check_game_over_engine(board, rules) != -2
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
            pos = Position(board, rules)
            remaining = None if time_limit is None else max(0, time_limit - (time.perf_counter() - started))
            if transposition_table is not None and len(transposition_table) > 80000:
                transposition_table.clear()
            search = Search(pos, remaining, cancel_event, transposition_table)
            moves, kind = pos.ordered(ai_color, 20, policy=policy)
            if not diversity_mode and policy is None:
                unique = pos.unique_moves(moves)
                symmetry_pruned = len(moves) - len(unique)
                moves = unique
            side = 0 if ai_color == 1 else 1
            results = [_result(divmod(sq, pos.size),
                               pos.points[side][sq][0] - pos.points[1 - side][sq][0])
                       for sq in moves]
            lone_opponent = pos.count == 1 and -ai_color in pos.cells
            if not moves:
                pass
            elif policy is None and (not pos.count or lone_opponent):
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
                results = [dict(_result(divmod(sq, pos.size), MATE - 1, 1), tactic="win_now") for sq in moves]
                completed = 1
            elif kind == "fork":
                results = [_result(divmod(sq, pos.size), MATE - 3, 1) for sq in moves]
                completed = 1
            elif kind == "loss":
                results = [dict(_result(divmod(sq, pos.size), -MATE + 2, 1), tactic="loss_next") for sq in moves]
                completed = 1
            else:
                try:
                    for depth in range(1, target + 1):
                        current = search.root(moves, depth, ai_color, progress_callback, results, target,
                                              full_root_scores or (diversity_mode and pos.count < 8))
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
        # Opening variety may break exact ties at the completed search depth.
        if diversity_mode and completed and np.count_nonzero(board) < 8 and results:
            choices = [r for r in results if r["bound"] == "exact" and
                       r["score"] == results[0]["score"] and abs(r["score"]) < MATE // 2]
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


def legal_move_mask(board, player, rules=FREESTYLE):
    """Flat board mask for legal placements in the alternating-play phase."""
    mask = (board == 0).ravel()
    if rules == RENJU and player == 1:
        for point in np.flatnonzero(mask):
            if renju_forbidden(board, *divmod(int(point), len(board))):
                mask[point] = False
    return mask


def _normalized_priors(weights):
    total = weights.sum()
    return weights / total if total > 0 else np.full(len(weights), 1 / len(weights))


class _PuctNode:
    __slots__ = ('moves', 'priors', 'visits', 'virtual', 'value_sum', 'children', 'terminal', 'horizon_value', 'pending')

    def __init__(self, terminal=None):
        self.moves = self.priors = self.visits = self.virtual = self.value_sum = None
        self.children = {}
        self.terminal = terminal
        self.horizon_value = None
        self.pending = False

    def expand(self, moves, priors):
        self.moves = moves
        self.priors = _normalized_priors(priors)
        self.visits = np.zeros(len(moves), dtype=np.int32)
        self.virtual = np.zeros(len(moves), dtype=np.int32)
        self.value_sum = np.zeros(len(moves), dtype=np.float64)

    def select(self, exploration):
        visits = self.visits + self.virtual
        mean = (self.value_sum - self.virtual) / np.maximum(1, visits)
        bonus = exploration * self.priors * math.sqrt(max(1, int(visits.sum()))) / (1 + visits)
        scores = mean + bonus
        for edge, child in self.children.items():
            if child.pending:
                scores[edge] = -np.inf
        best = int(np.argmax(scores))
        return best if np.isfinite(scores[best]) else None


class _PuctLeaf(NamedTuple):
    node: _PuctNode
    board: np.ndarray
    player: int
    last_move: object
    path: list
    mask: object = None


def _validate_prediction(weights, wdl, size):
    weights, wdl = np.asarray(weights, dtype=np.float64), np.asarray(wdl, dtype=np.float64)
    if (weights.shape != (size,) or wdl.shape != (3,) or
            not np.isfinite(weights).all() or not np.isfinite(wdl).all() or
            np.any(weights < 0) or np.any(wdl < 0) or not np.any(wdl)):
        raise ValueError('Model must supply finite nonnegative policy and win/draw/loss probabilities.')
    return weights, tuple(float(probability) for probability in wdl / wdl.sum())


class _PuctSearch:
    def __init__(self, board, player, rules, last_move, model, exploration, depth_limit=None):
        self.board, self.player, self.rules = board, player, rules
        self.last_move, self.model, self.exploration = last_move, model, exploration
        self.depth_limit = depth_limit
        self.root = _PuctNode()
        self.max_depth = 0
        self.forward_calls = 0
        self.predicted_positions = 0

    def evaluate(self, board, player, mask, last_move):
        self.forward_calls += 1
        self.predicted_positions += 1
        weights, wdl = self.model.predict(board, player, mask, last_move)
        return _validate_prediction(weights, wdl, board.size)

    def evaluate_batch(self, leaves):
        if len(leaves) == 1:
            leaf = leaves[0]
            return [self.evaluate(leaf.board, leaf.player, leaf.mask, leaf.last_move)]
        self.forward_calls += 1
        self.predicted_positions += len(leaves)
        weights, wdl = self.model.predict_batch(np.stack([leaf.board for leaf in leaves]),
                                                np.asarray([leaf.player for leaf in leaves]),
                                                np.stack([leaf.mask for leaf in leaves]),
                                                np.asarray([leaf.last_move or (-1, -1) for leaf in leaves]))
        if len(weights) != len(leaves) or len(wdl) != len(leaves):
            raise ValueError('Model batch response does not match the number of positions.')
        return [_validate_prediction(policy, outcome, self.board.size) for policy, outcome in zip(weights, wdl)]

    def leaf(self):
        node, board, player, last_move = self.root, self.board.copy(), self.player, self.last_move
        path = []
        flat = board.ravel()
        passed = False
        while node.terminal is None:
            if node.horizon_value is not None:
                return _PuctLeaf(node, board, player, last_move, path)
            if node.moves is None:
                mask = legal_move_mask(board, player, self.rules)
                if mask.any():
                    return _PuctLeaf(node, board, player, last_move, path, mask)
                if len(path) == self.depth_limit:
                    # A forced pass would exceed the horizon and has no placement value.
                    node.horizon_value = 0.0
                    return _PuctLeaf(node, board, player, last_move, path)
                # A forced pass changes the side to move and keeps the board.
                # It never enters the model's placement head.
                node.expand(np.array([board.size]), np.array([1.0]))
            edge = node.select(self.exploration)
            if edge is None:
                return None
            path.append((node, edge))
            candidate = int(node.moves[edge])
            child = node.children.get(edge)
            is_pass = candidate == board.size
            if child is None:
                if is_pass:
                    winner = 0 if passed else None
                else:
                    x, y = divmod(candidate, len(board))
                    winner, _ = move_result(board, x, y, player, self.rules)
                child = _PuctNode(None if winner is None else -winner * player)
                node.children[edge] = child
            if not is_pass:
                flat[candidate] = player
                last_move = divmod(candidate, len(board))
            node, player, passed = child, -player, is_pass
        return _PuctLeaf(node, board, player, last_move, path)

    def backup(self, path, value):
        self.max_depth = max(self.max_depth, len(path))
        for node, edge in reversed(path):
            value = -value
            node.visits[edge] += 1
            node.value_sum[edge] += value

    def simulate(self, count, deadline, is_cancelled):
        leaves = []
        completed = 0
        try:
            while completed + len(leaves) < count and not is_cancelled() and time.perf_counter() < deadline:
                leaf = self.leaf()
                if leaf is None or is_cancelled():
                    break
                if leaf.mask is None:
                    value = leaf.node.terminal if leaf.node.terminal is not None else leaf.node.horizon_value
                    self.backup(leaf.path, value)
                    completed += 1
                else:
                    leaf.node.pending = True
                    for parent, edge in leaf.path:
                        parent.virtual[edge] += 1
                    leaves.append(leaf)
            if not leaves or is_cancelled() or time.perf_counter() >= deadline:
                return completed
            predictions = self.evaluate_batch(leaves)
            if is_cancelled():
                return completed
            for leaf, (weights, wdl) in zip(leaves, predictions):
                value = wdl[0] - wdl[2]
                if len(leaf.path) == self.depth_limit:
                    leaf.node.horizon_value = value
                else:
                    moves = np.flatnonzero(leaf.mask)
                    leaf.node.expand(moves, weights[moves])
                self.backup(leaf.path, value)
            return completed + len(leaves)
        finally:
            for leaf in leaves:
                leaf.node.pending = False
                for parent, edge in leaf.path:
                    parent.virtual[edge] -= 1


def _puct_tactics(board, player, rules, legal):
    position = Position(board, rules)
    nearby = position.candidates()
    wins = [point for point in nearby if legal[point] and position.wins(point, player)]
    if wins:
        return np.asarray(wins), 'win_now'
    blocks = [point for point in nearby if position.wins(point, -player)]
    if not blocks:
        return None, None
    playable = np.asarray([point for point in blocks if legal[point]], dtype=np.intp)
    if len(blocks) == 1 and len(playable) == 1:
        return playable, 'mandatory_block'
    return (playable if len(playable) else np.flatnonzero(legal)), 'loss_next'


def _puct_variation(root, edge, size):
    moves = []
    node = root
    while node is not None and node.visits is not None and node.visits[edge] > 0:
        point = int(node.moves[edge])
        if point == size * size:
            break
        moves.append(divmod(point, size))
        node = node.children.get(edge)
        if node is not None and node.visits is not None:
            edge = int(np.argmax(node.visits))
    return moves


def _puct_rows(moves, size, priors, visits, values, depth, source, tactic, wdl, completed, root=None):
    edges = sorted(range(len(moves)), key=lambda i: (-visits[i], -values[i], -priors[i], moves[i]))
    rows = []
    for i in edges[:5]:
        move = divmod(int(moves[i]), size)
        value = float(values[i])
        score = MATE - 1 if tactic == 'win_now' else -MATE + 2 if tactic == 'loss_next' else round(20_000 * value)
        row = _result(move, score, depth)
        row.update(source=source, tactic=tactic, win_rate=50 * (value + 1), value=value,
                   visits=int(visits[i]), simulations=completed, root_wdl=wdl,
                   pv=_puct_variation(root, i, size) or [move])
        rows.append(row)
    return rows


def get_neural_analysis(board, player, model, *, rules=FREESTYLE, last_move=None,
                        time_limit=1.0, simulations=128, cancel_event=None, stats=None,
                        progress_callback=None, use_tactics=True, exploration=1.5, batch_size=1,
                        root_rng=None, root_noise_fraction=0.0, root_noise_alpha=0.15, max_tree_depth=None):
    """Search with policy priors and mover-view WDL; back up W-L across turns.

    Root inference is not a simulation. The optional stats dict returns the
    full placement policy (visits normalized, or priors if no visit completes).
    A cancelled invocation returns no rows. Time is checked between model calls.
    Set batch_size above one to use compatible models' batched leaf prediction.
    A positive max_tree_depth limits each path from the root in half-moves.
    """
    started = time.perf_counter()
    board = _validate_board(board, player)
    if rules not in (FREESTYLE, RENJU) or (rules == RENJU and len(board) != 15):
        raise ValueError('Unsupported Gomoku rule or board size.')
    if (not isinstance(simulations, (int, np.integer)) or simulations < 0 or
            not isinstance(batch_size, (int, np.integer)) or batch_size < 1 or
            (time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0)) or
            not math.isfinite(exploration) or exploration <= 0):
        raise ValueError('Expected nonnegative budgets and positive exploration and batch size.')
    if (not 0 <= root_noise_fraction <= 1 or not math.isfinite(root_noise_alpha) or root_noise_alpha <= 0 or
            (root_noise_fraction and root_rng is None)):
        raise ValueError('Root noise needs a seeded generator, a fraction in 0..1 and a positive alpha.')
    if max_tree_depth is not None and (not isinstance(max_tree_depth, (int, np.integer)) or max_tree_depth < 1):
        raise ValueError('Neural search depth must be a positive integer or None.')
    if last_move is not None:
        point = np.asarray(last_move)
        if (point.shape != (2,) or not np.issubdtype(point.dtype, np.integer) or
                np.any(point < 0) or np.any(point >= len(board)) or not board[tuple(point)]):
            raise ValueError('Last move must be an occupied point.')
        last_move = tuple(map(int, point))

    deadline = float('inf') if time_limit is None else started + time_limit
    batch_size = int(batch_size) if callable(getattr(model, 'predict_batch', None)) else 1
    cancelled = cancel_event.is_set if cancel_event is not None else lambda: False
    completed = 0
    root_wdl = None
    policy = np.zeros(board.size)
    pass_required = False
    rows = []
    search = _PuctSearch(board, player, rules, last_move, model, exploration, max_tree_depth)
    if not cancelled() and check_game_over_engine(board, rules) == -2:
        legal = legal_move_mask(board, player, rules)
        pass_required = not legal.any()
        if not pass_required:
            moves, tactic = _puct_tactics(board, player, rules, legal) if use_tactics else (None, None)
            if moves is None:
                moves = np.flatnonzero(legal)
            if tactic in ('win_now', 'loss_next'):
                root_wdl = (1.0, 0.0, 0.0) if tactic == 'win_now' else (0.0, 0.0, 1.0)
                values = np.full(len(moves), root_wdl[0] - root_wdl[2])
                policy[moves] = 1 / len(moves)
                rows = _puct_rows(moves, len(board), policy[moves], np.zeros(len(moves), dtype=int), values,
                                  0, 'rule_tactic', tactic, root_wdl, completed)
            elif not cancelled() and time.perf_counter() < deadline:
                weights, root_wdl = search.evaluate(board, player, legal, last_move)
                priors = weights[moves]
                if root_noise_fraction:
                    noise = root_rng.dirichlet(np.full(len(moves), root_noise_alpha))
                    priors = (1 - root_noise_fraction) * _normalized_priors(priors) + root_noise_fraction * noise
                root = search.root
                root.expand(moves, priors)

                def snapshot():
                    mean_value = root.value_sum / np.maximum(1, root.visits)
                    values = np.where(root.visits > 0, mean_value, root_wdl[0] - root_wdl[2])
                    source = 'neural_puct' if completed else 'neural_prior_only'
                    return _puct_rows(moves, len(board), root.priors, root.visits, values, search.max_depth,
                                      source, tactic, root_wdl, completed, root)

                next_update = started + 0.20
                while completed < simulations and not cancelled() and time.perf_counter() < deadline:
                    batch = search.simulate(min(batch_size, simulations - completed), deadline, cancelled)
                    if not batch:
                        break
                    completed += batch
                    if progress_callback and completed < simulations and not cancelled():
                        now = time.perf_counter()
                        if next_update <= now < deadline:
                            live = snapshot()
                            progress_callback(live, search.max_depth, max_tree_depth or simulations,
                                              live[0]['move'], False)
                            next_update = now + 0.20
                policy[moves] = _normalized_priors(root.visits) if completed else root.priors
                rows = snapshot()
            else:
                x, y = np.divmod(moves, len(board))
                center = (len(board) - 1) / 2
                priors = _normalized_priors(1 / (1 + (x - center) ** 2 + (y - center) ** 2))
                policy[moves] = priors
                rows = _puct_rows(moves, len(board), priors, np.zeros(len(moves), dtype=int), np.zeros(len(moves)),
                                  0, 'neural_timeout_fallback', tactic, None, completed)

    was_cancelled = cancelled()
    metadata = dict(completed_simulations=completed, simulations=simulations,
                    cancelled=was_cancelled, elapsed=time.perf_counter() - started,
                    depth=search.max_depth, max_tree_depth=max_tree_depth, forward_calls=search.forward_calls,
                    predicted_positions=search.predicted_positions, batch_size=batch_size,
                    root_wdl=root_wdl if not was_cancelled else None, pass_required=pass_required,
                    policy=policy if not was_cancelled else np.zeros(board.size))
    if stats is not None:
        stats.update(metadata)
    if was_cancelled:
        rows = []
    for row in rows:
        row['elapsed'] = metadata['elapsed']
    if progress_callback:
        progress_callback(rows, search.max_depth, max_tree_depth or simulations, None, True)
    return rows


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
