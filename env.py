# ==============================================================================
#    ___   __      __       __             _____     ____        __         
#   / _ | / /___  / /  ___ / /  ___  ___  / __/ /_  __\ \  __ __/ /__       
#  / __ |/ / / / / _ \/ _ `/ _ \/ _ \/___/\ \/ __/ / -_)_\ \/ // / / -_)      
# /_/ |_/_/_/ /_/_//_/\_,_/_//_/\___/   /___/\__/  \__//_/\_, /_/\__/       
#                                                        /___/              
# ==============================================================================
# Project: AlphaGo-Style 五子棋对弈平台 (AlphaGo-Style Gomoku Platform)
# Author:  xiaopeng_he
# Contact: he_xp815@hotmail.com
# 
# Copyright (c) 2026 he_xp815. All rights reserved.
# 本系统架构受版权保护。保留原作者署名权，禁止恶意抹除或篡改核心版权信息。
# ==============================================================================
from numbers import Integral, Real

import numpy as np


FREESTYLE = 'freestyle'
RENJU = 'renju'
AUTOMATIC = 'automatic'
MANUAL = 'manual'
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
TARAGUCHI_RADII = (0, 1, 2, 3, 4)


def _stone(board, x, y):
    if 0 <= x < len(board) and 0 <= y < len(board):
        return board[x][y]
    return None


def _line_lengths(board, x, y, player):
    lengths = []
    for dx, dy in DIRECTIONS:
        length = 1
        for sign in (-1, 1):
            i, j = x + sign * dx, y + sign * dy
            while _stone(board, i, j) == player:
                length += 1
                i, j = i + sign * dx, j + sign * dy
        lengths.append(length)
    return lengths


def _four_and_three_shapes(board, x, y):
    """Return four identities and candidate extensions for apparent open threes."""
    fours, threes = set(), {}
    for axis, (dx, dy) in enumerate(DIRECTIONS):
        line = [_stone(board, x + offset * dx, y + offset * dy)
                for offset in range(-5, 6)]
        if line.count(1) < 3:
            continue
        for start in range(1, 6):
            window = line[start:start + 5]
            if (window.count(1) == 4 and window.count(0) == 1 and
                    line[start - 1] != 1 and line[start + 5] != 1):
                occupied = tuple(start + index for index, stone in enumerate(window) if stone == 1)
                fours.add((axis, occupied))
                if len(fours) == 2:
                    return fours, threes
        for start in range(2, 6):
            window = line[start:start + 4]
            if (window.count(1) == 3 and window.count(0) == 1 and
                    line[start - 1] == line[start + 4] == 0 and
                    line[start - 2] != 1 and line[start + 5] != 1):
                occupied = tuple(start + index for index, stone in enumerate(window) if stone == 1)
                empty = start + window.index(0) - 5
                threes.setdefault((axis, occupied), []).append((x + empty * dx, y + empty * dy))
    return fours, threes


def _black_result(board, x, y):
    lengths = _line_lengths(board, x, y, 1)
    if 5 in lengths:
        return 1, 'five'
    if max(lengths) > 5:
        return -1, 'overline'

    board[x][y] = 1
    try:
        fours, threes = _four_and_three_shapes(board, x, y)
        if len(fours) >= 2:
            return -1, 'double_four'
        if len(threes) >= 2:
            # An open three needs a legal extension to straight four that
            # does not also complete five (RIF sections 3 and 9.3).
            legal_threes = 0
            for extensions in threes.values():
                if any(_black_result(board, i, j)[0] is None for i, j in extensions):
                    legal_threes += 1
                    if legal_threes == 2:
                        return -1, 'double_three'
        return None, None
    finally:
        board[x][y] = 0


def renju_forbidden(board, x, y):
    """Classify a proposed black stone at a vacant intersection, without changing the board."""
    winner, reason = _black_result(np.asarray(board).tolist(), x, y)
    return reason if winner == -1 else None


def move_result(board, x, y, player, rules=FREESTYLE, *, check_full_board=True):
    """Return (winner, reason) for a proposed stone at a vacant intersection.

    Use 0 for a draw and None while play continues. Search callers that already
    track vacant intersections can skip the full-board scan.
    """
    cells = np.asarray(board)
    position = cells.tolist()
    if rules == RENJU and player == 1:
        winner, reason = _black_result(position, x, y)
        if winner is not None:
            return winner, reason
    elif max(_line_lengths(position, x, y, player)) >= 5:
        return player, 'five'
    if check_full_board and np.count_nonzero(cells) == cells.size - 1:
        return 0, 'board_full'
    return None, None


def _move_coordinates(move):
    if (isinstance(move, (list, tuple)) and len(move) == 2 and
            all(isinstance(value, Integral) and not isinstance(value, bool) for value in move)):
        return tuple(map(int, move))
    return None


def _symmetric_points(board, move):
    """Map a point through rotations and reflections preserving the current board."""
    end = len(board) - 1
    x, y = move
    reflection = np.flip(board, axis=0)
    images = set()
    for transformed, i, j in ((board, x, y), (reflection, end - x, y)):
        for turns in range(4):
            if np.array_equal(np.rot90(transformed, turns), board):
                images.add((i, j))
            i, j = end - j, i
    return images


class SeatClock:
    """Fixed time belongs to each seat, including after an opening color swap."""

    def __init__(self, limits):
        if (not isinstance(limits, (tuple, list)) or len(limits) != 2 or
                any(type(limit) is not int or limit <= 0 for limit in limits)):
            raise ValueError('Time control requires two positive millisecond limits')
        self.initial_ms = tuple(limits)
        self.remaining = list(limits)
        self.active = 0
        self.next_seat = None
        self.paused = False

    def apply(self, action):
        operation = action.get('op')
        fields = action.keys() - {'kind', 'op'}
        if operation == 'elapsed' and fields == {'ms'} and not self.paused:
            elapsed = action['ms']
            if type(elapsed) is int and elapsed > 0 and self.remaining[self.active] > 0:
                self.remaining[self.active] = max(0, self.remaining[self.active] - elapsed)
                return True
        elif operation == 'press' and fields == {'seat'} and not self.paused:
            if type(action['seat']) is int and action['seat'] == self.active and self.next_seat is not None:
                self.active, self.next_seat = self.next_seat, None
                return True
        elif not fields and operation in ('pause', 'resume') and self.paused == (operation == 'resume'):
            self.paused = operation == 'pause'
            return True
        return False


class GomokuEnv:
    def __init__(self, board_size=15, rules=FREESTYLE, *, adjudication=AUTOMATIC, time_limit_ms=None):
        if rules not in (FREESTYLE, RENJU):
            raise ValueError('Unknown rule profile')
        if rules == RENJU and board_size != 15:
            raise ValueError('Renju requires a 15 by 15 board')
        if adjudication not in (AUTOMATIC, MANUAL) or (adjudication == MANUAL and rules != RENJU):
            raise ValueError('Manual adjudication is available for Renju only')
        if time_limit_ms is not None and adjudication != MANUAL:
            raise ValueError('A match clock requires manual Renju adjudication')
        self.board_size = board_size
        self.rules = rules
        self.adjudication = adjudication
        self.match_clock = SeatClock(time_limit_ms) if time_limit_ms is not None else None
        self._reset()

    def _reset(self):
        if self.match_clock is not None:
            self.match_clock = SeatClock(self.match_clock.initial_ms)
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        self.current_player = 1
        self.game_over = False
        self.winner = 0
        self.reason = None
        self.last_move = None
        self.last_error = None
        self.history_log = []
        self.actions = []
        self.phase = 'place'
        self.offered_moves = ()
        self._black_seat = 0
        self._consecutive_passes = 0
        self.draw_offer = None
        self._transient_foul = None
        self._unclaimed_overline = False

    @property
    def opening(self):
        return self.rules == RENJU and len(self.history_log) < 6 and not self.game_over

    @property
    def actor(self):
        if self.game_over:
            return None
        color = -1 if self.phase == 'select' else self.current_player
        return self.seat_for_color(color)

    def seat_for_color(self, player):
        return self._black_seat if player == 1 else 1 - self._black_seat

    @property
    def clock_blocks_play(self):
        clock = self.match_clock
        return clock is not None and (clock.paused or clock.next_seat is not None)

    def _clock_handoff(self, actor):
        if self.match_clock is not None and not self.game_over and self.actor != actor:
            self.match_clock.next_seat = self.actor

    def _empty(self, move):
        x, y = move
        return (0 <= x < self.board_size and 0 <= y < self.board_size and
                self.board[x, y] == 0)

    def can_place(self, x, y):
        move = _move_coordinates((x, y))
        if self.game_over or self.clock_blocks_play or self.phase != 'place' or move is None or not self._empty(move):
            return False
        if self.opening and len(self.history_log) < len(TARAGUCHI_RADII):
            radius = TARAGUCHI_RADII[len(self.history_log)]
            center = self.board_size // 2
            return max(abs(x - center), abs(y - center)) <= radius
        return True

    def _finish(self, winner, reason):
        self.game_over, self.winner, self.reason = True, winner, reason
        self.phase = 'over'
        self.draw_offer = None
        if self.match_clock is not None:
            self.match_clock.paused = True
            self.match_clock.next_seat = None

    def claims_for(self, player):
        """Available on-board victory claims by color in a manual Renju game.

        A five still present on the board can be claimed. A black double-three
        or double-four must be claimed before White replies. An earlier black
        overline remains claimable until a result is declared (RIF 9.7–9.8).
        """
        if self.adjudication != MANUAL or self.game_over or player not in (1, -1):
            return ()
        reasons = []
        clock = self.match_clock
        if clock is not None:
            seat = self.seat_for_color(player)
            if clock.paused or clock.remaining[seat] == 0:
                return ()
            if clock.remaining[1 - seat] == 0:
                reasons.append('timeout')
        if self.opening:
            return tuple(reasons)
        if player == 1 and self._transient_foul is not None:
            # Black made the latest foul after any older exact five. Give
            # White its reply window under 9.7 before accepting an older claim.
            return tuple(reasons)
        stones = np.argwhere(self.board == player)
        if len(stones) >= 5:
            cells = self.board.tolist()
            for x, y in stones.tolist():
                lengths = _line_lengths(cells, x, y, player)
                found = 5 in lengths if player == 1 else max(lengths) >= 5
                if found:
                    reasons.append('five')
                    break
        if player == -1:
            if self._transient_foul is not None:
                reasons.append(self._transient_foul)
            if self._unclaimed_overline and self._transient_foul != 'overline':
                reasons.append('overline')
        return tuple(reasons)

    def _continue_manual(self, player):
        self.draw_offer = None
        if player == -1:
            self._transient_foul = None

    def _manual_placement(self, player, reason):
        self._continue_manual(player)
        if reason == 'overline':
            self._unclaimed_overline = True
        if reason in ('overline', 'double_three', 'double_four'):
            self._transient_foul = reason
        self.current_player *= -1
        if not np.any(self.board == 0):
            if self.claims_for(1) or self.claims_for(-1):
                self.phase = 'claim'
            else:
                self._finish(0, 'board_full')

    def _place(self, move, estimate):
        x, y = move
        player = self.current_player
        winner, reason = move_result(self.board, x, y, player, self.rules)
        self.board[x, y] = player
        self.last_move = move
        self.history_log.append({'player': player, 'move': move, 'win_rate_before_move': estimate})
        self._consecutive_passes = 0
        if self.adjudication == MANUAL:
            self._manual_placement(player, reason)
        elif winner is not None:
            self._finish(winner, reason)
        else:
            self.current_player *= -1

    def step(self, x, y, win_rate_estimation=None):
        """Commit a stone and apply the selected outcome or claim procedure."""
        if not self.can_place(x, y):
            return self._reject('invalid_move')
        estimate = win_rate_estimation
        if estimate is not None:
            if (not isinstance(estimate, Real) or isinstance(estimate, bool) or
                    not 0 <= estimate <= 100):
                return self._reject('invalid_estimate')
            estimate = float(estimate)
        move = int(x), int(y)
        actor = self.actor
        self._place(move, estimate)
        self.actions.append({'kind': 'move', 'move': list(move), 'win_rate_before_move': estimate})
        self.last_error = None
        if self.opening:
            self.phase = 'fifth' if len(self.history_log) == 4 else 'swap'
        self._clock_handoff(actor)
        return True

    def _reject(self, error):
        self.last_error = error
        return False

    def apply_action(self, action):
        """Apply a JSON-compatible replay event against the current game phase."""
        if not isinstance(action, dict) or self.game_over:
            return self._reject('invalid_action')
        kind = action.get('kind')
        if kind == 'clock':
            clock = self.match_clock
            if clock is None or not clock.apply(action):
                return self._reject('invalid_clock_action')
            self.actions.append(dict(action))
            if not any(clock.remaining):
                self._finish(0, 'both_flags')
            self.last_error = None
            return True
        if self.clock_blocks_play and kind in ('move', 'swap', 'offer', 'select', 'pass'):
            return self._reject('clock_blocks_play')
        if kind == 'move':
            move = _move_coordinates(action.get('move'))
            if move is None:
                return self._reject('invalid_move')
            return self.step(*move, win_rate_estimation=action.get('win_rate_before_move'))
        if kind == 'swap':
            return self._swap(action.get('swap'))
        if kind == 'offer':
            return self._offer(action.get('moves'))
        if kind == 'select':
            return self._select(_move_coordinates(action.get('move')))
        if kind == 'pass':
            return self._pass()
        if kind in ('claim', 'resign', 'offer_draw', 'accept_draw'):
            return self._adjudicate_action(kind, action.get('player'), action.get('reason'))
        return self._reject('invalid_action')

    def _adjudicate_action(self, kind, player, reason):
        if (self.adjudication != MANUAL or not isinstance(player, Integral) or
                isinstance(player, bool) or player not in (1, -1)):
            return self._reject('invalid_adjudication')
        player = int(player)
        event = {'kind': kind, 'player': player}
        if kind == 'claim':
            claims = self.claims_for(player)
            if reason is None and len(claims) == 1:
                reason = claims[0]
            if not isinstance(reason, str) or reason not in claims:
                return self._reject('invalid_claim')
            event['reason'] = reason
            self._finish(player, reason)
        elif kind == 'resign':
            self._finish(-player, 'resignation')
        elif kind == 'offer_draw':
            if self.match_clock is not None and (self.match_clock.paused or self.match_clock.next_seat is None):
                return self._reject('invalid_draw_offer')
            prior = next((action['kind'] for action in reversed(self.actions) if action['kind'] != 'clock'), None)
            if self.opening or self.current_player == player or prior not in ('move', 'pass'):
                return self._reject('invalid_draw_offer')
            self.draw_offer = player
        else:
            if self.draw_offer != -player:
                return self._reject('invalid_draw_acceptance')
            self._finish(0, 'agreed_draw')
        self.actions.append(event)
        self.last_error = None
        return True

    def _swap(self, swap):
        if self.phase not in ('swap', 'fifth') or not isinstance(swap, bool):
            return self._reject('invalid_swap')
        actor = self.actor
        if swap:
            self._black_seat = 1 - self._black_seat
        self.phase = 'place'
        self._clock_handoff(actor)
        self.actions.append({'kind': 'swap', 'swap': swap})
        self.last_error = None
        return True

    def _offer(self, proposals):
        if self.phase != 'fifth' or not isinstance(proposals, (tuple, list)) or len(proposals) != 10:
            return self._reject('invalid_offer')
        moves, seen = [], set()
        for proposal in proposals:
            move = _move_coordinates(proposal)
            if move is None or not self._empty(move):
                return self._reject('invalid_offer')
            if move in seen:
                return self._reject('symmetric_offer')
            moves.append(move)
            seen.update(_symmetric_points(self.board, move))
        actor = self.actor
        self.offered_moves = tuple(moves)
        self.phase = 'select'
        self._clock_handoff(actor)
        self.actions.append({'kind': 'offer', 'moves': [list(move) for move in moves]})
        self.last_error = None
        return True

    def _select(self, move):
        if self.phase != 'select' or move not in self.offered_moves:
            return self._reject('invalid_selection')
        actor = self.actor
        self._place(move, None)
        self.offered_moves = ()
        if not self.game_over:
            self.phase = 'place'
        self._clock_handoff(actor)
        self.actions.append({'kind': 'select', 'move': list(move)})
        self.last_error = None
        return True

    def _pass(self):
        if self.rules != RENJU or self.opening:
            return self._reject('invalid_pass')
        actor = self.actor
        if self.adjudication == MANUAL:
            self._continue_manual(self.current_player)
        self.actions.append({'kind': 'pass'})
        self._consecutive_passes += 1
        if self._consecutive_passes == 2:
            reason = 'board_full' if self.phase == 'claim' else 'consecutive_passes'
            self._finish(0, reason)
        else:
            self.current_player *= -1
        self._clock_handoff(actor)
        self.last_error = None
        return True

    def _check_win_numpy(self, x, y, player):
        lengths = _line_lengths(self.board.tolist(), x, y, player)
        return 5 in lengths if self.rules == RENJU and player == 1 else max(lengths) >= 5

    def undo(self, steps=2):
        """Undo permanent moves and later decisions, keeping earlier opening choices."""
        if not self.history_log or steps <= 0:
            return False
        for index in range(len(self.actions) - 1, -1, -1):
            if self.actions[index]['kind'] in ('move', 'select'):
                steps -= 1
                if not steps:
                    return self.undo_actions(len(self.actions) - index)
        return self.undo_actions(len(self.actions))

    def undo_actions(self, steps=1):
        if not self.actions or steps <= 0:
            return False
        kept = self.actions[:-steps]
        self._reset()
        for action in kept:
            self.apply_action(action)
        return True
