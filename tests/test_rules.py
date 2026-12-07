import json
import unittest

import numpy as np

import env as rules


def position(black=(), white=()):
    board = np.zeros((15, 15), dtype=np.int8)
    for color, moves in ((1, black), (-1, white)):
        for move in moves:
            board[move] = color
    return board


class RenjuResultTests(unittest.TestCase):
    def test_exact_five_beats_a_crossing_black_overline(self):
        cross = position([(7, y) for y in (3, 4, 5, 6)] +
                         [(x, 7) for x in (4, 5, 6, 8, 9)])
        before = cross.copy()
        self.assertEqual(rules.move_result(cross, 7, 7, 1, rules.RENJU), (1, 'five'))
        self.assertIsNone(rules.renju_forbidden(cross, 7, 7))
        np.testing.assert_array_equal(cross, before)

    def test_black_only_loses_for_overline_under_renju(self):
        stones = [(7, y) for y in (3, 4, 5, 6, 8)]
        board = position(stones)
        self.assertEqual(rules.move_result(board, 7, 7, 1), (1, 'five'))
        self.assertEqual(rules.move_result(board, 7, 7, 1, rules.RENJU), (-1, 'overline'))
        self.assertEqual(rules.move_result(-board, 7, 7, -1, rules.RENJU), (-1, 'five'))

    def test_same_axis_double_four_and_one_open_four(self):
        same_axis = position([(7, y) for y in (3, 4, 5, 9, 10, 11)])
        self.assertEqual(rules.renju_forbidden(same_axis, 7, 7), 'double_four')
        open_four = position([(7, y) for y in (5, 6, 8)])
        self.assertIsNone(rules.renju_forbidden(open_four, 7, 7))

    def test_double_three_and_fours_that_can_only_extend_to_overlines(self):
        cross = [(7, 6), (7, 8), (6, 7), (8, 7)]
        self.assertEqual(rules.renju_forbidden(position(cross), 7, 7), 'double_three')
        blocked = position(cross + [(7, 3), (7, 11)])
        self.assertIsNone(rules.renju_forbidden(blocked, 7, 7))

    def test_false_three_can_only_extend_to_forbidden_double_four(self):
        cross = [(7, 6), (7, 8), (6, 7), (8, 7)]
        other_fours = [(4, y) for y in (5, 9)] + [(5, y) for y in (5, 9)] + [(6, y) for y in (5, 9)]
        self.assertIsNone(rules.renju_forbidden(position(cross + other_fours), 7, 7))

    def test_false_three_requires_recursive_double_three_check(self):
        cross = [(7, 6), (7, 8), (6, 7), (8, 7)]
        # H6 and H10 each create a vertical three and a diagonal three.
        # Both extensions are forbidden by double-three, making the central
        # horizontal pattern a false three despite both straight-four shapes.
        forks = [(6, 5), (8, 5), (6, 4), (8, 6), (6, 9), (8, 9), (6, 10), (8, 8)]
        board = position(cross + forks)
        board[7, 7] = 1
        self.assertEqual(rules.renju_forbidden(board, 7, 5), 'double_three')
        self.assertEqual(rules.renju_forbidden(board, 7, 9), 'double_three')
        board[7, 7] = 0
        self.assertIsNone(rules.renju_forbidden(board, 7, 7))


class TaraguchiTests(unittest.TestCase):
    def setUp(self):
        self.game = rules.GomokuEnv(rules='renju')

    def decide(self, swap=False):
        self.assertTrue(self.game.apply_action({'kind': 'swap', 'swap': swap}))

    def go_to_fifth(self, symmetric=False, swap_after_first=False):
        for index, move in enumerate(((7, 7), (7, 8), ((7, 6) if symmetric else (8, 9)))):
            self.assertTrue(self.game.step(*move))
            self.decide(swap_after_first and index == 0)
        fourth = (7, 9) if symmetric else (10, 10)
        self.assertTrue(self.game.step(*fourth))
        self.assertEqual(self.game.phase, 'fifth')

    def finish_single_fifth(self):
        self.go_to_fifth()
        self.decide()
        self.assertTrue(self.game.step(3, 3))
        self.decide()
        self.assertTrue(self.game.step(14, 14))

    def test_initial_white_decides_after_odd_moves_when_colors_are_kept(self):
        moves = ((7, 7), (7, 8), (8, 9), (10, 10), (3, 3))
        for ply, (move, phase, chooser) in enumerate(zip(
                moves, ('swap', 'swap', 'swap', 'fifth', 'swap'), (1, 0, 1, 0, 1)), 1):
            with self.subTest(ply=ply):
                self.assertEqual(self.game.actor, 1 - chooser)
                self.assertTrue(self.game.step(*move))
                self.assertEqual((self.game.phase, self.game.actor), (phase, chooser))
                self.decide(False)
                self.assertEqual((self.game.phase, self.game.actor), ('place', chooser))
                self.assertEqual((self.game.seat_for_color(1), self.game.seat_for_color(-1)), (0, 1))
        self.assertTrue(self.game.step(14, 14))
        self.assertEqual((self.game.opening, self.game.phase, self.game.actor), (False, 'place', 0))

    def test_each_swap_transfers_the_next_placement_to_the_other_seat(self):
        moves = ((7, 7), (7, 8), (8, 9), (10, 10), (3, 3))
        for ply, move in enumerate(moves, 1):
            with self.subTest(ply=ply):
                self.assertEqual(self.game.actor, 0)
                self.assertTrue(self.game.step(*move))
                self.assertEqual((self.game.phase, self.game.actor), ('fifth' if ply == 4 else 'swap', 1))
                next_color = -1 if ply % 2 else 1
                self.decide(True)
                self.assertEqual((self.game.phase, self.game.actor, self.game.current_player),
                                 ('place', 0, next_color))
                self.assertEqual((self.game.seat_for_color(1), self.game.seat_for_color(-1)),
                                 (ply % 2, 1 - ply % 2))
        self.assertTrue(self.game.step(14, 14))
        self.assertEqual((self.game.opening, self.game.phase, self.game.actor), (False, 'place', 1))

    def test_opening_bounds_and_actor_identity_across_swaps(self):
        self.assertFalse(self.game.step(7, 8))
        self.assertEqual(self.game.actor, 0)
        self.assertTrue(self.game.step(7, 7, 55.4))
        self.assertEqual((self.game.phase, self.game.actor, self.game.current_player), ('swap', 1, -1))
        self.assertFalse(self.game.step(7, 8))
        self.decide(True)
        self.assertEqual((self.game.phase, self.game.actor, self.game.current_player), ('place', 0, -1))
        self.assertFalse(self.game.step(7, 9))
        self.assertTrue(self.game.step(7, 8))
        self.decide(True)
        self.assertEqual((self.game.actor, self.game.seat_for_color(1)), (0, 0))
        self.assertFalse(self.game.step(7, 10))
        self.assertTrue(self.game.step(9, 9))
        self.decide()
        self.assertFalse(self.game.step(11, 11))
        self.assertTrue(self.game.step(10, 10))
        self.decide(True)
        self.assertEqual(self.game.actor, 1)
        self.assertFalse(self.game.step(12, 12))
        self.assertTrue(self.game.step(11, 11))
        self.decide(True)
        self.assertEqual(self.game.actor, 1)
        self.assertTrue(self.game.step(0, 0))
        self.assertEqual((self.game.phase, self.game.actor, self.game.current_player), ('place', 0, 1))

    def test_ten_nonsymmetric_offers_commit_one_stone_without_an_intermediate_swap(self):
        self.go_to_fifth(symmetric=True, swap_after_first=True)
        self.assertEqual((self.game.actor, self.game.seat_for_color(1)), (1, 1))
        symmetric = [[0, 0], [14, 0]] + [[0, y] for y in range(1, 9)]
        self.assertFalse(self.game.apply_action({'kind': 'offer', 'moves': symmetric}))
        offer_start = len(self.game.actions)
        valid = [[0, y] for y in range(10)]
        self.assertTrue(self.game.apply_action({'kind': 'offer', 'moves': valid}))
        self.assertEqual((self.game.phase, self.game.actor, self.game.current_player), ('select', 0, 1))
        self.assertEqual(np.count_nonzero(self.game.board), 4)
        self.assertFalse(self.game.apply_action({'kind': 'swap', 'swap': True}))
        self.assertFalse(self.game.apply_action({'kind': 'select', 'move': [1, 0]}))
        self.assertTrue(self.game.apply_action({'kind': 'select', 'move': [0, 1]}))
        self.assertEqual((self.game.phase, self.game.actor, self.game.current_player), ('place', 0, -1))
        self.assertFalse(self.game.apply_action({'kind': 'swap', 'swap': True}))
        self.assertTrue(self.game.step(14, 14))
        self.assertFalse(self.game.apply_action({'kind': 'swap', 'swap': True}))
        self.assertEqual((self.game.opening, self.game.phase, self.game.actor), (False, 'place', 1))
        self.assertEqual([event['kind'] for event in self.game.actions[offer_start:]], ['offer', 'select', 'move'])
        self.assertEqual(self.game.board[0, 0], 0)
        self.assertEqual(self.game.board[0, 1], 1)
        self.assertEqual(len(self.game.history_log), 6)
        self.assertEqual(self.game.history_log[4]['move'], (0, 1))

    def test_action_replay_and_undo_restore_opening_decisions(self):
        self.finish_single_fifth()
        record = json.loads(json.dumps(self.game.actions))
        replay = rules.GomokuEnv(rules=rules.RENJU)
        for event in record:
            self.assertTrue(replay.apply_action(event))
        self.assertEqual(replay.actions, self.game.actions)
        np.testing.assert_array_equal(replay.board, self.game.board)
        self.assertEqual((replay.phase, replay.actor), (self.game.phase, self.game.actor))
        self.assertTrue(replay.undo(2))
        self.assertEqual(len(replay.history_log), 4)
        self.assertEqual((replay.phase, replay.actor), ('place', 0))
        self.assertTrue(replay.undo_actions())
        self.assertEqual((replay.phase, replay.actor), ('fifth', 0))

    def test_two_consecutive_passes_draw_after_opening(self):
        self.assertFalse(self.game.apply_action({'kind': 'pass'}))
        self.finish_single_fifth()
        self.assertTrue(self.game.apply_action({'kind': 'pass'}))
        self.assertEqual(self.game.actor, 1)
        self.assertTrue(self.game.apply_action({'kind': 'pass'}))
        self.assertEqual((self.game.phase, self.game.actor, self.game.winner, self.game.reason),
                         ('over', None, 0, 'consecutive_passes'))
        self.assertTrue(self.game.undo_actions())
        self.assertFalse(self.game.game_over)
        self.assertEqual(self.game.actor, 1)

    def test_made_forbidden_move_is_recorded_as_white_win(self):
        self.finish_single_fifth()
        for cell in [(6, 7), (8, 7), (7, 6), (7, 8)]:
            self.game.board[cell] = 1
        self.game.board[7, 7] = 0
        self.assertTrue(self.game.step(7, 7))
        self.assertEqual((self.game.phase, self.game.winner, self.game.reason), ('over', -1, 'double_three'))
        self.assertEqual(self.game.last_move, (7, 7))
        self.assertEqual(self.game.history_log[-1]['player'], 1)

    def test_malformed_actions_do_not_mutate_board_or_history(self):
        for action in (None, {'kind': 'move', 'move': [7, True]},
                       {'kind': 'move', 'move': [7, 7], 'win_rate_before_move': float('nan')},
                       {'kind': 'swap', 'swap': 1}, {'kind': 'offer', 'moves': 'bad'}):
            self.assertFalse(self.game.apply_action(action))
        self.assertEqual(self.game.actions, [])
        self.assertFalse(self.game.board.any())


class ManualAdjudicationTests(unittest.TestCase):
    def game(self):
        game = rules.GomokuEnv(rules=rules.RENJU, adjudication='manual')
        for index, point in enumerate(((7, 7), (7, 8), (8, 9), (10, 10), (3, 3), (14, 14))):
            if index:
                self.assertTrue(game.apply_action({'kind': 'swap', 'swap': False}))
            self.assertTrue(game.step(*point))
        return game

    def place_black_five(self, game):
        for x, white in enumerate(((14, 0), (12, 2), (13, 4), (11, 6))):
            self.assertTrue(game.step(0, x))
            self.assertTrue(game.step(*white))
        self.assertTrue(game.step(0, 4))

    def add_double_three(self, game):
        for cell in ((3, 8), (3, 10), (2, 9), (4, 9)):
            game.board[cell] = 1
        self.assertTrue(game.step(3, 9))

    def test_black_five_requires_claim_and_replay_restores_outcome(self):
        game = self.game()
        self.place_black_five(game)
        self.assertFalse(game.game_over)
        self.assertEqual(game.claims_for(1), ('five',))
        self.assertFalse(game.apply_action({'kind': 'claim', 'player': -1}))
        self.assertTrue(game.step(13, 8))  # White plays before Black notices the existing five.
        self.assertTrue(game.apply_action({'kind': 'claim', 'player': 1}))
        self.assertEqual((game.winner, game.reason), (1, 'five'))
        replay = rules.GomokuEnv(rules=rules.RENJU, adjudication=game.adjudication)
        for event in game.actions:
            self.assertTrue(replay.apply_action(event))
        self.assertEqual((replay.winner, replay.reason), (1, 'five'))
        self.assertTrue(replay.undo_actions())
        self.assertEqual(replay.claims_for(1), ('five',))

    def test_white_must_claim_double_three_before_continuing(self):
        game = self.game()
        self.add_double_three(game)
        self.assertEqual(game.claims_for(-1), ('double_three',))
        self.assertFalse(game.step(3, 9))
        self.assertEqual(game.claims_for(-1), ('double_three',))
        self.assertTrue(game.step(14, 0))
        self.assertEqual(game.claims_for(-1), ())
        self.assertFalse(game.apply_action({'kind': 'claim', 'player': -1, 'reason': 'double_three'}))

    def test_white_can_claim_later_foul_despite_unclaimed_black_five(self):
        game = self.game()
        self.place_black_five(game)
        self.assertTrue(game.step(13, 8))
        self.add_double_three(game)
        self.assertEqual(game.claims_for(1), ())
        self.assertFalse(game.apply_action({'kind': 'claim', 'player': 1, 'reason': 'five'}))
        self.assertTrue(game.apply_action({'kind': 'claim', 'player': -1, 'reason': 'double_three'}))
        self.assertEqual((game.winner, game.reason), (-1, 'double_three'))

    def test_visible_five_can_be_claimed_after_white_waives_fresh_double_three(self):
        game = self.game()
        self.place_black_five(game)
        self.assertTrue(game.step(13, 8))
        self.add_double_three(game)
        self.assertTrue(game.step(14, 6))
        self.assertEqual(game.claims_for(-1), ())
        self.assertTrue(game.apply_action({'kind': 'claim', 'player': 1, 'reason': 'five'}))
        self.assertEqual((game.winner, game.reason), (1, 'five'))

    def test_overline_claim_survives_a_white_move(self):
        game = self.game()
        self.place_black_five(game)
        self.assertTrue(game.step(13, 8))
        self.assertTrue(game.step(0, 5))  # Black extends the previously missed exact five.
        self.assertEqual(game.claims_for(1), ())
        self.assertTrue(game.step(13, 10))
        self.assertEqual(game.claims_for(-1), ('overline',))
        self.assertTrue(game.apply_action({'kind': 'claim', 'player': -1, 'reason': 'overline'}))
        self.assertEqual((game.winner, game.reason), (-1, 'overline'))

    def test_draw_offer_must_follow_movers_action_and_expires_on_reply(self):
        game = self.game()
        self.assertFalse(game.apply_action({'kind': 'offer_draw', 'player': 1}))
        self.assertTrue(game.apply_action({'kind': 'offer_draw', 'player': -1}))
        self.assertEqual(game.draw_offer, -1)
        self.assertFalse(game.apply_action({'kind': 'accept_draw', 'player': -1}))
        self.assertTrue(game.step(14, 0))
        self.assertIsNone(game.draw_offer)
        self.assertFalse(game.apply_action({'kind': 'accept_draw', 'player': 1}))
        self.assertTrue(game.apply_action({'kind': 'offer_draw', 'player': 1}))
        self.assertTrue(game.apply_action({'kind': 'accept_draw', 'player': -1}))
        self.assertEqual((game.winner, game.reason), (0, 'agreed_draw'))

    def test_resignation_ends_game_even_with_pending_five(self):
        game = self.game()
        self.place_black_five(game)
        self.assertTrue(game.apply_action({'kind': 'resign', 'player': 1}))
        self.assertEqual((game.winner, game.reason), (-1, 'resignation'))

    def test_full_board_with_claimable_final_five_waits_for_claim_or_passes(self):
        game = self.game()
        x, y = np.indices((15, 15))
        game.board[:] = np.where((2 * x + y) % 4 < 2, 1, -1)
        game.board[0, 2:9] = (-1, 1, 1, 1, 1, 0, -1)
        self.assertTrue(game.step(0, 7))
        self.assertEqual(game.phase, 'claim')
        self.assertEqual(game.claims_for(1), ('five',))
        self.assertTrue(game.apply_action({'kind': 'pass'}))
        self.assertTrue(game.apply_action({'kind': 'pass'}))
        self.assertEqual((game.winner, game.reason), (0, 'board_full'))


class TimedRenjuTests(unittest.TestCase):
    def clock(self, game, operation, **fields):
        return game.apply_action({'kind': 'clock', 'op': operation, **fields})

    def game(self, limits=(1500, 900)):
        return rules.GomokuEnv(rules=rules.RENJU, adjudication='manual', time_limit_ms=limits)

    def press(self, game):
        self.assertTrue(self.clock(game, 'press', seat=game.match_clock.active))

    def test_press_and_swap_move_time_between_physical_seats(self):
        game = self.game()
        self.assertTrue(game.step(7, 7))
        self.assertEqual((game.actor, game.match_clock.active), (1, 0))
        self.assertFalse(game.apply_action({'kind': 'swap', 'swap': True}))
        self.assertFalse(self.clock(game, 'press', seat=1))
        self.assertTrue(self.clock(game, 'elapsed', ms=400))
        self.press(game)
        self.assertTrue(game.apply_action({'kind': 'swap', 'swap': True}))
        self.assertEqual((game.current_player, game.actor, game.match_clock.active), (-1, 0, 1))
        self.assertTrue(self.clock(game, 'elapsed', ms=100))
        self.press(game)
        self.assertEqual(game.match_clock.remaining, [1100, 800])
        self.assertTrue(game.step(7, 8))

    def test_fifth_selection_and_sixth_placement_share_one_white_clock(self):
        game = self.game()
        for point in ((7, 7), (7, 8), (7, 6), (7, 9)):
            self.assertTrue(game.step(*point))
            self.press(game)
            if game.phase == 'swap':
                self.assertTrue(game.apply_action({'kind': 'swap', 'swap': False}))
        self.assertTrue(game.apply_action({'kind': 'offer', 'moves': [[0, y] for y in range(10)]}))
        self.press(game)
        self.assertEqual(game.match_clock.active, 1)
        self.assertTrue(self.clock(game, 'elapsed', ms=300))
        self.assertTrue(game.apply_action({'kind': 'select', 'move': [0, 3]}))
        self.assertIsNone(game.match_clock.next_seat)
        self.assertTrue(self.clock(game, 'elapsed', ms=150))
        self.assertTrue(game.step(14, 14))
        self.assertEqual(game.match_clock.remaining, [1500, 450])
        self.assertEqual((game.match_clock.active, game.match_clock.next_seat), (1, 0))

    def test_pause_and_timeout_claim_require_one_live_clock(self):
        game = self.game((100, 200))
        self.assertTrue(self.clock(game, 'elapsed', ms=80))
        self.assertTrue(self.clock(game, 'pause'))
        self.assertFalse(self.clock(game, 'elapsed', ms=20))
        self.assertFalse(game.step(7, 7))
        self.assertEqual(game.match_clock.remaining, [20, 200])
        self.assertTrue(self.clock(game, 'resume'))
        self.assertFalse(game.apply_action({'kind': 'claim', 'player': -1, 'reason': 'timeout'}))
        self.assertTrue(self.clock(game, 'elapsed', ms=20))
        self.assertFalse(game.game_over)
        self.assertEqual(game.claims_for(-1), ('timeout',))
        self.assertTrue(game.apply_action({'kind': 'claim', 'player': -1, 'reason': 'timeout'}))
        self.assertEqual((game.winner, game.reason), (-1, 'timeout'))

    def test_unclaimed_first_flag_can_be_followed_by_two_flag_draw(self):
        game = self.game((100, 200))
        self.assertTrue(self.clock(game, 'elapsed', ms=100))
        self.assertTrue(game.step(7, 7))
        self.press(game)
        self.assertTrue(self.clock(game, 'elapsed', ms=200))
        self.assertEqual((game.game_over, game.winner, game.reason), (True, 0, 'both_flags'))

    def test_draw_offer_goes_between_move_and_press(self):
        game = self.game()
        for point in ((7, 7), (7, 8), (7, 6), (7, 9), (7, 5), (8, 8)):
            self.assertTrue(game.step(*point))
            self.press(game)
            if game.phase in ('swap', 'fifth'):
                self.assertTrue(game.apply_action({'kind': 'swap', 'swap': False}))
        self.assertTrue(game.step(6, 6))
        self.assertTrue(self.clock(game, 'elapsed', ms=25))
        offer = {'kind': 'offer_draw', 'player': 1}
        self.assertTrue(game.apply_action(offer))
        self.assertFalse(game.apply_action(offer))
        self.press(game)
        self.assertFalse(game.apply_action(offer))
        self.assertTrue(game.apply_action({'kind': 'accept_draw', 'player': -1}))
        self.assertTrue(game.match_clock.paused)
        self.assertEqual((game.winner, game.reason), (0, 'agreed_draw'))
