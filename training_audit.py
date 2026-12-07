"""Sample immutable training traces and measure how games occupy the board."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from string import ascii_lowercase

import numpy as np

from model import BOARD_SIZE, RULES


OPENING_PLIES = {'freestyle': 5, 'renju': 6}
THRESHOLDS = {
    'min_games': 8,
    'min_moves_per_game': 8,
    'min_recorded_moves_for_identical_game': 3,
    'min_distinct_opening_states': 3,
    'min_game_agreement': 0.80,
    'first_legal_match_rate': 0.90,
    'upper_left_rate': 0.85,
    'near_raster_rate': 0.90,
    'near_raster_max_forward_gap': 2,
    'upper_left_width': 5,
}


def _digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_shards(paths, held_out, rules, step, count):
    """Take one game from each seeded shard before taking a second from any shard."""
    paths = sorted({Path(path) for path in paths})
    seed = np.random.SeedSequence((0x474F4D4F, RULES.index(rules), step))
    rng = np.random.default_rng(seed)
    eligible = []
    selected = []
    sampled_ids = set()
    for index in rng.permutation(len(paths)):
        path = paths[index]
        with np.load(path, allow_pickle=False) as shard:
            if shard['rules'].item() != rules:
                raise ValueError(f'Unexpected rules in training shard {path}')
            ids = sorted(set(shard['game_ids'].tolist()).difference(held_out, sampled_ids))
        if not ids:
            continue
        first, *remaining = rng.permutation(ids).tolist()
        selected.append((path, first))
        sampled_ids.add(first)
        if len(selected) == count:
            return selected
        if remaining:
            eligible.append((path, remaining))

    for path, ids in eligible:
        for game_id in ids:
            if game_id in sampled_ids:
                continue
            selected.append((path, game_id))
            sampled_ids.add(game_id)
            if len(selected) == count:
                return selected
    return selected


def _position_sgf(start, moves, colors, rules, winner, first_player):
    letters = ascii_lowercase[:BOARD_SIZE]
    pieces = {1: 'B', -1: 'W'}
    ru = 'Freestyle' if rules == 'freestyle' else 'Renju:Taraguchi-10'
    result = {1: 'B+', 0: '0', -1: 'W+', None: '?'}[winner]
    parts = [f'(;FF[4]GM[4]SZ[{BOARD_SIZE}]CA[UTF-8]RU[{ru}]RE[{result}]PL[{pieces[first_player]}]',
             'C[Training sample. Initial stones use a setup node. Recorded board transitions only. '
             'The final move and any pre-snapshot opening decisions are unavailable.]']
    for color in (1, -1):
        setup = [f'[{letters[x]}{letters[y]}]' for x, y in np.argwhere(start == color)]
        if setup:
            parts.append(f'A{pieces[color]}' + ''.join(setup))
    parts.extend(f';{pieces[color]}[{letters[x]}{letters[y]}]' for (x, y), color in zip(moves, colors))
    return ''.join(parts) + ')'


def _unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate key in native training game records.')
    return result


def _native_records(shard, game_ids, path):
    fields = {'game_record_schema', 'game_records_utf8'}.intersection(shard.files)
    if not fields:
        return None
    from selfplay import NATIVE_GAME_RECORD_SCHEMA

    summary = json.loads(shard['generation_summary'].item()) if 'generation_summary' in shard else {}
    declared = summary.get('game_record_schema')
    if len(fields) != 2 or declared != NATIVE_GAME_RECORD_SCHEMA:
        raise ValueError(f'Incomplete or unknown native game record schema in {path}.')
    schema, payload = shard['game_record_schema'], shard['game_records_utf8']
    if schema.shape != () or schema.item() != declared or payload.ndim != 1 or payload.dtype != np.uint8:
        raise ValueError(f'Invalid native game record columns in {path}.')
    records = json.loads(payload.tobytes(), object_pairs_hook=_unique_json_object)
    if (not isinstance(records, dict) or records.keys() != set(game_ids.tolist())
            or len(records) != summary.get('games') or len(records) != summary.get('native_records')
            or len(game_ids) != summary.get('positions')):
        raise ValueError(f'Native game record IDs or counts disagree with the training rows in {path}.')
    return records


def _native_trace(data, payload, game_id, path, digest, rules):
    from records import GameRecord

    record = GameRecord.from_dict(payload)
    if record.rules != rules or record.board_size != BOARD_SIZE or record.winner is None:
        raise ValueError(f'Expected a complete {rules} game record for {game_id}.')
    rows = np.flatnonzero(data['game_ids'] == game_id)
    game = record.position_at(0)
    start_board, start_player = game.board.tolist(), game.current_player
    moves, move_colors, first_legal = [], [], []
    consumed = 0
    actions = record.actions
    for action in actions:
        first = None
        if action['kind'] == 'move' and not game.opening:
            if consumed == len(rows):
                raise ValueError(f'Native game {game_id} has more placements than training rows.')
            row = rows[consumed]
            x, y = action['move']
            mask = data['legal_masks'][row]
            if (not np.array_equal(game.board, data['boards'][row]) or game.current_player != data['players'][row]
                    or (game.last_move or (-1, -1)) != tuple(data['last_moves'][row])
                    or data['outcomes'][row] != 1 - record.winner * game.current_player
                    or not mask[x * BOARD_SIZE + y]):
                raise ValueError(f'Native game {game_id} disagrees with training row {row}.')
            first = list(divmod(int(np.flatnonzero(mask)[0]), BOARD_SIZE))
            consumed += 1
        placed = len(game.history_log)
        if not game.apply_action(action):
            raise ValueError(f'Native game {game_id} contains an illegal event.')
        if len(game.history_log) == placed + 1:
            last = game.history_log[-1]
            moves.append(list(last['move']))
            move_colors.append(last['player'])
            first_legal.append(first)
    if consumed != len(rows) or not game.game_over or (game.winner, game.reason) != (record.winner, record.reason):
        raise ValueError(f'Native game {game_id} does not cover all rows through its recorded result.')
    return {
        'id': game_id, 'rules': rules, 'source': str(path), 'source_sha256': digest,
        'source_row_first': int(rows[0]), 'source_row_last': int(rows[-1]), 'recorded_positions': len(rows),
        'start_board': start_board, 'start_player': start_player, 'move_start_ply': 1,
        'moves': moves, 'move_colors': move_colors, 'first_legal_moves': first_legal, 'winner': record.winner,
        'result_source': 'native game record checked against side-to-move training labels',
        'opening_actions_available': True, 'record_complete': True, 'terminal_event_available': True,
        'terminal_move_available': actions[-1]['kind'] in ('move', 'select'), 'terminal_action': actions[-1],
        'reason': record.reason, 'issues': [], 'record': record.to_dict(), 'sgf': record.to_sgf(),
    }


def _game_trace(data, game_id, path, digest, rules):
    rows = np.flatnonzero(data['game_ids'] == game_id)
    boards = data['boards'][rows]
    players = data['players'][rows]
    first_player = int(players[0])
    start = boards[0]
    winners = set(((1 - data['outcomes'][rows].astype(int)) * players).tolist())
    winner = next(iter(winners)) if len(winners) == 1 else None
    moves, colors, first_legal = [], [], []
    issues = []
    if winner is None:
        issues.append('inconsistent_outcome_labels')
    for index, (before, after) in enumerate(zip(boards, boards[1:])):
        change = np.argwhere(before != after)
        if len(change) != 1:
            issues.append('nonconsecutive_board_snapshots')
            break
        x, y = (int(value) for value in change[0])
        point = x * BOARD_SIZE + y
        color = int(players[index])
        if (before[x, y] != 0 or after[x, y] != color or not data['legal_masks'][rows[index], point]
                or tuple(data['last_moves'][rows[index + 1]]) not in ((x, y), (-1, -1))):
            issues.append('inconsistent_board_transition')
            break
        moves.append([x, y])
        colors.append(color)
        first_legal.append(list(divmod(int(np.flatnonzero(data['legal_masks'][rows[index]])[0]), BOARD_SIZE)))

    start_plies = int(np.count_nonzero(start))
    return {
        'id': game_id, 'rules': rules, 'source': str(path), 'source_sha256': digest,
        'source_row_first': int(rows[0]), 'source_row_last': int(rows[-1]), 'recorded_positions': len(rows),
        'start_board': start.tolist(), 'start_player': first_player, 'move_start_ply': start_plies + 1,
        'moves': moves, 'move_colors': colors, 'first_legal_moves': first_legal, 'winner': winner,
        'result_source': 'side-to-move training labels', 'opening_actions_available': start_plies == 0,
        'record_complete': False, 'terminal_event_available': False, 'terminal_move_available': False, 'issues': issues,
        'sgf': _position_sgf(start, moves, colors, rules, winner, first_player),
    }


def sample_training_records(paths, held_out, rules, step, n=16):
    """Read a rotating, deterministic spread of fit games without loading model inputs."""
    if rules not in RULES or step < 0 or n < 1:
        raise ValueError('Expected known rules, a nonnegative audit step and a positive limit.')
    sample = _sample_shards(paths, set(held_out or ()), rules, step, n)
    by_path = defaultdict(list)
    for path, game_id in sample:
        by_path[path].append(game_id)
    traces = {}
    columns = ('game_ids', 'boards', 'players', 'last_moves', 'legal_masks', 'outcomes')
    for path, ids in by_path.items():
        with np.load(path, allow_pickle=False) as shard:
            data = {key: shard[key] for key in columns}
            records = _native_records(shard, data['game_ids'], path)
        digest = _digest(path)
        for game_id in ids:
            traces[game_id] = (_game_trace(data, game_id, path, digest, rules) if records is None
                               else _native_trace(data, records[game_id], game_id, path, digest, rules))
    return [traces[game_id] for _, game_id in sample]


def _symmetries():
    """Dihedral maps on flattened model indices, including the identity."""
    points = np.arange(BOARD_SIZE ** 2).reshape(BOARD_SIZE, BOARD_SIZE)
    return tuple(np.rot90(grid, turns).reshape(-1).argsort()
                 for grid in (points, np.flip(points, axis=1)) for turns in range(4))


SYMMETRIES = _symmetries()


def _exact_positions(board):
    return tuple((int(point), int(board[point])) for point in np.flatnonzero(board))


def _transformed_positions(stones, symmetry):
    return tuple(sorted((int(symmetry[point]), color) for point, color in stones))


def _diversity(keys):
    counts = Counter(keys)
    return {'unique': len(counts), 'largest_group': max(counts.values(), default=0),
            'games_in_repeated_groups': sum(value for value in counts.values() if value > 1)}


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _raster_steps(points):
    gap = THRESHOLDS['near_raster_max_forward_gap']
    return sum(0 < after - before <= gap for before, after in zip(points, points[1:]))


def _opening_side(rows, start_player, all_moves, opening):
    if len(all_moves) > opening:
        return all_moves[opening][1]
    if rows:
        return -rows[-1][1]
    return start_player


def summarize_traces(traces):
    """Report play patterns separately from errors in recorded data."""
    counts = Counter()
    opening_exact, opening_d4, full_exact, full_d4 = [], [], [], []
    routes = defaultdict(dict)
    identical_games = defaultdict(set)
    opening_banks = defaultdict(set)
    opening_ids = defaultdict(set)
    sample_ids, first_legal_games, raster_games = set(), set(), set()
    recorded_issues = set()
    eligible_first_legal, eligible_raster = set(), set()
    black, white = (np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=int) for _ in range(2))
    heatmaps = {1: black, -1: white}
    freestyling_first = Counter()
    for index, trace in enumerate(traces):
        game_id = str(trace.get('id', index))
        sample_ids.add(game_id)
        board = np.array(trace['start_board'], dtype=np.int8).reshape(-1)
        start_player = trace.get('start_player', 1)
        moves = [tuple(move) for move in trace['moves']]
        colors = trace.get('move_colors', [start_player * (-1) ** i for i in range(len(moves))])
        if len(moves) != len(colors):
            raise ValueError(f'Unaligned recorded move colors in audit game {game_id}')
        first_legal = trace.get('first_legal_moves', [None] * len(moves))
        if len(first_legal) != len(moves):
            raise ValueError(f'Unaligned first-legal moves in audit game {game_id}')
        rule = trace.get('rules', 'freestyle')
        start = int(np.count_nonzero(board))
        opening = min(len(moves), max(0, OPENING_PLIES[rule] - start))
        if not start and rule == 'freestyle' and moves:
            freestyling_first[moves[0]] += 1
        counts['moves'] += len(moves)
        complete = trace.get('record_complete', trace.get('terminal_move_available'))
        counts['full_games'] += bool(complete)
        recorded_issues.update(trace.get('issues') or ())
        counts[{1: 'black_wins', 0: 'draws', -1: 'white_wins', None: 'unknown'}[trace.get('winner')]] += 1

        stones = _exact_positions(board)
        placed = [(x * BOARD_SIZE + y, color) for (x, y), color in zip(moves, colors)]
        trajectory = tuple(placed)
        physical_game = (rule, start_player, stones, trajectory)
        full_exact.append(physical_game)
        if (not trace.get('issues') and (len(moves) >= THRESHOLDS['min_recorded_moves_for_identical_game']
                                        or complete and trace.get('winner') in (1, 0, -1))):
            identical_games[physical_game].add(game_id)
        full_d4.append((rule, start_player, min(
            (_transformed_positions(stones, symmetry), tuple((int(symmetry[p]), c) for p, c in trajectory))
            for symmetry in SYMMETRIES)))
        if start + opening >= OPENING_PLIES[rule]:
            opening_stones = tuple(sorted(stones + tuple(placed[:opening])))
            opening_player = _opening_side(placed[:opening], start_player, placed, opening)
            opening_state = (rule, opening_player, opening_stones)
            opening_exact.append(opening_state)
            opening_banks[rule, opening_stones].add(game_id)
            opening_ids[rule].add(game_id)
            opening_d4.append((rule, opening_player, min(_transformed_positions(opening_stones, symmetry)
                                                         for symmetry in SYMMETRIES)))
        else:
            opening_state = None

        tail = moves[opening:]
        for (x, y), color in zip(tail, colors[opening:]):
            heatmaps[color][x, y] += 1
        count = len(tail)
        counts['post_opening_moves'] += count
        left = sum(x < THRESHOLDS['upper_left_width'] and y < THRESHOLDS['upper_left_width'] for x, y in tail)
        counts['upper_left'] += left
        counts['a1'] += tail.count((0, 0))
        counts['edge'] += sum(x in (0, BOARD_SIZE - 1) or y in (0, BOARD_SIZE - 1) for x, y in tail)
        x_steps = _raster_steps([x * BOARD_SIZE + y for x, y in tail])
        y_steps = _raster_steps([y * BOARD_SIZE + x for x, y in tail])
        counts['raster_x'] += x_steps
        counts['raster_y'] += y_steps
        counts['raster_steps'] += max(count - 1, 0)
        expected = [(move, tuple(first)) for move, first in zip(tail, first_legal[opening:]) if first is not None]
        agree = sum(move == first for move, first in expected)
        counts['first_legal_matches'] += agree
        counts['first_legal_available'] += len(expected)
        if count >= THRESHOLDS['min_moves_per_game'] and opening_state is not None and not trace.get('issues'):
            routes[rule, tuple(tail)][game_id] = opening_state
            eligible_raster.add(game_id)
            if left / count >= THRESHOLDS['upper_left_rate'] and max(x_steps, y_steps) / (count - 1) >= THRESHOLDS['near_raster_rate']:
                raster_games.add(game_id)
            if len(expected) >= THRESHOLDS['min_moves_per_game']:
                eligible_first_legal.add(game_id)
                if agree / len(expected) >= THRESHOLDS['first_legal_match_rate']:
                    first_legal_games.add(game_id)

    flags, critical = [], []
    minimum = THRESHOLDS['min_games']
    agreement = THRESHOLDS['min_game_agreement']
    runs = sorted(routes.items(), key=lambda item: (-len(item[1]), item[0]))
    if len(sample_ids) != len(traces):
        critical.append('duplicate_game_ids_in_review')
    if any(len(ids) >= minimum and len(ids) / len(sample_ids) >= agreement for ids in identical_games.values()):
        flags.append('identical_games_within_review')
    if any(len(ids) >= minimum and len(ids) / len(opening_ids[rule]) >= agreement
           for (rule, _), ids in opening_banks.items()):
        flags.append('collapsed_opening_bank')
    if any(len(ids) >= minimum and len(set(ids.values())) >= THRESHOLDS['min_distinct_opening_states']
           for _, ids in runs):
        flags.append('identical_post_opening_routes_across_distinct_starts')
    if (len(eligible_first_legal) >= minimum and len(first_legal_games) / len(eligible_first_legal) >= agreement
            and counts['first_legal_matches'] / counts['first_legal_available'] >= THRESHOLDS['first_legal_match_rate']):
        flags.append('systematic_first_legal_choice')
    if len(eligible_raster) >= minimum and len(raster_games) / len(eligible_raster) >= agreement:
        flags.append('systematic_upper_left_raster')
    if recorded_issues:
        flags.append('inconsistent_recorded_transitions_or_outcomes')
    # A legacy trace with skipped snapshots may be incomplete. Conflicting
    # terminal labels or an impossible recorded placement indicate invalid data.
    if recorded_issues.intersection(('inconsistent_outcome_labels', 'inconsistent_board_transition')):
        critical.append('invalid_recorded_transitions_or_outcomes')
    if runs and len(runs[0][1]) > 1:
        flags.append('repeated_post_opening_routes')
    left_rate = _fraction(counts['upper_left'], counts['post_opening_moves'])
    if len(sample_ids) >= minimum and left_rate is not None and left_rate >= THRESHOLDS['upper_left_rate']:
        flags.append('upper_left_concentration')

    return {
        'games': len(traces), 'unique_game_ids': len(sample_ids), 'moves': counts['moves'],
        'full_games': counts['full_games'], 'post_opening_moves': counts['post_opening_moves'],
        'wdl': {key: counts[key] for key in ('black_wins', 'draws', 'white_wins', 'unknown')},
        'opening': {'opening_plies': OPENING_PLIES, 'observed': len(opening_exact),
                    'exact': _diversity(opening_exact), 'd4': _diversity(opening_d4),
                    'empty_freestyle_first_choices': [{'move': list(move), 'games': count}
                                                      for move, count in freestyling_first.most_common()]},
        'trajectories': {'exact': _diversity(full_exact), 'd4': _diversity(full_d4),
                         'frequent_post_opening_routes': [
                             {'rules': rule, 'moves': [list(move) for move in route], 'games': len(ids),
                              'distinct_opening_states': len(set(ids.values()))}
                             for (rule, route), ids in runs[:3] if len(ids) > 1]},
        'spatial': {'upper_left_rate': left_rate, 'a1_rate': _fraction(counts['a1'], counts['post_opening_moves']),
                    'edge_rate': _fraction(counts['edge'], counts['post_opening_moves']),
                    'near_x_major_raster_rate': _fraction(counts['raster_x'], counts['raster_steps']),
                    'near_y_major_raster_rate': _fraction(counts['raster_y'], counts['raster_steps']),
                    'near_raster_steps': counts['raster_steps'],
                    'first_legal_positions': counts['first_legal_available'],
                    'first_legal_match_rate': _fraction(counts['first_legal_matches'], counts['first_legal_available']),
                    'first_legal_matching_games': len(first_legal_games), 'first_legal_eligible_games': len(eligible_first_legal),
                    'upper_left_raster_matching_games': len(raster_games), 'raster_eligible_games': len(eligible_raster)},
        'move_heatmap': {'axes': ['x', 'y'], 'scope': 'post-opening placements', 'black': black.tolist(),
                         'white': white.tolist(), 'total': (black + white).tolist()},
        'thresholds': THRESHOLDS, 'flags': flags, 'critical_flags': critical,
    }
