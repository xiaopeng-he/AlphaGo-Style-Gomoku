"""Audit archived Ultra games' Taraguchi-10 coverage and seat outcomes without inference."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from records import GameRecord
from selfplay import _hash_file, _opening_sha256
from training_audit import _native_records, sample_training_records, summarize_traces


RULES = 'renju'
ANCHOR_SHA = '9dd4d6e6269f42b1b8efff14195f0a6b0838f4d2d6217828fe57ab97899374d3'


def scoped(path, project):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(project):
        raise ValueError(f'Unexpected source path outside the project: {path}')
    return path


def coordinate(pair):
    x, y = pair
    return f'{ascii_uppercase[x]}{y + 1}'


def seat_map(game):
    return {color: game.seat_for_color(value) for value, color in ((1, 'black'), (-1, 'white'))}


def audit_game(trace):
    record = GameRecord.from_dict(trace['record'])
    game = record.position_at(0)
    opening_actions, six = [], None
    offered_by = None
    for index, action in enumerate(record.actions, 1):
        row = None
        if game.opening:
            row = {'index': index, 'before_stones': len(game.history_log), 'phase': game.phase,
                   'actor_seat': game.actor, 'nominal_stone_color': game.current_player,
                   'before_seat_for_color': seat_map(game), 'kind': action['kind']}
            if action['kind'] == 'offer':
                row['candidates'] = [coordinate(point) for point in action['moves']]
                if (len(set(row['candidates'])) != 10 or game.phase != 'fifth'
                        or game.actor != game.seat_for_color(1)):
                    raise ValueError(f'Unexpected ten-candidate offer in {trace["id"]}')
                offered_by = game.actor
            elif action['kind'] == 'swap':
                row['swap'] = action['swap']
            elif action['kind'] in ('move', 'select'):
                row['point'] = coordinate(action['move'])
                if action['kind'] == 'select':
                    if (offered_by is None or game.actor == offered_by or game.actor != game.seat_for_color(-1)
                            or game.current_player != 1 or tuple(action['move']) not in game.offered_moves):
                        raise ValueError(f'Choice was not an offered Black stone selected by the White seat in {trace["id"]}')
                    row['offered_by_seat'] = offered_by
        placed = len(game.history_log)
        if not game.apply_action(action):
            raise ValueError(f'Cannot replay native event {index} for {trace["id"]}')
        if row is not None:
            row['after_seat_for_color'] = seat_map(game)
            if action['kind'] == 'swap':
                changed = row['before_seat_for_color'] != row['after_seat_for_color']
                if changed != action['swap']:
                    raise ValueError('Recorded swap disagrees with physical seating.')
            if len(game.history_log) != placed:
                row['placement_color'] = game.history_log[-1]['player']
            opening_actions.append(row)
        if placed == 5 and len(game.history_log) == 6:
            six = {'opening_d4': _opening_sha256(game.board), 'seat_for_color': seat_map(game),
                   'side_to_move': game.current_player, 'sixth_played_by_seat': row['actor_seat'],
                   'sixth_coordinate': row['point']}
    winner_seat = game.seat_for_color(game.winner) if game.winner else None
    if (six is None or not game.game_over or trace['winner'] != game.winner or six['seat_for_color'] != seat_map(game)
            or int(record.winner) != game.winner):
        raise ValueError(f'Six-stone or ending seat/winner evidence disagrees for {trace["id"]}')
    return {'game_id': trace['id'], 'source_path': trace['source'], 'source_sha256': trace['source_sha256'],
            'checked_row_labels': trace['recorded_positions'], 'opening_events': opening_actions, **six,
            'terminal_reason': game.reason, 'winner_color': ('black' if game.winner == 1 else 'white' if game.winner == -1 else 'draw'),
            'winning_seat': winner_seat}


def proof_shard(path, expected):
    with np.load(path, allow_pickle=False) as shard:
        spec = json.loads(shard['generation_spec'].item())
        summary = json.loads(shard['generation_summary'].item())
        if spec['model_sha256'] != expected or spec.get('opponent_sha256') or spec['rules'] != RULES:
            raise ValueError(f'Both sides must come from the declared Ultra checkpoint: {path}')
        native = _native_records(shard, shard['game_ids'], path)
        if native is None:
            raise ValueError(f'Native games are missing in {path}')
    return spec, summary, native


def check_legacy_source(project, path):
    selection = json.loads(path.read_text())
    grouped = defaultdict(list)
    for row in selection['games']:
        if row['legacy']:
            grouped[scoped(row['source'], project)].append(row)
    result = []
    for archive, items in sorted(grouped.items()):
        digest = _hash_file(archive)
        if any(row['source_sha256'] != digest for row in items):
            raise ValueError(f'Prior selected replay archive changed: {archive}')
        with np.load(archive, allow_pickle=False) as shard:
            ids = set(shard['game_ids'].tolist())
            spec = json.loads(shard['generation_spec'].item())
            selected = {row['id'] for row in items}
            if not selected.issubset(ids):
                raise ValueError(f'Historical game provenance missing: {archive}')
            result.append({'source': str(archive), 'sha256': digest, 'selected_games': len(selected),
                           'seed': spec['seed'], 'model_sha256': spec['model_sha256'],
                           'opponent_sha256': spec.get('opponent_sha256'),
                           'native_present': 'game_records_utf8' in shard.files,
                           'eligible_for_this_exact_ultra': spec['model_sha256'] == ANCHOR_SHA
                           and spec.get('opponent_sha256') in (None, ANCHOR_SHA)})
    return {'manifest': str(path), 'manifest_sha256': _hash_file(path), 'matched_selection_rows': sum(row['selected_games'] for row in result),
            'sources': result}


def coverage(rows):
    all_events = [event for row in rows for event in row['opening_events']]
    offers = [event for event in all_events if event['kind'] == 'offer']
    selected = [event for event in all_events if event['kind'] == 'select']
    swap_stages = defaultdict(Counter)
    for event in all_events:
        if event['kind'] == 'swap':
            swap_stages[event['before_stones']]['swap' if event['swap'] else 'keep'] += 1
    seat_results = Counter(str(row['winning_seat']) if row['winning_seat'] is not None else 'draw' for row in rows)
    return {'games': len(rows), 'verified_side_to_move_rows': sum(row['checked_row_labels'] for row in rows),
            'six_stone_positions': len(rows), 'six_stone_d4_distinct': len({row['opening_d4'] for row in rows}),
            'offers_considered_after_four_stones': sum(event['phase'] == 'fifth' for event in all_events),
            'ten_candidate_offers': len(offers), 'all_listed_candidates': sum(len(event['candidates']) for event in offers),
            'distinct_offered_coordinates': len({point for event in offers for point in event['candidates']}),
            'confirmed_selections': len(selected), 'swap_decisions_by_stones_already_placed': dict(swap_stages),
            'swaps_yes': sum(row['swap'] for row in all_events if row['kind'] == 'swap'),
            'swaps_no': sum(not row['swap'] for row in all_events if row['kind'] == 'swap'),
            'games_with_any_actual_swap': sum(any(event.get('swap') for event in row['opening_events']) for row in rows),
            'ending_black_seat': dict(Counter(row['seat_for_color']['black'] for row in rows)),
            'wins_by_final_color': dict(Counter(row['winner_color'] for row in rows)), 'wins_by_final_seat': dict(seat_results)}


def inspect_opening_shard(path, expected_model_sha):
    generation, summary, records = proof_shard(path, expected_model_sha)
    traces = sample_training_records([path], None, RULES, 0, n=len(records))
    if {trace['id'] for trace in traces} != set(records) or not all(trace['record_complete'] for trace in traces):
        raise ValueError(f'Some counted games do not have independently verified native traces: {path}')
    ordered = [audit_game(trace) for trace in sorted(traces, key=lambda row: row['id'])]
    metrics = summarize_traces(traces)
    observed = coverage(ordered)
    expected = {'black': summary['black_wins'], 'white': summary['white_wins'], 'draw': summary['draws']}
    if any(observed['wins_by_final_color'].get(color, 0) != count for color, count in expected.items()):
        raise ValueError(f'Shard result totals disagree with its native records: {path}')
    evidence = {'path': str(path), 'sha256': _hash_file(path), 'generation': generation,
                'search_totals': summary['search_totals'], 'coverage': observed,
                'native_summary': {'games': metrics['full_games'], 'flags': metrics['flags'],
                                   'critical_flags': metrics['critical_flags']}}
    return evidence, ordered, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--shard', type=Path, nargs='+', required=True)
    parser.add_argument('--duplicate-check', type=Path)
    parser.add_argument('--historical-selection', type=Path)
    parser.add_argument('--expected-model-sha', default=ANCHOR_SHA)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    rows, sources, ids = [], [], set()
    duplicate = None
    for path in args.shard:
        path = scoped(path, project)
        evidence, ordered, records = inspect_opening_shard(path, args.expected_model_sha)
        if not ids.isdisjoint(records):
            raise ValueError('Duplicate game ID across shards selected for counting.')
        ids.update(records)
        sources.append(evidence)
        rows.extend(ordered)
        if args.duplicate_check:
            if len(args.shard) != 1:
                raise ValueError('Duplicate control compares exactly one named primary shard.')
            secondary = scoped(args.duplicate_check, project)
            secondary_spec, _, secondary_records = proof_shard(secondary, args.expected_model_sha)
            if secondary_records != records or secondary_spec['seed'] != evidence['generation']['seed']:
                raise ValueError('Parallel run does not contain exactly the same native game traces.')
            duplicate = {'path': str(secondary), 'sha256': _hash_file(secondary),
                         'same_native_games': len(records), 'contributed_new_games': 0}
    historical = (check_legacy_source(project, scoped(args.historical_selection, project)) if args.historical_selection else None)
    report = {'schema': 'gomoku-ultra-renju-opening-coverage-v1', 'ultra_model_sha256': args.expected_model_sha,
              'opening_decision_source': 'seeded sample_renju_opening_action, including swap, offer and select',
              'post_six_stone_scope': 'model-guided PUCT plus pre-existing rule tactics',
              'winner_basis': 'replayed final board result and final seat-for-color mapping; shard WDL checked per archived row',
              'sources': sources, 'batch_duplicate_check': duplicate, 'legacy_g1_provenance': historical,
              'total': coverage(rows), 'per_game': rows}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['total'], ensure_ascii=False))


if __name__ == '__main__':
    main()
