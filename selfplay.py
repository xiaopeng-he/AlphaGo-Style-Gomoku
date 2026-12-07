"""Generate reproducible seeds and bounded shards for policy/WDL training."""
import argparse
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import tempfile
import threading
import time

import numpy as np

from engine import center_opening_policy, get_alphago_analysis_live, get_neural_analysis, sample_renju_opening_action
from engine import legal_move_mask as legal_mask
from env import FREESTYLE, RENJU, GomokuEnv
from model import BOARD_SIZE, POLICY_SIZE, RULES, OnnxModel


NATIVE_GAME_RECORD_SCHEMA = 'gobang-selfplay-records-v1'


@dataclass(frozen=True)
class SearchSettings:
    rules: str
    depth: int = 2
    seconds: float = 0.10
    model: str = None
    opening_random_plies: int = 4
    offer_rate: float = 0.15
    explore_plies: int = 10
    search: str = 'classical'
    simulations: int = 128
    batch_size: int = 8
    provider: str = 'cpu'
    root_noise_fraction: float = 0.0
    root_noise_alpha: float = 0.15
    precision: str = 'fp32'

    def __post_init__(self):
        if self.rules not in RULES or self.depth < 1 or not math.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError('Expected supported rules, positive depth and a nonnegative finite time budget.')
        if not 0 <= self.offer_rate <= 1 or not 0 <= self.opening_random_plies <= 5 or self.explore_plies < 0:
            raise ValueError('Expected offer rate in 0..1, random opening plies in 0..5 and nonnegative exploration.')
        if self.search not in ('classical', 'puct') or self.provider not in ('cpu', 'cuda'):
            raise ValueError('Expected classical or puct search and a cpu or cuda inference provider.')
        if self.precision not in ('fp32', 'bf16') or (self.precision == 'bf16' and self.provider != 'cuda'):
            raise ValueError('Expected fp32 or native CUDA bf16 inference precision.')
        if self.simulations < 1 or self.batch_size < 1:
            raise ValueError('Expected positive simulations and batch size for PUCT.')
        if not 0 <= self.root_noise_fraction <= 1 or not math.isfinite(self.root_noise_alpha) or self.root_noise_alpha <= 0:
            raise ValueError('Expected PUCT root noise fraction in 0..1 and a positive finite alpha.')


def _play_action(game, action):
    if not game.apply_action(action):
        raise RuntimeError(f'Self-play proposed an invalid {action["kind"]} action: {game.last_error}.')


def play_renju_opening(game, rng, offer_rate):
    """Sample a legal full Taraguchi-10 event sequence before regular play."""
    while game.opening:
        _play_action(game, sample_renju_opening_action(game, rng, offer_rate))


def _teacher_policy(game, mask, settings, model, rng, telemetry=None, *, collect_targets=False):
    began = time.perf_counter()
    if settings.search == 'puct' and model is not None:
        stats = {}
        rows = get_neural_analysis(game.board, game.current_player, model, rules=game.rules,
                                   last_move=game.last_move, time_limit=settings.seconds or None,
                                   simulations=settings.simulations, batch_size=settings.batch_size,
                                   root_rng=rng, root_noise_fraction=settings.root_noise_fraction,
                                   root_noise_alpha=settings.root_noise_alpha, stats=stats)
        policy = stats['policy']
        if not policy.any() or np.any(policy[~mask]):
            raise RuntimeError('Search returned no usable legal placement policy for a nonterminal position.')
        if telemetry is not None:
            terminal_tactic = rows[0]['source'] == 'rule_tactic'
            telemetry['neural_positions'] += 1
            telemetry['rule_tactics'] += terminal_tactic
            telemetry['completed_simulations'] += stats['completed_simulations']
            telemetry['simulations_skipped_without_tactic'] += not terminal_tactic and not stats['completed_simulations']
            telemetry['forward_calls'] += stats['forward_calls']
            telemetry['predicted_positions'] += stats['predicted_positions']
            telemetry['depth_sum'] += stats['depth']
            telemetry['search_seconds'] += time.perf_counter() - began
        return policy

    neural = None
    if model is not None:
        neural, _ = model.predict(game.board, game.current_player, mask, game.last_move)
    budget = max(0.0, settings.seconds - (time.perf_counter() - began)) if settings.seconds else None
    stats = {}
    results = get_alphago_analysis_live(
        game.board, settings.depth, game.current_player, time_limit=budget,
        use_cache=False, rules=game.rules, policy=neural, stats=stats, full_root_scores=collect_targets,
    )
    if telemetry is not None:
        telemetry['classical_positions'] += 1
        telemetry['forward_calls'] += int(model is not None)
        telemetry['predicted_positions'] += int(model is not None)
        telemetry['depth_sum'] += stats['depth']
        if collect_targets:
            telemetry['static_only_positions'] += int(stats['depth'] == 0)
        telemetry['search_seconds'] += time.perf_counter() - began
    candidates, scores = [], []
    for result in results:
        if collect_targets and result['bound'] != 'exact':
            raise RuntimeError('A classical training target contains a bound instead of a full root score.')
        x, y = result['move']
        point = x * BOARD_SIZE + y
        if mask[point]:
            candidates.append(point)
            scores.append(result['score'])
    if not candidates:
        raise RuntimeError('The teacher returned no legal move for a nonterminal position.')
    policy = np.zeros(POLICY_SIZE, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    weights = np.exp((scores - scores.max()) / 5000.0)
    policy[candidates] = weights / weights.sum()
    return policy


def _game_rng(settings, seed, index):
    return np.random.default_rng(np.random.SeedSequence((seed, index, RULES.index(settings.rules))))


def _position_row(game, mask, policy):
    return (game.board.copy(), game.current_player, game.last_move or (-1, -1), mask, policy.astype(np.float32))


def _starting_game(settings, rng, collect=False):
    game = GomokuEnv(rules=settings.rules)
    rows = []
    if game.rules == RENJU:
        play_renju_opening(game, rng, settings.offer_rate)
    else:
        for _ in range(settings.opening_random_plies):
            mask = legal_mask(game.board, game.current_player, game.rules)
            policy = center_opening_policy(mask, BOARD_SIZE)
            if collect:
                rows.append(_position_row(game, mask, policy))
            point = int(rng.choice(POLICY_SIZE, p=policy))
            _play_action(game, {'kind': 'move', 'move': divmod(point, BOARD_SIZE)})
    return game, rows


def greedy_probe_games(rules, seed, count, choose_moves):
    """Play repeatable, complete games with the live network making every post-opening move."""
    from records import GameRecord

    settings = SearchSettings(rules, opening_random_plies=5, offer_rate=0.25)
    games, traces = [], []
    for index in range(count):
        rng = _game_rng(settings, seed, index)
        # Also watch the network's unassisted first choice on an empty freestyle board.
        game = (GomokuEnv(rules=rules) if rules == FREESTYLE and index == 0
                else _starting_game(settings, rng)[0])
        games.append(game)
        traces.append({'id': f'probe-{seed}-{index}', 'rules': rules,
                       'start_board': game.board.tolist(), 'moves': [], 'source': 'live-greedy-policy',
                       'start_player': game.current_player, 'move_colors': [], 'first_legal_moves': [],
                       'move_start_ply': len(game.history_log) + 1, 'terminal_move_available': True})
    while any(not game.game_over for game in games):
        active, masks = [], []
        for i, game in enumerate(games):
            if game.game_over:
                continue
            mask = legal_mask(game.board, game.current_player, rules)
            if mask.any():
                active.append(i)
                masks.append(mask)
            else:
                _play_action(game, {'kind': 'pass'})
        if not active:
            continue
        points = choose_moves(np.stack([games[i].board for i in active]),
                              np.array([games[i].current_player for i in active]), np.stack(masks),
                              np.array([games[i].last_move or (-1, -1) for i in active]))
        if len(points) != len(active):
            raise ValueError('One audit move per active game is required.')
        for i, mask, point in zip(active, masks, points):
            point = int(point)
            if not 0 <= point < POLICY_SIZE or not mask[point]:
                raise ValueError('The audit policy returned an illegal placement.')
            xy = divmod(point, BOARD_SIZE)
            traces[i]['move_colors'].append(games[i].current_player)
            traces[i]['first_legal_moves'].append(list(divmod(int(np.flatnonzero(mask)[0]), BOARD_SIZE)))
            _play_action(games[i], {'kind': 'move', 'move': xy})
            traces[i]['moves'].append(list(xy))
    for trace, game in zip(traces, games):
        record = GameRecord.from_env(game)
        trace.update(winner=game.winner, reason=game.reason, record=record.to_dict(), sgf=record.to_sgf())
    return traces


def _play_game(settings, seed, index, models, *, collect=True, side_settings=None):
    rng = _game_rng(settings, seed, index)
    game, rows = _starting_game(settings, rng, collect)
    telemetry = dict(neural_positions=0, rule_tactics=0, completed_simulations=0,
                     simulations_skipped_without_tactic=0, classical_positions=0, forward_calls=0,
                     predicted_positions=0, depth_sum=0, static_only_positions=0, search_seconds=0.0)
    by_color = {color: telemetry.copy() for color in (1, -1)}
    plies = settings.opening_random_plies if settings.rules == FREESTYLE else 0
    while not game.game_over:
        player = game.current_player
        mask = legal_mask(game.board, player, game.rules)
        if not np.any(mask):
            _play_action(game, {'kind': 'pass'})
            continue
        backend = settings if side_settings is None else side_settings[player]
        policy = _teacher_policy(game, mask, backend, models[player], rng, by_color[player], collect_targets=collect)
        if collect:
            rows.append(_position_row(game, mask, policy))
        if plies < settings.explore_plies:
            point = int(rng.choice(POLICY_SIZE, p=policy))
        else:
            point = int(np.argmax(policy))
        _play_action(game, {'kind': 'move', 'move': divmod(point, BOARD_SIZE)})
        plies += 1
    for key in telemetry:
        telemetry[key] = by_color[1][key] + by_color[-1][key]
    record = None
    if collect:
        from records import GameRecord

        record = GameRecord.from_env(game).to_dict()
    else:
        telemetry['search_by_color'] = {'black': by_color[1], 'white': by_color[-1]}
    return rows, game.winner, game.reason, len(game.history_log), telemetry, record


def _is_checkpoint(path):
    return Path(path).suffix.lower() in ('.pt', '.pth')


def _load_model(path, settings):
    if path is None:
        return None
    if _is_checkpoint(path):
        from train import TorchPredictor

        return TorchPredictor(path, settings.rules, provider=settings.provider, precision=settings.precision)
    if settings.precision != 'fp32':
        raise ValueError('The ONNX graph has its exported precision. Select a .pt checkpoint for bf16 self-play.')
    return OnnxModel(path, settings.rules, provider=settings.provider)


_worker_models = None


def _generation_models(settings, opponent_model):
    model = _load_model(settings.model, settings)
    opponent = _load_model(opponent_model, settings) if opponent_model else model
    return model, opponent


def _init_workers(settings, opponent_model=None):
    global _worker_models
    _worker_models = _generation_models(settings, opponent_model)


def _generate_game(settings, seed, index, models):
    # Vary the opening with every absolute game ID; swap the two frozen
    # policies by parity, including when a partial generation run resumes.
    first, second = models
    color = 1 if index % 2 == 0 else -1
    return _play_game(settings, seed, index, {color: first, -color: second})


def _worker_game(task):
    settings, seed, index = task
    return _generate_game(settings, seed, index, _worker_models)


class _SharedInference:
    """Run a single frozen network for independent PUCT games on the same device."""

    def __init__(self, model, parallel_games):
        self.model = model
        self.parallel_games = parallel_games
        self.requests = Queue()
        self.thread = threading.Thread(target=self._serve)
        self.stats = dict(forwards=0, positions=0, max_batch_rows=0, combined_forwards=0)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        # The game executor has already finished its outstanding requests.
        self.requests.put(None)
        self.thread.join()

    def predict(self, board, player, mask, last_move=None):
        last = (-1, -1) if last_move is None else last_move
        policy, wdl = self.predict_batch(board[None], np.asarray([player]), mask[None], np.asarray([last]))
        return policy[0], wdl[0]

    def predict_batch(self, boards, players, masks, last_moves):
        result = Future()
        self.requests.put(((boards, players, masks, last_moves), result))
        return result.result()

    def _serve(self):
        while (first := self.requests.get()) is not None:
            group = [first]
            until = time.monotonic() + 0.002
            while len(group) < self.parallel_games:
                try:
                    group.append(self.requests.get(timeout=max(0, until - time.monotonic())))
                except Empty:
                    break
            try:
                requests = [data for data, result in group]
                inputs = [np.concatenate(column) for column in zip(*requests)]
                policy, wdl = self.model.predict_batch(*inputs)
                rows = len(inputs[0])
                if len(policy) != rows or len(wdl) != rows:
                    raise ValueError('The shared network returned the wrong batch size.')
                self.stats['forwards'] += 1
                self.stats['positions'] += rows
                self.stats['max_batch_rows'] = max(self.stats['max_batch_rows'], rows)
                self.stats['combined_forwards'] += int(len(group) > 1)
            except Exception as exc:
                for data, result in group:
                    result.set_exception(exc)
                continue
            offset = 0
            for data, result in group:
                end = offset + len(data[0])
                result.set_result((policy[offset:end], wdl[offset:end]))
                offset = end


def _hash_file(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _generation_spec(settings, seed, opponent_model=None):
    spec = asdict(settings)
    model = spec.pop('model')
    if settings.search == 'classical' or not model:
        spec['classical_policy_target'] = 'full-window-root-scores-v1'
    source = Path(__file__).resolve().parent
    filenames = ['selfplay.py', 'engine.py', 'env.py', 'model.py', 'records.py']
    if any(path and _is_checkpoint(path) for path in (model, opponent_model)):
        filenames.append('train.py')
    if opponent_model:
        spec.update(opponent_sha256=_hash_file(opponent_model), color_assignment='model-black-on-even-game-id')
    spec['source_sha256'] = {filename: _hash_file(source / filename) for filename in filenames}
    spec.update(seed=seed, model_sha256=_hash_file(model) if model else None, numpy_version=np.__version__,
                game_record_schema=NATIVE_GAME_RECORD_SCHEMA,
                fixed_budget=settings.seconds == 0, deterministic=settings.seconds == 0 and settings.provider == 'cpu')
    return spec


def _existing_summary(target, spec):
    with np.load(target, allow_pickle=False) as archive:
        if 'generation_spec' not in archive.files or archive['generation_spec'].item() != spec:
            raise ValueError(f'{target} already exists with different generation settings.')
        return json.loads(archive['generation_summary'].item())


def _write_shard(target, spec, seed, start, stop, rules, results, shared_stats=None):
    boards, players, last_moves, legal_masks, policies, outcomes, game_ids = ([] for _ in range(7))
    winners = {1: 0, -1: 0, 0: 0}
    decisions = {}
    search_totals = {}
    records = {}
    for index, (rows, winner, reason, _, search_stats, record) in enumerate(results, start):
        winners[winner] += 1
        decisions[reason] = decisions.get(reason, 0) + 1
        for key, value in search_stats.items():
            search_totals[key] = search_totals.get(key, 0) + value
        game_id = f'{rules}:s{seed}:g{index}'
        if not rows or record['rules'] != rules or record['result'] != {'winner': winner, 'reason': reason}:
            raise ValueError(f'Native record or training rows are inconsistent for {game_id}.')
        records[game_id] = record
        for board, player, last_move, mask, policy in rows:
            boards.append(board)
            players.append(player)
            last_moves.append(last_move)
            legal_masks.append(mask)
            policies.append(policy)
            outcomes.append(1 - winner * player)
            game_ids.append(game_id)

    if len(records) != stop - start:
        raise ValueError('Unexpected number of generated training games.')
    summary = {'rules': rules, 'seed': seed, 'start_game': start, 'stop_game': stop,
               'games': stop - start, 'positions': len(boards), 'black_wins': winners[1],
               'white_wins': winners[-1], 'draws': winners[0], 'reasons': decisions, 'search_totals': search_totals,
               'game_record_schema': NATIVE_GAME_RECORD_SCHEMA, 'native_records': len(records)}
    if shared_stats is not None:
        summary['shared_inference'] = dict(shared_stats)
    encoded = json.dumps(records, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=target.parent, suffix='.tmp', delete=False) as file:
            temporary = Path(file.name)
            np.savez_compressed(file, rules=np.asarray(rules), boards=np.stack(boards),
                                players=np.asarray(players, dtype=np.int8), last_moves=np.asarray(last_moves, dtype=np.int8),
                                legal_masks=np.stack(legal_masks), policies=np.stack(policies),
                                outcomes=np.asarray(outcomes, dtype=np.uint8), game_ids=np.asarray(game_ids),
                                game_record_schema=np.asarray(NATIVE_GAME_RECORD_SCHEMA),
                                game_records_utf8=np.frombuffer(encoded, dtype=np.uint8),
                                generation_spec=np.asarray(spec), generation_summary=np.asarray(json.dumps(summary)))
            file.flush()
            os.fsync(file.fileno())
        # Publish the completed inode atomically without overwriting another job.
        try:
            os.link(temporary, target)
        except FileExistsError:
            return 'existing', _existing_summary(target, spec)
        return 'written', summary
    finally:
        if temporary is not None:
            temporary.unlink()


def generate_shards(output_dir, settings, *, games, seed, start_game=0, workers=1, shard_games=16,
                    opponent_model=None, parallel_games=1):
    if games < 1 or workers < 1 or shard_games < 1 or seed < 0 or start_game < 0:
        raise ValueError('Expected positive games, worker and shard sizes and nonnegative seed and game index.')
    if settings.search == 'puct' and settings.model is None:
        raise ValueError('PUCT self-play generation requires a rule-matched model.')
    if opponent_model and settings.model is None:
        raise ValueError('Historical-opponent generation also requires the primary model.')
    if parallel_games < 1 or (parallel_games > 1 and
                             (workers != 1 or opponent_model or settings.search != 'puct' or settings.seconds != 0)):
        raise ValueError('Cross-game batching needs one worker, one self-play policy, and fixed-budget PUCT.')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    common_spec = _generation_spec(settings, seed, opponent_model)
    if parallel_games > 1:
        common_spec.update(parallel_games=parallel_games, deterministic=False)
    local_models = None
    if workers > 1:
        executor = ProcessPoolExecutor(max_workers=workers, initializer=_init_workers, initargs=(settings, opponent_model))
    else:
        executor = nullcontext()
    with executor as pool:
        for start in range(start_game, start_game + games, shard_games):
            stop = min(start + shard_games, start_game + games)
            target = output_dir / f'{settings.rules}-s{seed}-g{start:08d}-{stop:08d}.npz'
            spec = json.dumps(dict(common_spec, start_game=start, stop_game=stop), sort_keys=True, separators=(',', ':'))
            started = time.perf_counter()
            if target.exists():
                status, summary = 'existing', _existing_summary(target, spec)
            else:
                if pool is None:
                    if local_models is None:
                        local_models = _generation_models(settings, opponent_model)
                    if parallel_games > 1:
                        with _SharedInference(local_models[0], parallel_games) as shared, \
                                ThreadPoolExecutor(max_workers=parallel_games) as players:
                            play = partial(_generate_game, settings, seed, models=(shared, shared))
                            status, summary = _write_shard(target, spec, seed, start, stop, settings.rules,
                                                           players.map(play, range(start, stop)), shared.stats)
                    else:
                        results = (_generate_game(settings, seed, index, local_models) for index in range(start, stop))
                        status, summary = _write_shard(target, spec, seed, start, stop, settings.rules, results)
                else:
                    results = pool.map(_worker_game, ((settings, seed, index) for index in range(start, stop)))
                    status, summary = _write_shard(target, spec, seed, start, stop, settings.rules, results)
            yield dict(summary, status=status, path=str(target), elapsed=round(time.perf_counter() - started, 3))


def _init_arena(candidate, baseline, candidate_settings, baseline_settings):
    global _worker_models
    _worker_models = (_load_model(candidate, candidate_settings), _load_model(baseline, baseline_settings))


def _arena_pair(task, models):
    settings, candidate_settings, baseline_settings, seed, index = task
    candidate, baseline = models
    results = {'index': index}
    for color, label in ((1, 'candidate_black'), (-1, 'candidate_white')):
        _, winner, reason, plies, telemetry, _ = _play_game(settings, seed, index, {color: candidate, -color: baseline},
                                                        collect=False, side_settings={color: candidate_settings,
                                                                                      -color: baseline_settings})
        results[label] = dict(telemetry, winner_color=winner, candidate_outcome=winner * color, reason=reason, plies=plies)
    return results


def _worker_pair(task):
    return _arena_pair(task, _worker_models)


def _opening_sha256(board):
    cells = np.asarray(board, dtype=np.int8)
    images = (np.rot90(orientation, rotation).tobytes()
              for orientation in (cells, np.flip(cells, axis=0)) for rotation in range(4))
    return sha256(min(images)).hexdigest()


def _training_openings(paths, rules, opening_plies):
    shards = set()
    for item in paths:
        path = Path(item).resolve()
        if path.is_dir():
            matches = set(path.glob('*.npz'))
            if not matches:
                raise ValueError(f'No NPZ files found in {path}.')
            shards.update(matches)
        elif path.is_file() and path.suffix.lower() == '.npz':
            shards.add(path)
        else:
            raise ValueError(f'Expected an NPZ file or directory at {path}.')

    seen, matched_shards = set(), 0
    for path in sorted(shards):
        with np.load(path, allow_pickle=False) as archive:
            label = archive['rules'] if 'rules' in archive.files else None
            if label is None or label.shape != () or label.item() not in RULES:
                raise ValueError(f'Missing or invalid game rules in {path}.')
            if label.item() != rules:
                continue
            if not {'boards', 'game_ids'} <= set(archive.files):
                raise ValueError(f'Missing boards or game IDs in {path}.')
            boards, game_ids = archive['boards'], archive['game_ids']
            if (boards.ndim != 3 or boards.shape[1:] != (BOARD_SIZE, BOARD_SIZE) or
                    not len(boards) or game_ids.shape != (len(boards),) or game_ids.dtype.kind != 'U'):
                raise ValueError(f'Invalid board or game ID shapes in {path}.')
            matches = np.flatnonzero(np.count_nonzero(boards, axis=(1, 2)) == opening_plies)
            ids, first = np.unique(game_ids[matches], return_index=True)
            if len(ids) != len(np.unique(game_ids)):
                raise ValueError(f'Some games in {path} lack their {opening_plies}-stone opening positions.')
            openings = boards[matches[first]]
            if not np.isin(openings, (-1, 0, 1)).all():
                raise ValueError(f'Invalid stone values in opening positions in {path}.')
            seen.update(_opening_sha256(board) for board in openings)
            matched_shards += 1
    if not seen:
        raise ValueError(f'No {rules} opening positions found in the supplied training shards.')
    return seen, matched_shards


def _arena_opening_plies(rules, freestyle_plies):
    opening_plies = 6 if rules == RENJU else freestyle_plies
    if not opening_plies:
        raise ValueError('Unseen freestyle openings require at least one random opening ply.')
    return opening_plies


def write_opening_index(output, paths, rules, freestyle_plies):
    """Prepare the D4 training exclusion set once for reuse across arena runs."""
    opening_plies = _arena_opening_plies(rules, freestyle_plies)
    training, shards = _training_openings(paths, rules, opening_plies)
    keys = np.frombuffer(b''.join(bytes.fromhex(key) for key in sorted(training)), dtype=np.uint8).reshape(-1, 32)
    metadata = {'rules': rules, 'opening_plies': opening_plies, 'matched_training_shards': shards,
                'unique_training_openings': len(training)}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=output.parent, suffix='.tmp', delete=False) as file:
            temporary = Path(file.name)
            np.savez_compressed(file, keys=keys, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink()
    return metadata


def _read_opening_index(path, rules, opening_plies):
    with np.load(path, allow_pickle=False) as archive:
        index = archive['keys']
        metadata = json.loads(archive['metadata'].item())
    if (metadata['rules'] != rules or metadata['opening_plies'] != opening_plies or
            index.dtype != np.uint8 or index.ndim != 2 or index.shape[1] != 32 or not len(index)):
        raise ValueError(f'Opening index is incompatible with {rules} at {opening_plies} moves.')
    training = {key.tobytes().hex() for key in index}
    if len(training) != len(index) or len(training) != metadata['unique_training_openings']:
        raise ValueError('Opening index contains duplicate or missing keys.')
    return training, metadata['matched_training_shards']


def _unseen_arena_openings(settings, paths, seed, start_game, pairs, opening_index=None):
    opening_plies = _arena_opening_plies(settings.rules, settings.opening_random_plies)
    if opening_index is None:
        training, shards = _training_openings(paths, settings.rules, opening_plies)
    else:
        training, shards = _read_opening_index(opening_index, settings.rules, opening_plies)
    chosen, used = {}, set()
    training_matches, duplicate_matches = 0, 0
    attempts = max(1000, pairs * 100)
    for index in range(start_game, start_game + attempts):
        position, _ = _starting_game(settings, _game_rng(settings, seed, index))
        key = _opening_sha256(position.board)
        if key in training:
            training_matches += 1
        elif key in used:
            duplicate_matches += 1
        else:
            chosen[index] = key
            used.add(key)
            if len(chosen) == pairs:
                break
    if len(chosen) != pairs:
        raise ValueError(f'Found {len(chosen)}/{pairs} unseen openings after {attempts} candidates. '
                         'Use more opening plies for freestyle or request fewer pairs.')
    return chosen, {'opening_plies': opening_plies, 'matched_training_shards': shards,
                    'unique_training_openings': len(training), 'training_matches_rejected': training_matches,
                    'duplicate_matches_rejected': duplicate_matches}


def _paired_bootstrap_ci95(records, seed, start_game, resamples):
    if len(records) < 2:
        return None
    scores = [2 + pair['candidate_black']['candidate_outcome'] + pair['candidate_white']['candidate_outcome']
              for pair in records]
    categories = np.bincount(scores, minlength=5) / len(records)
    rng = np.random.default_rng(np.random.SeedSequence((seed, start_game, 0xB0057)))
    # Sampling five score-category counts is equivalent to resampling whole
    # opening pairs, without allocating a resamples-by-opening matrix.
    samples = rng.multinomial(len(records), categories, size=resamples)
    return np.quantile(samples @ np.arange(5) / (4 * len(records)), (0.025, 0.975)).tolist()


def run_arena(settings, candidate, baseline, *, pairs, seed, start_game=0, workers=1,
              candidate_settings=None, baseline_settings=None, exclude_openings_from=(), opening_index=None):
    """Use each seeded opening twice, with the candidate playing each color."""
    if min(pairs, workers) < 1 or min(seed, start_game) < 0:
        raise ValueError('Expected positive pairs and workers and nonnegative seed and game index.')
    candidate_settings = candidate_settings or settings
    baseline_settings = baseline_settings or settings
    for agent in (candidate_settings, baseline_settings):
        if (agent.rules, agent.seconds) != (settings.rules, settings.seconds):
            raise ValueError('Both arena agents must use the shared rules and move time limit.')
    if candidate is None:
        candidate_settings = replace(candidate_settings, search='classical', provider='cpu', precision='fp32')
    if baseline is None:
        baseline_settings = replace(baseline_settings, search='classical', provider='cpu', precision='fp32')
    started = time.perf_counter()
    openings, opening_filter = {}, None
    indices = range(start_game, start_game + pairs)
    if exclude_openings_from and opening_index is not None:
        raise ValueError('Supply training shards or a prepared opening index.')
    if exclude_openings_from or opening_index is not None:
        openings, opening_filter = _unseen_arena_openings(settings, exclude_openings_from, seed, start_game, pairs,
                                                          opening_index)
        if opening_index is not None:
            opening_filter['opening_index_sha256'] = _hash_file(opening_index)
        indices = openings
    tasks = ((settings, candidate_settings, baseline_settings, seed, index)
             for index in indices)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_arena,
                                 initargs=(candidate, baseline, candidate_settings, baseline_settings)) as pool:
            records = list(pool.map(_worker_pair, tasks))
    else:
        models = (_load_model(candidate, candidate_settings), _load_model(baseline, baseline_settings))
        records = [_arena_pair(task, models) for task in tasks]
    for pair in records:
        if openings:
            pair['opening_sha256'] = openings[pair['index']]
    outcomes = [pair[label]['candidate_outcome'] for pair in records for label in ('candidate_black', 'candidate_white')]
    wins, draws, losses = (outcomes.count(result) for result in (1, 0, -1))
    resamples = 10_000 if pairs > 1 else 0
    return {'rules': settings.rules, 'seed': seed, 'pairs': pairs, 'games': len(outcomes), 'wins': wins, 'draws': draws,
            'losses': losses, 'score': (wins + 0.5 * draws) / len(outcomes), 'settings': asdict(settings),
            'candidate_settings': asdict(candidate_settings), 'baseline_settings': asdict(baseline_settings),
            'paired_bootstrap_ci95': _paired_bootstrap_ci95(records, seed, start_game, resamples),
            'paired_bootstrap_resamples': resamples, 'opening_filter': opening_filter,
            'candidate_sha256': _hash_file(candidate) if candidate else None,
            'baseline_sha256': _hash_file(baseline) if baseline else None,
            'seconds_elapsed': round(time.perf_counter() - started, 3), 'pairs_detail': records}


def _search_arguments(parser, explore_plies):
    parser.add_argument('--rules', required=True, choices=RULES)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--start-game', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--seconds', type=float, default=0.10,
                        help='limit per move; 0 completes the fixed depth or simulation budget')
    parser.add_argument('--opening-random-plies', type=int, default=4)
    parser.add_argument('--offer-rate', type=float, default=0.15)
    parser.add_argument('--explore-plies', type=int, default=explore_plies)
    parser.add_argument('--search', choices=('classical', 'puct'), default='classical')
    parser.add_argument('--simulations', type=int, default=128, help='PUCT simulation budget per position')
    parser.add_argument('--batch-size', type=int, default=8, help='number of PUCT leaf positions per model forward')
    parser.add_argument('--provider', choices=('cpu', 'cuda'), default='cpu', help='model inference execution provider')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32',
                        help='bf16 requires native CUDA and a PyTorch checkpoint')
    parser.add_argument('--root-noise-fraction', type=float, default=0.0, help='optional seeded PUCT root-noise fraction')
    parser.add_argument('--root-noise-alpha', type=float, default=0.15, help='Dirichlet alpha for PUCT move priors')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    generate = commands.add_parser('generate', help='write policy and WDL training shards')
    _search_arguments(generate, explore_plies=10)
    generate.add_argument('--output-dir', type=Path, required=True)
    generate.add_argument('--games', type=int, required=True)
    generate.add_argument('--shard-games', type=int, default=16)
    generate.add_argument('--model', help='rule-matched .pt or .onnx model for move ordering or PUCT generation')
    generate.add_argument('--opponent-model', help='play a frozen rule-matched opponent, alternating colors by game ID')
    generate.add_argument('--parallel-games', type=int, default=1,
                          help='share model forwards across concurrent, fixed-budget PUCT self-play games')
    index = commands.add_parser('opening-index', help='prepare the D4 opening exclusion set on a CPU node')
    index.add_argument('--rules', choices=RULES, required=True)
    index.add_argument('--opening-random-plies', type=int, choices=range(1, 6), default=5)
    index.add_argument('--data', type=Path, nargs='+', required=True, metavar='NPZ_OR_DIR')
    index.add_argument('--output', type=Path, required=True)
    arena = commands.add_parser('arena', help='compare two agents on paired openings; omitted model uses classical search')
    _search_arguments(arena, explore_plies=0)
    arena.add_argument('--pairs', type=int, required=True)
    arena.add_argument('--candidate', '--candidate-model', type=Path)
    arena.add_argument('--baseline', '--baseline-model', type=Path)
    openings = arena.add_mutually_exclusive_group()
    openings.add_argument('--exclude-openings-from', type=Path, nargs='+', default=(), metavar='NPZ_OR_DIR',
                          help='exclude training openings and duplicate arena openings under board symmetries')
    openings.add_argument('--opening-index', type=Path, help='precomputed D4 exclusion set')
    for side in ('candidate', 'baseline'):
        arena.add_argument(f'--{side}-search', choices=('classical', 'puct'))
        arena.add_argument(f'--{side}-provider', choices=('cpu', 'cuda'))
        arena.add_argument(f'--{side}-precision', choices=('fp32', 'bf16'))
        arena.add_argument(f'--{side}-batch-size', type=int, help='override PUCT leaf batch for this side')
        arena.add_argument(f'--{side}-simulations', type=int, help='override PUCT simulation cap for this side')
    args = parser.parse_args(argv)
    if args.command == 'opening-index':
        if args.output.suffix.lower() != '.npz' or args.output.exists():
            index.error('--output must be a new .npz path')
        metadata = write_opening_index(args.output, args.data, args.rules, args.opening_random_plies)
        print(json.dumps(metadata, sort_keys=True), flush=True)
        return
    settings = SearchSettings(args.rules, args.depth, args.seconds, getattr(args, 'model', None), args.opening_random_plies,
                              args.offer_rate, args.explore_plies, args.search, args.simulations, args.batch_size,
                              args.provider, args.root_noise_fraction, args.root_noise_alpha, args.precision)
    if args.command == 'arena':
        agents = {}
        for side in ('candidate', 'baseline'):
            if getattr(args, f'{side}_search') == 'puct' and getattr(args, side) is None:
                arena.error(f'--{side}-search puct requires --{side} MODEL')
            overrides = {name: value for name in ('search', 'provider', 'precision', 'batch_size', 'simulations')
                         if (value := getattr(args, f'{side}_{name}')) is not None}
            agents[f'{side}_settings'] = replace(settings, **overrides)
        result = run_arena(settings, args.candidate, args.baseline, pairs=args.pairs, seed=args.seed,
                           start_game=args.start_game, workers=args.workers,
                           exclude_openings_from=args.exclude_openings_from, opening_index=args.opening_index, **agents)
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    print(json.dumps({'status': 'starting', 'seed': args.seed, 'start_game': args.start_game, 'games': args.games,
                      'workers': args.workers, 'settings': asdict(settings)}, sort_keys=True), flush=True)
    for event in generate_shards(args.output_dir, settings, games=args.games, seed=args.seed,
                                 start_game=args.start_game, workers=args.workers, shard_games=args.shard_games,
                                 opponent_model=args.opponent_model, parallel_games=args.parallel_games):
        print(json.dumps(event, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
