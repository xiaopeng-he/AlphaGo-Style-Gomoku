"""Fit, resume, and export rule-specific models from self-play NPZ shards.

Each shard contains boards (N,15,15), players (N,), last_moves (N,2),
legal_masks and policies (N,225), outcomes (N,), game_ids (N,) and a
scalar rules string. Use globally stable game IDs and [-1,-1] for an
unknown last move. Normalize nonnegative policy mass on legal moves.
Outcomes 0, 1, 2 mean win, draw, loss for the player about to move.
Opening-protocol decisions are outside this board-move training schema.
"""
import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from model import (BOARD_SIZE, FEATURE_PLANES, GLOBAL_CONTEXT_INTERVALS, POLICY_SIZE, PROFILES, RULES, TEMPERATURE_RANGE,
                   WDL_CLASSES, OnnxModel, _normalize_batch, _position_batch, artifact_metadata,
                   encode_positions, model_temperature, normalize_predictions, validate_metadata,
                   wdl_probabilities)

DATA_COLUMNS = ('boards', 'players', 'last_moves', 'legal_masks', 'policies', 'outcomes', 'game_ids')
BATCH_COLUMNS = DATA_COLUMNS[:-1]
BUFFER_LAYOUT = ((np.int8, (BOARD_SIZE, BOARD_SIZE)), (np.int8, ()), (np.int8, (2,)),
                 (bool, (POLICY_SIZE,)), (np.float32, (POLICY_SIZE,)), (np.int64, ()))
PHASE_BOUNDS = (12, 32)
SCHEDULE_DEFAULTS = {'warmup_steps': 64, 'decay_steps': 20_000, 'min_lr_ratio': 0.10, 'grad_clip': 1.0}
STABLE_INITIALIZATION = 'zero-residual-small-heads-v1'
CHECKPOINT_BLOCKS_PER_SEGMENT = 4


def _shard_rules(archive, rules):
    if 'rules' not in archive or archive['rules'].shape != () or archive['rules'].item() != rules:
        raise ValueError(f'Shard rules must be {rules!r}.')


def _game_ids(ids):
    if ids.ndim != 1 or ids.dtype.kind != 'U' or not len(ids) or np.any(ids == ''):
        raise ValueError('Expected a nonempty vector of nonempty Unicode game_ids.')
    return ids


def load_shard(path, rules: str) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        _shard_rules(archive, rules)
        missing = sorted(set(DATA_COLUMNS) - set(archive.files))
        if missing:
            raise ValueError(f'Shard is missing columns {missing}.')
        data = {key: archive[key] for key in DATA_COLUMNS}
    boards, players, last_moves, masks, policies, outcomes, ids = (data[key] for key in DATA_COLUMNS)
    count = len(_game_ids(ids))
    if boards.shape != (count, BOARD_SIZE, BOARD_SIZE) or not np.isin(boards, (-1, 0, 1)).all():
        raise ValueError('Expected boards of shape (N,15,15) with values -1, 0 or 1.')
    if players.shape != (count,) or not np.isin(players, (-1, 1)).all():
        raise ValueError('Expected one player (-1 or 1) per position.')
    if outcomes.shape != (count,) or not np.isin(outcomes, (0, 1, 2)).all():
        raise ValueError('Expected one outcome (0 win, 1 draw, 2 loss) per position.')
    if masks.shape != (count, POLICY_SIZE) or not np.isin(masks, (0, 1)).all():
        raise ValueError('Expected legal_masks of shape (N,225) with values 0 or 1.')
    masks = masks.astype(bool, copy=False)
    if not masks.any(axis=1).all() or np.any(masks & (boards.reshape(count, POLICY_SIZE) != 0)):
        raise ValueError('Each legal mask must include a move and exclude occupied points.')
    if last_moves.shape != (count, 2) or not np.issubdtype(last_moves.dtype, np.integer):
        raise ValueError('Expected integer last_moves of shape (N,2).')
    has_last = np.flatnonzero(~np.all(last_moves == -1, axis=1))
    xy = last_moves[has_last]
    if np.any((xy < 0) | (xy >= BOARD_SIZE)) or np.any(boards[has_last, xy[:, 0], xy[:, 1]] == 0):
        raise ValueError('Last moves must be occupied [x, y] points or [-1, -1].')
    if policies.shape != (count, POLICY_SIZE) or policies.dtype.kind not in 'fiu':
        raise ValueError('Expected numeric policies of shape (N,225).')
    totals = policies.sum(axis=1, dtype=np.float64)
    if (not np.isfinite(totals).all() or np.any(totals <= 0) or np.any(policies < 0)
            or np.any(policies[~masks] != 0)):
        raise ValueError('Each policy must give positive finite mass only to legal points.')
    normalized = policies if policies.dtype == np.float32 else np.empty(policies.shape, dtype=np.float32)
    np.divide(policies, totals[:, None], out=normalized, casting='unsafe')
    data['policies'] = normalized
    data['legal_masks'] = masks
    data['outcomes'] = outcomes.astype(np.int64, copy=False)
    return data


def validation_games(ids, seed: int, fraction: float) -> tuple:
    unique = np.unique(ids)
    if len(unique) < 2 or not 0 < fraction < 1:
        raise ValueError('Training requires two distinct game IDs and a validation fraction in (0,1).')
    count = max(1, min(len(unique) - 1, round(len(unique) * fraction)))
    return tuple(sorted(np.random.default_rng(seed).permutation(unique)[:count].tolist()))


def augment(features, policies, transform: int):
    """Apply one of the eight board symmetries to features and policy targets."""
    target = policies.reshape(-1, BOARD_SIZE, BOARD_SIZE)
    if transform >= 4:
        features, target = np.flip(features, axis=-1), np.flip(target, axis=-1)
    return (np.ascontiguousarray(np.rot90(features, transform % 4, axes=(-2, -1))),
            np.ascontiguousarray(np.rot90(target, transform % 4, axes=(-2, -1))).reshape(-1, POLICY_SIZE))


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('Training and export require the optional PyTorch package.') from exc
    return torch


def _device(torch, device):
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(device)


def _configure_precision(torch, device, precision):
    if precision not in ('fp32', 'bf16'):
        raise ValueError('Precision must be fp32 or bf16.')
    if precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_available()
                                or torch.cuda.get_device_capability(device)[0] < 8):
        raise ValueError('BF16 requires a CUDA GPU with native BF16 support (Ampere or newer).')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def build_network(profile: str):
    """A shared residual trunk and distinct policy and WDL heads."""
    torch = _torch()
    nn = torch.nn
    blocks, width = PROFILES[profile]

    def conv(in_channels, out_channels):
        return nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)

    @contextmanager
    def isolated_running_stats(stage):
        # Recomputed BatchNorm uses the same batch statistics. Let its running
        # updates write to temporary buffers so each train batch counts once.
        saved = [(layer, layer.running_mean, layer.running_var, layer.num_batches_tracked)
                 for layer in stage.modules() if isinstance(layer, nn.BatchNorm2d) and layer.track_running_stats]
        try:
            for layer, mean, variance, tracked in saved:
                layer.running_mean, layer.running_var, layer.num_batches_tracked = (
                    mean.clone(), variance.clone(), tracked.clone(),
                )
            yield
        finally:
            for layer, mean, variance, tracked in saved:
                layer.running_mean, layer.running_var, layer.num_batches_tracked = mean, variance, tracked

    def checkpoint_context(stage):
        return nullcontext(), isolated_running_stats(stage)

    class ResidualBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(conv(width, width), nn.BatchNorm2d(width), nn.ReLU(),
                                        conv(width, width), nn.BatchNorm2d(width))
            nn.init.zeros_(self.layers[-1].weight)
            self.context = None

        def forward(self, inputs):
            if self.context is None:
                return torch.relu(inputs + self.layers(inputs))
            hidden = self.layers[2](self.layers[1](self.layers[0](inputs)))
            residual = self.layers[4](self.layers[3](hidden))
            pooled = torch.cat((hidden.mean(dim=(2, 3)), hidden.amax(dim=(2, 3))), dim=1)
            return torch.relu(inputs + residual + self.context(pooled)[:, :, None, None])

    class PolicyValueNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.activation_checkpoint = False
            self.trunk = nn.Sequential(conv(len(FEATURE_PLANES), width), nn.BatchNorm2d(width), nn.ReLU(),
                                       *(ResidualBlock() for _ in range(blocks)))
            self.policy = nn.Conv2d(width, 1, 1)
            self.wdl = nn.Sequential(nn.Conv2d(width, 16, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                                     nn.Flatten(), nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 3))
            for head in (self.policy, self.wdl[-1]):
                nn.init.normal_(head.weight, std=0.001)
                nn.init.zeros_(head.bias)
            interval = GLOBAL_CONTEXT_INTERVALS.get(profile)
            if interval:
                # Attach the zero-initialized projections after the common weights.
                for block in range(interval, blocks + 1, interval):
                    projection = nn.Linear(2 * width, width)
                    nn.init.zeros_(projection.weight)
                    nn.init.zeros_(projection.bias)
                    self.trunk[block + 2].context = projection

        def _checkpointed_trunk(self, features):
            from torch.utils.checkpoint import checkpoint

            trunk = self.trunk[:3](features)
            size = CHECKPOINT_BLOCKS_PER_SEGMENT
            for start in range(3, len(self.trunk), size):
                stage = self.trunk[start:start + size]
                trunk = checkpoint(stage, trunk, use_reentrant=False,
                                   context_fn=partial(checkpoint_context, stage))
            return trunk

        def forward(self, features):
            trunk = (self._checkpointed_trunk(features) if self.training and self.activation_checkpoint
                     else self.trunk(features))
            return self.policy(trunk).flatten(1), self.wdl(trunk)

    return PolicyValueNet()


class TorchPredictor:
    """Training-side checkpoint evaluator for self-play and arena batches."""

    def __init__(self, path, rules: str, profile=None, provider='cpu', precision='fp32'):
        if provider not in ('cpu', 'cuda'):
            raise ValueError('PyTorch inference provider must be cpu or cuda.')
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Model checkpoint not found: {path}')
        torch = _torch()
        if provider == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA PyTorch inference was requested, but no CUDA device is available.')
        self.device = torch.device(provider)
        _configure_precision(torch, self.device, precision)
        self._torch, self._precision = torch, precision
        # The optimizer lives in the checkpoint but never goes to the inference device.
        options = {'mmap': True} if 'mmap' in inspect.signature(torch.load).parameters else {}
        checkpoint = torch.load(path, map_location='cpu', weights_only=True, **options)
        self.metadata = validate_metadata(checkpoint['metadata'], rules, profile)
        self._temperature = model_temperature(self.metadata)
        network = build_network(self.metadata['profile']).float()
        network.load_state_dict(checkpoint['model'])
        del checkpoint
        self._network = network.to(self.device).requires_grad_(False).eval()

    def predict(self, board, player: int, legal_mask, last_move=None):
        last = None if last_move is None else np.asarray(last_move)[None]
        policy, wdl = self.predict_batch(np.asarray(board)[None], np.asarray(player)[None],
                                         np.asarray(legal_mask)[None], last)
        return policy[0], tuple(wdl[0])

    def predict_batch(self, boards, players, legal_masks, last_moves=None):
        features, masks = _position_batch(boards, players, legal_masks, last_moves)
        torch = self._torch
        with torch.inference_mode():
            inputs = torch.from_numpy(features).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self._precision == 'bf16'):
                policy, wdl = self._network(inputs)
            policy, wdl = policy.float().cpu().numpy(), wdl.float().cpu().numpy()
        return _normalize_batch(policy, wdl, masks, self._temperature)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _input_paths(inputs):
    paths = set()
    for item in inputs:
        path = Path(item).resolve()
        if path.is_dir():
            shards = set(path.glob('*.npz'))
            if not shards:
                raise ValueError(f'No NPZ shards found in {path}.')
            paths.update(shards)
        elif path.is_file():
            paths.add(path)
        else:
            raise ValueError(f'No shard or shard directory at {path}.')
    return sorted(paths)


def _generation_spec(archive, ids, rules):
    if 'generation_spec' not in archive:
        return None
    spec = json.loads(archive['generation_spec'].item())
    seed = spec.get('seed')
    if (type(seed) is not int or seed < 0 or spec.get('rules') != rules
            or any(not game.startswith(f'{rules}:s{seed}:g') for game in ids)):
        raise ValueError('Shard generation specification does not match its game IDs or rules.')
    return spec


def _describe_shards(paths, rules):
    descriptions = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            _shard_rules(archive, rules)
            ids = _game_ids(archive['game_ids'])
            games = set(np.unique(ids).tolist())
            descriptions.append((path, games, len(ids), _generation_spec(archive, games, rules)))
    return descriptions


def _generation_seeds(descriptions):
    seeds = [spec['seed'] for _, _, _, spec in descriptions if spec is not None]
    return sorted(set(seeds)) if len(seeds) == len(descriptions) else None


def _external_validation(inputs, rules, train_games, train_seeds, inherited_seeds):
    paths = _input_paths(inputs)
    descriptions = _describe_shards(paths, rules)
    games = set().union(*(ids for _, ids, _, _ in descriptions))
    if not train_games.isdisjoint(games):
        raise ValueError('Training and external validation share game IDs.')
    validation_seeds = _generation_seeds(descriptions)
    if train_seeds is None or inherited_seeds is None or validation_seeds is None:
        raise ValueError('External validation requires recorded training and validation generation seeds.')
    if not set(validation_seeds).isdisjoint(set(train_seeds).union(inherited_seeds)):
        raise ValueError('External validation generation seeds overlap current or inherited training.')
    return paths, tuple(sorted(games)), validation_seeds


def _fit_interval_paths(paths, seed, epoch, segment, virtual_shards):
    if not virtual_shards:
        return paths
    # Partition one frozen permutation per complete corpus pass.
    order = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(epoch, 0x53485244))).permutation(len(paths))
    beginning = segment * virtual_shards
    return [paths[index] for index in order[beginning:beginning + virtual_shards]]


def _window_batches(buffer, filled, batch_size, rng):
    order = rng.permutation(filled) if rng is not None else np.arange(filled)
    for start in range(0, filled, batch_size):
        rows = order[start:start + batch_size]
        yield {key: values[rows] for key, values in buffer.items()}


def iter_batches(paths, rules, batch_size, shuffle_buffer, *, held_out=None, rng=None):
    """Mix compact rows across shards, retaining at most one shard and one window."""
    capacity = shuffle_buffer // batch_size * batch_size if rng is not None else batch_size
    buffer = {key: np.empty((capacity, *shape), dtype=dtype)
              for key, (dtype, shape) in zip(BATCH_COLUMNS, BUFFER_LAYOUT)}
    order = rng.permutation(len(paths)) if rng is not None else range(len(paths))
    filled = 0
    for index in order:
        data = load_shard(paths[index], rules)
        ids = data.pop('game_ids')
        if held_out is None:
            rows = np.arange(len(ids))
        else:
            validation = np.fromiter((game in held_out for game in ids), dtype=bool, count=len(ids))
            rows = np.flatnonzero(validation if rng is None else ~validation)
        start = 0
        while start < len(rows):
            size = min(len(rows) - start, capacity - filled)
            source = rows[start:start + size]
            for key, values in buffer.items():
                values[filled:filled + size] = data[key][source]
            filled += size
            start += size
            if filled == capacity:
                yield from _window_batches(buffer, filled, batch_size, rng)
                filled = 0
        del data
    if filled:
        yield from _window_batches(buffer, filled, batch_size, rng)


def _features(batch):
    return encode_positions(*(batch[key] for key in ('boards', 'players', 'legal_masks', 'last_moves')))


def _training_schedule(args, prior):
    overrides = {name: getattr(args, name) for name in SCHEDULE_DEFAULTS if getattr(args, name) is not None}
    default_rate = {'large': 0.0001, 'refined': 0.0001, 'refined-context': 0.0001,
                    'max': 0.0001, 'ultra': 0.00005}.get(args.profile, 0.0003)
    peak = args.learning_rate if args.learning_rate is not None else (prior or {}).get('learning_rate', default_rate)
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError('Peak learning rate must be positive and finite.')
    if prior is not None and 'optimizer_schedule' not in prior:
        if overrides:
            raise ValueError('A legacy constant-rate checkpoint must resume without schedule overrides. '
                             'Use --initialize-from to start a new schedule.')
        return peak, None
    schedule = {'kind': 'linear-warmup-cosine-v1', **SCHEDULE_DEFAULTS}
    if prior is not None:
        schedule.update(prior['optimizer_schedule'])
    schedule.update(overrides)
    if schedule['kind'] != 'linear-warmup-cosine-v1':
        raise ValueError('Unsupported checkpoint optimizer schedule version.')
    if (schedule['warmup_steps'] < 0 or schedule['decay_steps'] < 0
            or not 0 <= schedule['min_lr_ratio'] <= 1
            or not math.isfinite(schedule['grad_clip']) or schedule['grad_clip'] < 0):
        raise ValueError('Expected nonnegative warmup/decay steps, a minimum LR ratio in [0,1], '
                         'and a finite nonnegative gradient clip.')
    return peak, schedule


def rate_for_update(peak, schedule, completed):
    """Learning rate for the next optimizer update after `completed` steps."""
    if schedule is None:
        return peak
    update = completed + 1
    warmup = schedule['warmup_steps']
    if update <= warmup:
        return peak * update / warmup
    if schedule['decay_steps'] == 0:
        return peak
    fraction = min((update - max(warmup, 1)) / schedule['decay_steps'], 1.0)
    floor = schedule['min_lr_ratio']
    return peak * (floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2)


class TrainingGameReview:
    """Inspect actual fit games and this exact update's unassisted inference policy."""

    def __init__(self, args):
        self.interval = args.audit_every_updates
        self.count = args.audit_games
        self.seed = 0x50726F62
        self.rules, self.profile = args.rules, args.profile
        self.precision = args.precision
        base = args.output.parent / 'game-reviews'
        base.mkdir(parents=True, exist_ok=True)
        self.halt = base / 'HALT.json'
        if self.halt.exists():
            raise RuntimeError(f'Unresolved training game-review alert: {self.halt}')
        self.directory = Path(tempfile.mkdtemp(prefix='attempt-', dir=base))
        self.last_step = None
        self.last_scheduled_step = None
        self.previous_critical = set()

    def check(self, network, paths, held_out, step, *, boundary=False):
        if self.last_step == step or (not boundary and step % self.interval):
            return
        from selfplay import greedy_probe_games
        from training_audit import sample_training_records, summarize_traces

        if self.last_step is None and step:
            # A new scheduler slice can resume between two review boundaries.
            previous = ((step - 1) // self.interval) * self.interval
            matches = self.directory.parent.glob(f'attempt-*/step-{previous:09d}/review.json')
            for path in sorted(matches, key=lambda p: p.stat().st_mtime_ns, reverse=True):
                prior = json.loads(path.read_text(encoding='utf-8'))
                if (prior['rules'], prior['profile'], prior['probe_seed'], prior['review_every_updates'],
                        prior['optimizer_updates']) == (self.rules, self.profile, self.seed, self.interval, previous):
                    self.last_scheduled_step = previous
                    self.previous_critical = set(prior['critical_flags'])
                    break

        torch = _torch()
        device = next(network.parameters()).device

        def choose_moves(boards, players, masks, last_moves):
            features = torch.from_numpy(encode_positions(boards, players, masks, last_moves)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=self.precision == 'bf16'):
                logits, _ = network(features)
            if not torch.isfinite(logits).all().item():
                raise ValueError('Live audit model produced nonfinite policy logits.')
            legal = torch.from_numpy(masks).to(device)
            return logits.masked_fill(~legal, -torch.inf).argmax(dim=1).cpu().tolist()

        corpus = sample_training_records(paths, held_out, self.rules, step, self.count)
        was_training = network.training
        try:
            network.eval()
            with torch.inference_mode():
                probes = greedy_probe_games(self.rules, self.seed, self.count, choose_moves)
        finally:
            network.train(was_training)
        step_dir = self.directory / f'step-{step:09d}'
        step_dir.mkdir()
        groups = {'fit_corpus': corpus, 'live_model': probes}
        summaries, critical = {}, set()
        for label, traces in groups.items():
            summary = summarize_traces(traces)
            summaries[label] = summary
            critical.update(f'{label}:{flag}' for flag in summary['critical_flags'])
            # A collection for SGF viewers, and one native full record for the desktop replay.
            (step_dir / f'{label}.sgf').write_text('\n'.join(t['sgf'] for t in traces), encoding='utf-8')
        (step_dir / 'live-example.gobang.json').write_text(
            json.dumps(probes[0]['record'], ensure_ascii=False), encoding='utf-8')
        fit_example = next((trace['record'] for trace in corpus if trace.get('record')), None)
        if fit_example is not None:
            (step_dir / 'fit-example.gobang.json').write_text(
                json.dumps(fit_example, ensure_ascii=False), encoding='utf-8')
        scheduled = step % self.interval == 0
        consecutive = scheduled and self.last_scheduled_step == step - self.interval
        repeated = sorted(self.previous_critical.intersection(critical)) if consecutive else []
        report = {'event': 'game_review', 'rules': self.rules, 'profile': self.profile,
                  'optimizer_updates': step, 'review_every_updates': self.interval, 'probe_seed': self.seed,
                  'probe_method': 'fixed legal openings, greedy legal policy for both colors, no tree search',
                  'summaries': summaries, 'games': groups, 'critical_flags': sorted(critical),
                  'repeated_critical_flags': repeated}
        with _atomic_output(step_dir / 'review.json') as staged:
            staged.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        print(json.dumps({'event': 'game_review', 'optimizer_updates': step,
                          'path': str(step_dir / 'review.json'), 'critical_flags': sorted(critical),
                          'warnings': {k: v['flags'] for k, v in summaries.items()}}), flush=True)
        if repeated:
            with _atomic_output(step_dir / 'flagged-weights.pt') as staged:
                torch.save({'model': network.state_dict(), 'metadata': artifact_metadata(self.rules, self.profile),
                            'optimizer_updates': step, 'critical_flags': repeated}, staged)
            with _atomic_output(self.halt) as staged:
                staged.write_text(json.dumps({'report': str(step_dir / 'review.json'),
                                              'optimizer_updates': step, 'flags': repeated}), encoding='utf-8')
            raise RuntimeError(f'Repeated game-review alert at optimizer step {step}: {repeated}. See {step_dir}.')
        self.last_step = step
        if scheduled:
            self.last_scheduled_step, self.previous_critical = step, critical


def _epoch(torch, network, optimizer, batches, device, transform_rng=None, precision='fp32', *,
           peak=None, schedule=None, optimizer_updates=0, epoch=None, log_every_updates=0, fit_interval=None,
           review_update=None):
    training = optimizer is not None
    network.train(training)
    started = time.perf_counter()
    count = 0
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    grad_clip = schedule['grad_clip'] if schedule is not None else 0
    if grad_clip:
        grad_norm_peak = torch.zeros((), device=device)
        clipped_updates = torch.zeros((), device=device, dtype=torch.int64)
    with torch.set_grad_enabled(training):
        for batch in batches:
            features = _features(batch)
            policy = batch['policies']
            if training:
                features, policy = augment(features, policy, int(transform_rng.integers(8)))
                optimizer.zero_grad(set_to_none=True)
            inputs = torch.from_numpy(features).to(device)
            targets = torch.from_numpy(policy).to(device)
            outcomes = torch.from_numpy(batch['outcomes']).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=training and precision == 'bf16'):
                policy_logits, wdl_logits = network(inputs)
            policy_logits, wdl_logits = policy_logits.float(), wdl_logits.float()
            legal = inputs[:, 4].reshape(-1, POLICY_SIZE).bool()
            masked = policy_logits.masked_fill(~legal, -torch.inf)
            policy_log_prob = torch.log_softmax(masked, dim=1).masked_fill(~legal, 0)
            policy_loss = -(targets * policy_log_prob).sum(dim=1).mean()
            wdl_loss = torch.nn.functional.cross_entropy(wdl_logits, outcomes)
            if training:
                rate = rate_for_update(peak, schedule, optimizer_updates)
                for group in optimizer.param_groups:
                    group['lr'] = rate
                (policy_loss + wdl_loss).backward()
                if grad_clip:
                    norm = torch.nn.utils.clip_grad_norm_(network.parameters(), grad_clip, error_if_nonfinite=True)
                    grad_norm_peak = torch.maximum(grad_norm_peak, norm)
                    clipped_updates += norm > grad_clip
                optimizer.step()
                optimizer_updates += 1
                if review_update is not None:
                    review_update(optimizer_updates)
            predicted = masked.detach().argmax(1, keepdim=True)
            count_policy = (predicted.squeeze(1) == targets.argmax(1)).sum()
            count_policy_any_max = (targets.gather(1, predicted) == targets.amax(1, keepdim=True)).sum()
            count_wdl = (wdl_logits.detach().argmax(1) == outcomes).sum()
            totals += torch.stack((policy_loss.detach() * len(features), wdl_loss.detach() * len(features),
                                   count_policy, count_wdl, count_policy_any_max))
            count += len(features)
            if training and log_every_updates and optimizer_updates % log_every_updates == 0:
                progress_policy_loss, progress_wdl_loss = (totals[:2] / count).tolist()
                progress = {'event': 'train_progress', 'epoch': epoch, 'optimizer_updates': optimizer_updates,
                            'positions': count, 'policy_loss': progress_policy_loss, 'wdl_loss': progress_wdl_loss,
                            'learning_rate': rate, 'elapsed_seconds': time.perf_counter() - started}
                if fit_interval is not None:
                    progress['fit_interval'] = fit_interval
                print(json.dumps(progress), flush=True)
    policy_loss, wdl_loss, policy_accuracy, wdl_accuracy, policy_any_max_accuracy = (totals / count).tolist()
    if not np.isfinite([policy_loss, wdl_loss]).all():
        raise ValueError('Training produced non-finite losses.')
    elapsed = time.perf_counter() - started
    stats = {'positions': count, 'policy_loss': policy_loss, 'wdl_loss': wdl_loss,
             'policy_top1_target_argmax_accuracy': policy_accuracy,
             'policy_top1_any_target_max_accuracy': policy_any_max_accuracy, 'wdl_accuracy': wdl_accuracy,
             'elapsed_seconds': elapsed, 'positions_per_second': count / elapsed}
    if grad_clip:
        stats.update(grad_norm_peak_before_clip=float(grad_norm_peak.item()),
                     grad_clip_updates=int(clipped_updates.item()))
    return stats, optimizer_updates


@contextmanager
def _atomic_output(path, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.stem}-', suffix=path.suffix,
                                     delete=False) as handle:
        staged = Path(handle.name)
    try:
        yield staged
        if replace:
            os.replace(staged, path)
        else:
            # Publish the first complete file without clobbering a concurrent run.
            os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def fit(args):
    torch = _torch()
    if (args.batch_size < 1 or args.shuffle_buffer < args.batch_size or args.epochs < 1
            or args.cpu_threads < 1 or not 0 <= args.seed < 2 ** 32):
        raise ValueError('Expected positive epochs, batch size and threads, a 32-bit seed, '
                         'and a shuffle buffer at least as large as one batch.')
    log_every_updates = getattr(args, 'log_every_updates', 0)
    max_fit_seconds = getattr(args, 'max_fit_seconds', 0)
    if log_every_updates < 0:
        raise ValueError('The progress log interval must be nonnegative.')
    audit_every = getattr(args, 'audit_every_updates', 0)
    if audit_every < 0 or (audit_every and getattr(args, 'audit_games', 16) < 1):
        raise ValueError('Expected a nonnegative game-review interval and a positive sample count.')
    if not math.isfinite(max_fit_seconds) or max_fit_seconds < 0:
        raise ValueError('The soft fit time budget must be finite and nonnegative.')
    metadata = artifact_metadata(args.rules, args.profile)
    source = args.resume or args.initialize_from
    checkpoint = torch.load(source, map_location='cpu', weights_only=True) if source else None
    if checkpoint is not None:
        validate_metadata(checkpoint['metadata'], args.rules, args.profile)
    prior = checkpoint['settings'] if args.resume else None
    virtual_shards = getattr(args, 'virtual_epoch_shards', None)
    if virtual_shards is None:
        virtual_shards = (prior or {}).get('virtual_epoch_shards', 0)
    if virtual_shards < 0:
        raise ValueError('The virtual epoch shard count must be nonnegative.')
    peak, schedule = _training_schedule(args, prior)
    activation_checkpoint = (args.activation_checkpoint if args.activation_checkpoint is not None
                             else (prior or {}).get('activation_checkpoint', False))
    initialization = 'checkpoint' if source else STABLE_INITIALIZATION
    if prior is not None:
        initialization = prior.get('initialization', 'legacy-checkpoint')
    paths = _input_paths(args.data)
    descriptions = _describe_shards(paths, args.rules)
    games = set().union(*(ids for _, ids, _, _ in descriptions))
    seeds = _generation_seeds(descriptions)
    previous_seeds = (checkpoint.get('training_generation_seeds', checkpoint['settings'].get('generation_seeds'))
                      if checkpoint is not None else [])
    validation_inputs = getattr(args, 'validation_data', None)
    if validation_inputs:
        valid_paths, validation, validation_seeds = _external_validation(validation_inputs, args.rules, games,
                                                                         seeds, previous_seeds)
        held_out, fit_paths, validation_fraction = None, paths, None
    else:
        if prior is not None and 'validation_data_hashes' in prior:
            raise ValueError('Resume requires the original --validation-data shards.')
        validation_fraction = args.validation_fraction
        validation = validation_games(list(games), args.seed, validation_fraction)
        held_out = set(validation)
        fit_paths = [path for path, ids, _, _ in descriptions if not ids.issubset(held_out)]
        valid_paths = [path for path, ids, _, _ in descriptions if not ids.isdisjoint(held_out)]
    intervals_per_epoch = math.ceil(len(fit_paths) / virtual_shards) if virtual_shards else 1
    total_intervals = args.epochs * intervals_per_epoch
    settings = {'seed': args.seed, 'batch_size': args.batch_size, 'learning_rate': peak,
                'precision': args.precision,
                'shuffle_buffer': args.shuffle_buffer, 'batching': 'window-v1',
                'validation_fraction': validation_fraction, 'data_hashes': [_sha256(path) for path in paths],
                'generation_seeds': seeds}
    if validation_inputs:
        settings.update(validation_data_hashes=[_sha256(path) for path in valid_paths],
                        validation_generation_seeds=validation_seeds,
                        validation_game_ids_sha256=hashlib.sha256('\n'.join(validation).encode()).hexdigest())
    if virtual_shards:
        settings.update(virtual_epoch_shards=virtual_shards, fit_intervals_per_epoch=intervals_per_epoch)
    if schedule is not None:
        settings.update(optimizer_schedule=schedule, initialization=initialization)
    if activation_checkpoint:
        settings['activation_checkpoint'] = True
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = _device(torch, args.device)
    _configure_precision(torch, device, args.precision)
    if activation_checkpoint and device.type != 'cuda':
        raise ValueError('Activation checkpointing is supported for CUDA training.')
    network = build_network(args.profile).to(device)
    network.activation_checkpoint = activation_checkpoint
    optimizer = torch.optim.AdamW(network.parameters(), lr=peak)
    start, optimizer_updates = 0, 0
    initial_hash = None
    training_seeds = settings['generation_seeds']
    if checkpoint is not None:
        network.load_state_dict(checkpoint['model'])
        if args.resume:
            if checkpoint['settings'] != settings or checkpoint['validation_games'] != validation:
                raise ValueError('Resume requires the original data shards, split and training settings.')
            if virtual_shards:
                start = checkpoint.get('fit_interval')
                if type(start) is not int or start < 1 or start // intervals_per_epoch != checkpoint['epoch']:
                    raise ValueError('Virtual epoch checkpoint contains an invalid completed interval.')
            else:
                start = checkpoint['epoch']
            if start >= total_intervals:
                raise ValueError('--epochs counts total corpus passes and must exceed the checkpoint progress.')
            optimizer.load_state_dict(checkpoint['optimizer'])
            if 'optimizer_updates' in checkpoint:
                optimizer_updates = checkpoint['optimizer_updates']
            elif schedule is None and not virtual_shards:
                optimizer_updates = start * math.ceil(checkpoint['metrics']['train']['positions'] / args.batch_size)
            else:
                raise ValueError('Checkpoint is missing its optimizer update count.')
            initial_hash = checkpoint.get('initial_checkpoint_sha256')
            training_seeds = previous_seeds
        else:
            initial_hash = _sha256(source)
            training_seeds = (sorted(set(training_seeds).union(previous_seeds))
                              if training_seeds is not None and previous_seeds is not None else None)
        del checkpoint
    configuration = {'event': 'configuration', 'device': str(device),
                     'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
                     'cuda_version': torch.version.cuda, 'cpu_threads': args.cpu_threads,
                     'parameters': sum(p.numel() for p in network.parameters()),
                     'rules': args.rules, 'profile': args.profile, 'validation_games': len(validation),
                     'train_games': len(games) - len(held_out or ()), 'shards': len(paths),
                     'shuffle_buffer': args.shuffle_buffer, 'initial_checkpoint_sha256': initial_hash,
                     'torch': str(torch.__version__), 'numpy': np.__version__, 'seed': args.seed,
                     'precision': args.precision, 'epochs_total': args.epochs, 'batch_size': args.batch_size,
                     'peak_learning_rate': peak, 'optimizer_schedule': schedule,
                     'activation_checkpoint': activation_checkpoint, 'initialization': initialization,
                     'validation_fraction': validation_fraction}
    if validation_inputs:
        configuration.update(validation_source='independent', validation_shards=len(valid_paths),
                             validation_generation_seeds=validation_seeds,
                             validation_game_ids_sha256=settings['validation_game_ids_sha256'])
    if virtual_shards:
        configuration.update(virtual_epoch_shards=virtual_shards, fit_intervals_per_epoch=intervals_per_epoch,
                             fit_intervals_total=total_intervals, completed_fit_intervals=start)
    review = TrainingGameReview(args) if audit_every else None
    if review:
        configuration.update(audit_every_updates=review.interval, audit_games_per_group=review.count,
                             audit_directory=str(review.directory))
    print(json.dumps(configuration), flush=True)
    fit_started = time.perf_counter()
    longest_interval_seconds = 0.0
    for interval in range(start, total_intervals):
        epoch, segment = divmod(interval, intervals_per_epoch)
        if max_fit_seconds and interval > start:
            duration = time.perf_counter() - fit_started
            estimate = longest_interval_seconds * 1.15
            if duration + estimate > max_fit_seconds:
                stop = {'event': 'fit_budget_stop', 'completed_epoch': epoch, 'next_epoch': epoch + 1,
                        'optimizer_updates': optimizer_updates, 'elapsed_seconds': duration,
                        'max_fit_seconds': max_fit_seconds}
                if virtual_shards:
                    stop.update(completed_fit_intervals=interval, next_fit_interval=interval + 1,
                                estimated_next_fit_interval_seconds=estimate)
                else:
                    stop['estimated_next_epoch_seconds'] = estimate
                print(json.dumps(stop), flush=True)
                break
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        interval_paths = _fit_interval_paths(fit_paths, args.seed, epoch, segment, virtual_shards)
        review_update = None
        if review:
            review_update = partial(review.check, network, interval_paths, held_out)
            if interval == start:
                review_update(optimizer_updates, boundary=True)
        sampler, transform = np.random.SeedSequence(args.seed, spawn_key=(interval,)).spawn(2)
        training = iter_batches(interval_paths, args.rules, args.batch_size, args.shuffle_buffer,
                                held_out=held_out, rng=np.random.default_rng(sampler))
        train_stats, optimizer_updates = _epoch(
            torch, network, optimizer, training, device, np.random.default_rng(transform), args.precision,
            peak=peak, schedule=schedule, optimizer_updates=optimizer_updates, epoch=epoch + 1,
            log_every_updates=log_every_updates, fit_interval=interval + 1 if virtual_shards else None,
            review_update=review_update,
        )
        completed_passes = (interval + 1) // intervals_per_epoch
        validation_stats = None
        if completed_passes > epoch:
            evaluation = iter_batches(valid_paths, args.rules, args.batch_size, args.shuffle_buffer, held_out=held_out)
            validation_stats, _ = _epoch(torch, network, None, evaluation, device)
        elapsed = time.perf_counter() - started
        evaluated_positions = validation_stats['positions'] if validation_stats is not None else 0
        metrics = {'event': 'epoch', 'epoch': epoch + 1, 'train': train_stats, 'validation': validation_stats,
                   'optimizer_updates': optimizer_updates,
                   'elapsed_seconds': elapsed,
                   'positions_per_second': (train_stats['positions'] + evaluated_positions) / elapsed,
                   'learning_rate': optimizer.param_groups[0]['lr']}
        if virtual_shards:
            metrics.update(event='fit_interval', fit_interval=interval + 1, epoch_segment=segment + 1,
                           fit_intervals_per_epoch=intervals_per_epoch, completed_corpus_passes=completed_passes,
                           shards_this_interval=len(interval_paths))
        if device.type == 'cuda':
            metrics.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                           cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        writing = time.perf_counter()
        snapshot = {'model': network.state_dict(), 'optimizer': optimizer.state_dict(),
                    'epoch': completed_passes, 'metadata': metadata, 'metrics': metrics,
                    'optimizer_updates': optimizer_updates,
                    'settings': settings, 'validation_games': validation,
                    'initial_checkpoint_sha256': initial_hash, 'training_generation_seeds': training_seeds}
        if virtual_shards:
            snapshot['fit_interval'] = interval + 1
        with _atomic_output(args.output, replace=interval > start) as staged:
            torch.save(snapshot, staged)
        metrics.update(checkpoint_seconds=time.perf_counter() - writing,
                       total_elapsed_seconds=time.perf_counter() - started)
        longest_interval_seconds = max(longest_interval_seconds, metrics['total_elapsed_seconds'])
        print(json.dumps(metrics), flush=True)
    if review:
        review_update(optimizer_updates, boundary=True)


def fit_temperature(logits, outcomes) -> float:
    """Minimize held-out NLL by bisection in inverse temperature (a convex coordinate)."""
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - values.max(axis=1, keepdims=True)
    targets = shifted[np.arange(len(outcomes)), outcomes]
    lo, hi = (1.0 / bound for bound in reversed(TEMPERATURE_RANGE))

    def slope(scale):
        weights = np.exp(shifted * scale)
        expected = (weights * shifted).sum(axis=1) / weights.sum(axis=1)
        return (expected - targets).mean()

    if abs(slope(1.0)) < 1e-12:
        return 1.0
    for _ in range(36):
        mid = (lo + hi) / 2
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 2.0 / (lo + hi)


def wdl_metrics(probabilities, outcomes, bins=10) -> dict:
    count = len(outcomes)
    if count == 0:
        return {'positions': 0}
    targets = np.eye(len(WDL_CLASSES))[outcomes]
    selected = probabilities[np.arange(count), outcomes]
    nll = -np.log(np.maximum(selected, np.finfo(np.float64).tiny)).mean()
    brier = np.square(probabilities - targets).sum(axis=1).mean()
    reliability = {}
    ece = []
    for index, outcome in enumerate(WDL_CLASSES):
        confidence, observed = probabilities[:, index], targets[:, index]
        groups = np.minimum((confidence * bins).astype(int), bins - 1)
        counts = np.bincount(groups, minlength=bins)
        confidence_sum = np.bincount(groups, weights=confidence, minlength=bins)
        observed_sum = np.bincount(groups, weights=observed, minlength=bins)
        reliability[outcome] = [
            {'positions': int(size), 'predicted': float(confidence_sum[i] / size) if size else None,
             'observed': float(observed_sum[i] / size) if size else None}
            for i, size in enumerate(counts)
        ]
        ece.append(np.abs(confidence_sum - observed_sum).sum() / count)
    return {'positions': count, 'outcomes': np.bincount(outcomes, minlength=len(WDL_CLASSES)).tolist(),
            'nll': float(nll), 'brier': float(brier), 'macro_ece': float(np.mean(ece)),
            'reliability': reliability}


def calibration_groups(calibration, testing, training_seeds, minimum_games):
    if not training_seeds or any(spec is None for _, _, _, spec in [*calibration, *testing]):
        raise ValueError('Calibration requires recorded self-play generation seeds for all model and held-out data.')
    fit_seeds = {spec['seed'] for _, _, _, spec in calibration}
    test_seeds = {spec['seed'] for _, _, _, spec in testing}
    if fit_seeds & test_seeds or (fit_seeds | test_seeds).intersection(training_seeds):
        raise ValueError('Training, calibration fitting and calibration testing must use disjoint generation seeds.')
    for descriptions in (calibration, testing):
        if len(set().union(*(games for _, games, _, _ in descriptions))) < minimum_games:
            raise ValueError(f'Calibration fitting and testing each need {minimum_games} distinct games.')
    provenance = {'seed', 'start_game', 'stop_game'}
    reference = {key: value for key, value in calibration[0][3].items() if key not in provenance}
    if any({key: value for key, value in spec.items() if key not in provenance} != reference
           for _, _, _, spec in [*calibration, *testing]):
        raise ValueError('Held-out fitting and testing must use the same generator and opponent/search settings.')
    return sorted(fit_seeds), sorted(test_seeds), reference


def _predict_wdl(torch, network, descriptions, rules, batch_size, device):
    count = sum(rows for _, _, rows, _ in descriptions)
    logits = np.empty((count, len(WDL_CLASSES)), dtype=np.float32)
    outcomes = np.empty(count, dtype=np.uint8)
    phase = np.empty(count, dtype=np.uint8)
    paths = [path for path, _, _, _ in descriptions]
    offset = 0
    with torch.inference_mode():
        for batch in iter_batches(paths, rules, batch_size, batch_size):
            features = torch.from_numpy(_features(batch)).to(device)
            _, values = network(features)
            end = offset + len(features)
            logits[offset:end] = values.cpu().numpy()
            outcomes[offset:end] = batch['outcomes']
            placed = np.count_nonzero(batch['boards'], axis=(1, 2))
            phase[offset:end] = np.searchsorted(PHASE_BOUNDS, placed, side='right')
            offset = end
    if not np.isfinite(logits).all():
        raise ValueError('The checkpoint emitted non-finite WDL logits.')
    return logits, outcomes, phase


def calibrate(args):
    if args.batch_size < 1 or args.cpu_threads < 1 or args.minimum_games < 1:
        raise ValueError('Expected positive batch size, CPU threads and minimum held-out games.')
    torch = _torch()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    metadata = dict(checkpoint['metadata'])
    rules, profile = metadata.get('rules'), metadata.get('profile')
    validate_metadata(metadata, rules, profile)
    calibration = _describe_shards(_input_paths(args.calibration_data), rules)
    testing = _describe_shards(_input_paths(args.test_data), rules)
    training_seeds = checkpoint.get('training_generation_seeds', checkpoint['settings'].get('generation_seeds'))
    fit_seeds, test_seeds, domain = calibration_groups(calibration, testing, training_seeds, args.minimum_games)
    device = _device(torch, args.device)
    torch.set_num_threads(args.cpu_threads)
    network = build_network(profile).to(device).eval()
    network.load_state_dict(checkpoint['model'])
    fitting_logits, fitting_outcomes, _ = _predict_wdl(torch, network, calibration, rules, args.batch_size, device)
    temperature = fit_temperature(fitting_logits, fitting_outcomes)
    # Laplace smoothing keeps a calibration-set prior finite if an outcome is rare.
    frequencies = np.bincount(fitting_outcomes, minlength=len(WDL_CLASSES)) + 1
    logits, outcomes, phase = _predict_wdl(torch, network, testing, rules, args.batch_size, device)
    before = wdl_probabilities(logits)
    after = wdl_probabilities(logits, temperature)
    prior = np.broadcast_to(frequencies / frequencies.sum(), after.shape)
    raw, calibrated, baseline = (wdl_metrics(values, outcomes) for values in (before, after, prior))
    accepted = (all(raw['outcomes']) and all(frequencies > 1)
                and calibrated['nll'] < min(raw['nll'], baseline['nll'])
                and calibrated['brier'] < min(raw['brier'], baseline['brier'])
                and calibrated['macro_ece'] <= raw['macro_ece'])
    sets = {'calibration': {'seeds': fit_seeds, 'shards_sha256': [_sha256(p) for p, _, _, _ in calibration],
                            'games': len(set().union(*(games for _, games, _, _ in calibration))),
                            'positions': len(fitting_outcomes), 'outcomes': (frequencies - 1).tolist()},
            'test': {'seeds': test_seeds, 'shards_sha256': [_sha256(p) for p, _, _, _ in testing],
                     'games': len(set().union(*(games for _, games, _, _ in testing))),
                     'positions': len(outcomes)}}
    report = {'schema': 'gomoku-wdl-calibration-v1', 'checkpoint_sha256': _sha256(args.checkpoint),
              'rules': rules, 'profile': profile, 'temperature': temperature, 'accepted': bool(accepted),
              'gate': ('All outcomes appear in both held-out sets; calibrated NLL and multiclass Brier are '
                       'lower than both raw and calibration-frequency priors; macro ECE does not increase.'),
              'domain': domain, 'training_seeds': training_seeds, 'sets': sets, 'reliability_bins': 10,
              'phase_stone_count_boundaries': [0, *PHASE_BOUNDS, BOARD_SIZE * BOARD_SIZE],
              'overall': {'before': raw, 'after': calibrated, 'prior': baseline},
              'phase': {name: {'before': wdl_metrics(before[phase == index], outcomes[phase == index]),
                               'after': wdl_metrics(after[phase == index], outcomes[phase == index])}
                        for index, name in enumerate(('opening', 'middle', 'late'))}}
    content = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    with _atomic_output(args.output) as staged:
        staged.write_bytes(content)
    if accepted and args.calibrated_checkpoint:
        metadata.update(calibration='temperature-scaled', wdl_temperature=str(temperature),
                        calibration_report_sha256=hashlib.sha256(content).hexdigest())
        checkpoint['metadata'] = validate_metadata(metadata, rules, profile)
        with _atomic_output(args.calibrated_checkpoint) as staged:
            torch.save(checkpoint, staged)
    print(json.dumps({'temperature': temperature, 'accepted': bool(accepted), 'report': str(args.output),
                      'test_nll_before': raw['nll'], 'test_nll_after': calibrated['nll'],
                      'test_brier_before': raw['brier'], 'test_brier_after': calibrated['brier']}), flush=True)
    return 3 if args.calibrated_checkpoint and not accepted else 0


def export(args):
    torch = _torch()
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError('ONNX export requires the optional onnx and onnxruntime packages.') from exc
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    metadata = dict(checkpoint['metadata'])
    validate_metadata(metadata, metadata.get('rules'), metadata.get('profile'))
    metadata['checkpoint_sha256'] = _sha256(args.checkpoint)
    network = build_network(metadata['profile'])
    network.load_state_dict(checkpoint['model'])
    network.eval()
    torch.set_num_threads(1)
    boards = np.zeros((2, BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    boards[1, 7, 6], boards[1, 8, 6] = 1, -1
    players = np.array([1, 1])
    last_moves = np.array([[-1, -1], [8, 6]])
    masks = (boards == 0).reshape(-1, POLICY_SIZE)
    features = torch.from_numpy(encode_positions(boards, players, masks, last_moves))
    outputs = ['policy_logits', 'wdl_logits']
    with _atomic_output(args.output) as staged, torch.inference_mode():
        options = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(network, (features,), str(staged), input_names=['features'], output_names=outputs,
                          dynamic_axes={key: {0: 'batch'} for key in ['features', *outputs]},
                          opset_version=17, **options)
        graph = onnx.load(str(staged))
        onnx.helper.set_model_props(graph, metadata)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(staged))
        runner = OnnxModel(staged, metadata['rules'], metadata['profile'])
        policy_logits, wdl_logits = (tensor.numpy() for tensor in network(features))
        batch_policy, batch_wdl = runner.predict_batch(boards, players, masks, last_moves)
        for index, board in enumerate(boards):
            expected = normalize_predictions(policy_logits[index], wdl_logits[index], masks[index],
                                             temperature=model_temperature(metadata))
            single = runner.predict(board, players[index], masks[index], last_moves[index])
            batch = (batch_policy[index], batch_wdl[index])
            for actual in (single, batch):
                for observed, reference in zip(actual, expected):
                    np.testing.assert_allclose(observed, reference, rtol=2e-4, atol=2e-6)
        del runner
    print(json.dumps({'rules': metadata['rules'], 'profile': metadata['profile'],
                      'parity_positions': len(boards), 'output': str(args.output)}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command', required=True)
    train_parser = command.add_parser('fit', help='Fit or resume a rule-specific PyTorch checkpoint.')
    train_parser.add_argument('--data', nargs='+', required=True, help='Game-grouped NPZ shards or shard directories.')
    train_parser.add_argument('--audit-every-updates', type=int, default=0,
                              help='Inspect real games and live model play every N optimizer updates (0 disables).')
    train_parser.add_argument('--audit-games', type=int, default=16,
                              help='Number of real fit games and separate full model games per review.')
    train_parser.add_argument('--validation-data', nargs='+', metavar='NPZ_OR_DIR',
                              help='Independent seeded NPZ validation shards or directories. Train on all --data games.')
    train_parser.add_argument('--rules', choices=RULES, required=True)
    train_parser.add_argument('--profile', choices=tuple(PROFILES), required=True)
    train_parser.add_argument('--log-every-updates', type=int, default=0,
                              help='Report running training loss after this many optimizer updates (0 disables).')
    train_parser.add_argument('--max-fit-seconds', type=float, default=0,
                              help='Soft time budget between fit intervals, after always attempting one (0 disables).')
    train_parser.add_argument('--virtual-epoch-shards', type=int, metavar='N',
                              help='Save after windows of up to N training shards. --epochs still counts full corpus passes.')
    train_parser.add_argument('--output', required=True, type=Path, help='New .pt checkpoint path.')
    initialization = train_parser.add_mutually_exclusive_group()
    initialization.add_argument('--resume', type=Path, help='Continue an existing .pt run on the original data.')
    initialization.add_argument('--initialize-from', type=Path,
                                help='Start a new run with weights from a matching .pt model.')
    train_parser.add_argument('--epochs', type=int, default=1, help='Total full corpus passes, including resumed passes.')
    train_parser.add_argument('--batch-size', type=int, default=256)
    train_parser.add_argument('--shuffle-buffer', type=int, default=4096,
                              help='Maximum number of compact positions held for cross-shard shuffling.')
    train_parser.add_argument('--validation-fraction', type=float, default=0.1)
    train_parser.add_argument('--seed', type=int, default=1)
    train_parser.add_argument('--learning-rate', type=float,
                              help='Peak LR. Defaults to 1e-4 for large/refined/max and 3e-4 for light/pilot.')
    train_parser.add_argument('--warmup-steps', type=int, help='Linear warmup in optimizer updates (default 64).')
    train_parser.add_argument('--decay-steps', type=int,
                              help='Cosine decay updates after warmup (default 20000; 0 disables decay).')
    train_parser.add_argument('--min-lr-ratio', type=float, help='Decay floor as a fraction of peak LR (default .10).')
    train_parser.add_argument('--grad-clip', type=float, help='Global gradient norm cap (default 1; 0 disables).')
    train_parser.add_argument('--activation-checkpoint', action=argparse.BooleanOptionalAction, default=None,
                              help='Recompute residual stages during CUDA training to reduce activation memory.')
    train_parser.add_argument('--device', default='auto', help='PyTorch device, e.g. cpu, cuda or cuda:0.')
    train_parser.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32',
                              help='Training forward precision. BF16 requires an Ampere-or-newer CUDA GPU.')
    train_parser.add_argument('--cpu-threads', type=int, default=2)
    export_parser = command.add_parser('export', help='Export an ONNX graph and verify CPU inference parity.')
    export_parser.add_argument('--checkpoint', required=True, type=Path)
    export_parser.add_argument('--output', required=True, type=Path, help='New .onnx model path.')
    calibration = command.add_parser('calibrate', help='Fit and assess WDL calibration on disjoint seed groups.')
    calibration.add_argument('--checkpoint', required=True, type=Path)
    calibration.add_argument('--calibration-data', nargs='+', required=True, help='Held-out shards to fit temperature.')
    calibration.add_argument('--test-data', nargs='+', required=True, help='Independent held-out evaluation shards.')
    calibration.add_argument('--output', required=True, type=Path, help='New .json calibration report path.')
    calibration.add_argument('--calibrated-checkpoint', type=Path,
                             help='New .pt path; written only if the held-out gate passes (otherwise exit 3).')
    calibration.add_argument('--minimum-games', type=int, default=100, help='Minimum games in each held-out set.')
    calibration.add_argument('--batch-size', type=int, default=256)
    calibration.add_argument('--device', default='auto')
    calibration.add_argument('--cpu-threads', type=int, default=2)
    args = parser.parse_args(argv)
    suffix = {'fit': '.pt', 'export': '.onnx', 'calibrate': '.json'}[args.command]
    if args.output.suffix.lower() != suffix or args.output.exists():
        parser.error(f'--output must be a new {suffix} path.')
    calibrated = getattr(args, 'calibrated_checkpoint', None)
    if calibrated and (calibrated.suffix.lower() != '.pt' or calibrated.exists()):
        parser.error('--calibrated-checkpoint must be a new .pt path.')
    try:
        return {'fit': fit, 'export': export, 'calibrate': calibrate}[args.command](args) or 0
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
