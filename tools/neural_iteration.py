"""Run two resumable, native-record Renju neural self-play and fit generations."""

import argparse
from dataclasses import asdict, dataclass, replace
import fcntl
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from model import validate_metadata
from selfplay import (NATIVE_GAME_RECORD_SCHEMA, SearchSettings, generate_shards, _arena_pair, _hash_file, _load_model, _opening_sha256,
                      _paired_bootstrap_ci95, _read_opening_index, _training_openings, _unseen_arena_openings)
from train import DATA_COLUMNS, _atomic_output
from training_audit import _native_records, sample_training_records, summarize_traces


RULES = 'renju'
CAST = {'ultra': ('runs/bootstrap100-v6-12h/renju/ultra/fit/model.pt',
                  '9dd4d6e6269f42b1b8efff14195f0a6b0838f4d2d6217828fe57ab97899374d3'),
        'light': ('runs/g0-20k-v4/renju/light/fit/model.pt',
                  '55d45d1a55cc08ccf701525f737adbe211e578a57f633217fea19ad4f243ffc3')}


@dataclass(frozen=True)
class Protocol:
    profile: str
    provider: str
    precision: str
    games_per_generation: int
    validation_games: int
    replay_games: int
    shard_games: int
    simulations: int
    leaf_batch: int
    fit_batch: int
    fit_epochs: int
    fit_interval_shards: int
    audit_games: int
    audit_every: int
    fit_seed: int
    generation_seeds: tuple
    validation_seed: int
    learning_rate: float


PROTOCOLS = {
    'fixture': Protocol('light', 'cpu', 'fp32', 4, 4, 2, 2, 8, 4, 16, 1, 1, 3, 2, 202659001,
                        (202659011, 202659012), 202659019, 1e-4),
    'ultra': Protocol('ultra', 'cuda', 'bf16', 128, 32, 32, 16, 64, 8, 64, 2, 2, 16, 24, 202659100,
                      (202659101, 202659102), 202659199, 1e-5),
}
SCALE_DEFAULT = (1024, 1024, 2048)
SCALE_SEED = 202661200
SCALE_OPENING_INDEX_SHA = '57edd460658e00203f5c803826bcddfc8f40ec8e566f8968ac051944818292d4'
SHARD_OPENING_AUDIT_SCHEMA = 'gomoku-renju-native-shard-opening-v1'


class Paused(RuntimeError):
    """The current invocation reached its intentional duration or fit-slice budget."""


def emit(event, **information):
    print(json.dumps({'event': event, **information}, allow_nan=False), flush=True)


def seal_json(path, value):
    content = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f'Sealed immutable evidence changed: {path}')
        return
    with _atomic_output(path) as temporary:
        temporary.write_text(content, encoding='utf-8')


def checked_checkpoint(path, profile):
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    validate_metadata(state['metadata'], RULES, profile)
    return {name: state[name] for name in ('epoch', 'fit_interval', 'optimizer_updates', 'settings', 'metrics',
                                           'initial_checkpoint_sha256', 'training_generation_seeds') if name in state}


def execute(command, log, deadline):
    remaining = deadline - time.monotonic()
    if remaining < 30:
        raise Paused('Insufficient time to start another compute stage.')
    emit('stage_started', log=str(log), remaining_budget_seconds=int(remaining), command=command)
    with log.open('xb') as stream:
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as child:
            try:
                code = child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                raise Paused(f'Budget reached, keeping completed shard/checkpoint outputs from {log.name}.') from None
    if code:
        raise RuntimeError(f'Compute stage exited {code}; complete earlier outputs remain. Read {log}')


def prepare_replay(project, root, protocol):
    replay = root / 'replay'
    replay.mkdir(exist_ok=True)
    directory = project / 'data/expansion-v2/anchor/renju/fit'
    corpus = sorted(directory.glob('*.npz'))
    if len(corpus) != 1045:
        raise ValueError('Expected 1,045 source shards from the certified 90k fitting partition.')
    target = replay / 'anchor-fit-replay.npz'
    rng = np.random.default_rng(protocol.fit_seed)
    for index in rng.permutation(len(corpus)):
        source = corpus[index]
        with np.load(source, allow_pickle=False) as shard:
            ids = shard['game_ids']
            games = np.unique(ids)
            if len(games) < protocol.replay_games:
                continue
            keys = sorted(rng.choice(games, protocol.replay_games, replace=False).tolist())
            if shard['rules'].item() != RULES or not all(game.startswith('renju:s20261211:g') for game in keys):
                raise ValueError('Replay does not descend from the original fit seed.')
            mask = np.isin(ids, keys)
            replay_data = {name: shard[name][mask] for name in DATA_COLUMNS}
            replay_data.update(rules=shard['rules'], generation_spec=shard['generation_spec'])
        break
    else:
        raise ValueError('No complete old replay subset found.')
    if target.exists():
        with np.load(target, allow_pickle=False) as shard:
            if any(not np.array_equal(shard[name], data) for name, data in replay_data.items()):
                raise ValueError('The fixed replay shard was changed.')
    else:
        with _atomic_output(target) as temporary, temporary.open('wb') as stream:
            np.savez_compressed(stream, **replay_data)
    evidence = {'path': str(target), 'sha256': _hash_file(target), 'source': str(source),
                'source_sha256': _hash_file(source), 'game_ids': keys, 'games': len(keys), 'positions': int(mask.sum())}
    seal_json(replay / 'manifest.json', evidence)
    return target, evidence


def shared_inference_evidence(spec, summary, config, path):
    """Tie physical network telemetry to the exact requested generator and leaf budget."""
    if (spec.get('parallel_games'), spec['batch_size'], spec['deterministic'], spec['source_sha256']) != (
            config['parallel_games'], config['leaf_batch'], False, config['source_sha256']):
        raise ValueError(f'Unexpected batched generation settings or source at {path}')
    search = summary['search_totals']
    shared = summary['shared_inference']
    forwards, positions, largest, combined = (shared[key] for key in
                                               ('forwards', 'positions', 'max_batch_rows', 'combined_forwards'))
    logical = search['forward_calls']
    if (not 0 < forwards <= logical or positions != search['predicted_positions']
            or not 0 < largest <= config['parallel_games'] * config['leaf_batch']
            or not forwards <= positions <= forwards * largest
            or not 0 <= combined <= forwards
            or not forwards + combined <= logical <= forwards + (config['parallel_games'] - 1) * combined):
        raise ValueError(f'Inconsistent physical forward counts or shared inference size in {path}')
    return {'physical_forwards': forwards, 'logical_forward_requests': logical, 'evaluated_rows': positions,
            'max_batch_rows': largest, 'combined_forwards': combined, 'mean_batch_rows': positions / forwards}


def inspect_games(shards, seed, wanted, model_sha, fixed_simulations=None, *, batch_config=None):
    ids = set()
    positions = 0
    winners = {'black_wins': 0, 'white_wins': 0, 'draws': 0}
    telemetry = {'neural_positions': 0, 'rule_tactics': 0, 'completed_simulations': 0, 'classical_positions': 0,
                 'simulations_skipped_without_tactic': 0}
    hashes = {}
    proof = {}
    batching = {}
    for shard in shards:
        with np.load(shard, allow_pickle=False) as archive:
            spec = json.loads(archive['generation_spec'].item())
            summary = json.loads(archive['generation_summary'].item())
            games = set(archive['game_ids'].tolist())
            if (spec['seed'], spec['model_sha256'], spec['rules'], spec['search']) != (seed, model_sha, RULES, 'puct'):
                raise ValueError(f'Self-play shard was produced by the wrong policy: {shard}')
            if (spec.get('opponent_sha256') is not None or not ids.isdisjoint(games)
                    or len(games) != summary['native_records'] or summary['games'] != len(games)
                    or archive['game_record_schema'].item() != NATIVE_GAME_RECORD_SCHEMA):
                raise ValueError(f'Self-play has incorrect game IDs or native records: {shard}')
            if any(not key.startswith(f'renju:s{seed}:g') for key in games):
                raise ValueError(f'Unexpected self-play game-ID seed in {shard}')
            ids.update(games)
            shard_positions = len(archive['game_ids'])
            positions += shard_positions
        search = summary['search_totals']
        if batch_config:
            batching[shard.name] = shared_inference_evidence(spec, summary, batch_config, shard)
        if fixed_simulations is not None:
            expected = (search['neural_positions'] - search['rule_tactics']) * fixed_simulations
            observed = search['completed_simulations']
            if (spec['simulations'], spec['seconds'], search['neural_positions'], search['simulations_skipped_without_tactic'],
                    search['classical_positions'], observed) != (fixed_simulations, 0, shard_positions, 0, 0, expected):
                raise ValueError(f'Incomplete fixed PUCT in {shard}: expected {expected}, observed {observed}, stats={search}')
            proof[shard.name] = {'completed': observed, 'non_tactic_expected': expected,
                                 'non_tactic_skipped': search['simulations_skipped_without_tactic']}
        for key in winners:
            winners[key] += summary[key]
        for key in telemetry:
            telemetry[key] += summary['search_totals'][key]
        hashes[shard.name] = _hash_file(shard)
    if len(ids) != wanted or telemetry['classical_positions'] or not telemetry['completed_simulations']:
        raise ValueError('Need full neural play with completed PUCT simulations and no classical teacher.')
    evidence = {'seed': seed, 'generated_by_sha256': model_sha, 'games': len(ids), 'positions': positions,
                'outcomes': winners, 'search_totals': telemetry, 'shard_sha256': hashes}
    if fixed_simulations is not None:
        evidence['fixed_puct_by_shard'] = proof
    if batch_config:
        evidence['shared_inference_by_shard'] = batching
    return evidence, ids


def opening_audit_fingerprint():
    import ultra_renju_opening_coverage

    modules = ('ultra_renju_opening_coverage', 'training_audit', 'records', 'selfplay', 'env', 'engine', 'model')
    return {name: _hash_file(Path(sys.modules[name].__file__)) for name in modules}


def batched_generation_config(source, parallel_games, leaf_batch):
    """Require the actual imports and the subprocess source to be one exact snapshot."""
    modules = ('selfplay', 'engine', 'env', 'model', 'records', 'train')
    actual = {name: Path(import_module(name).__file__).resolve() for name in modules}
    for name, path in actual.items():
        if path != source / f'{name}.py':
            raise ValueError(f'Batched generation loaded {name} from {path}, expected {source}.')
    return {'parallel_games': parallel_games, 'leaf_batch': leaf_batch,
            'source_sha256': {path.name: _hash_file(path) for path in actual.values()}}


def opening_audit_receipt(path, receipt, model_sha, seed, games, simulations, fingerprint, *, require_existing=False,
                          batch_config=None, event=None):
    from ultra_renju_opening_coverage import inspect_opening_shard

    identity = {'schema': SHARD_OPENING_AUDIT_SCHEMA, 'source_path': str(path), 'source_sha256': _hash_file(path),
                'generating_model_sha256': model_sha, 'seed': seed, 'games': games, 'simulations': simulations,
                'audit_source_sha256': fingerprint}
    if batch_config:
        identity['batch_config'] = batch_config
    if receipt.exists():
        evidence = json.loads(receipt.read_text())
        if any(evidence.get(key) != value for key, value in identity.items()):
            raise ValueError(f'Existing native audit provenance changed: {path}')
        if evidence['state'] != 'verified':
            raise ValueError(f'Previously blocked opening audit: {receipt}')
        return evidence, True
    if require_existing:
        raise ValueError(f'Sealed generation lacks its per-shard opening review: {path}')

    try:
        budget, _ = inspect_games([path], seed, games, model_sha, simulations, batch_config=batch_config)
        traced, rows, _ = inspect_opening_shard(path, model_sha)
        if traced['sha256'] != identity['source_sha256']:
            raise ValueError('Shard changed during native replay.')
        flags = traced['native_summary']['critical_flags']
        evidence = {**identity, 'state': 'blocked' if flags else 'verified', 'coverage': traced['coverage'],
                    'flags': traced['native_summary']['flags'], 'critical_flags': flags,
                    'search': budget['fixed_puct_by_shard'][path.name],
                    'opening_decision_source': 'seeded sample_renju_opening_action before six stones',
                    'outcome_and_opening_per_game': [{key: row[key] for key in ('game_id', 'opening_d4', 'seat_for_color',
                                                                              'winner_color', 'winning_seat')}
                                                     for row in rows]}
        if batch_config:
            elapsed = event['elapsed'] if event and event['status'] == 'written' else None
            if elapsed is not None and (not isfinite(elapsed) or elapsed <= 0):
                raise ValueError('Invalid elapsed time for a newly written shard.')
            evidence['shared_inference'] = budget['shared_inference_by_shard'][path.name]
            evidence['generation_wall_seconds'] = elapsed
            evidence['generation_wall_source'] = ('writer_event' if elapsed is not None
                                                  else 'unavailable_after_interrupted_publish')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        seal_json(receipt, {**identity, 'state': 'blocked', 'reason': str(exc)})
        raise ValueError(f'Native shard audit failed before continuing; see {receipt}') from exc
    seal_json(receipt, evidence)
    if flags:
        raise ValueError(f'Critical native shard coverage alert: {receipt}')
    return evidence, False


def audit_generation_events(events, shards, audits, model_sha, seed, simulations, *, batch_config=None):
    """An iterator fetches the next shard only after the previous audit passes."""
    audits.mkdir(exist_ok=True)
    fingerprint = opening_audit_fingerprint()
    for event in events:
        path = Path(event['path']).resolve(strict=True)
        count = event['stop_game'] - event['start_game']
        if (path.parent != shards.resolve() or event['status'] not in ('written', 'existing')
                or path.name != f'{RULES}-s{seed}-g{event["start_game"]:08d}-{event["stop_game"]:08d}.npz'
                or event['games'] != count or count < 1):
            raise ValueError('Malformed notification from the self-play shard writer.')
        receipt = audits / f'{path.stem}.json'
        started = time.monotonic()
        evidence, reused = opening_audit_receipt(path, receipt, model_sha, seed, count, simulations, fingerprint,
                                                batch_config=batch_config, event=event)
        yield {**event, 'opening_audit': str(receipt), 'opening_audit_sha256': _hash_file(receipt),
               'opening_audit_reused': reused, 'opening_audit_seconds': time.monotonic() - started,
               'opening_coverage': evidence['coverage'],
               **({'generation_wall_seconds': evidence['generation_wall_seconds'],
                   'shared_inference_evidence': evidence['shared_inference']} if batch_config else {})}


def audited_generation_worker(request):
    plan = json.loads(request.read_text())
    root = Path(plan['shards'])
    settings = SearchSettings(**plan['settings'])
    batch_config = plan.get('batch_config')
    parallel_games = batch_config['parallel_games'] if batch_config else 1
    if batch_config and batched_generation_config(Path(plan['source']), parallel_games, settings.batch_size) != batch_config:
        raise ValueError('Resumed worker loaded a different batched generation snapshot.')
    events = generate_shards(root, settings, games=plan['games'], seed=plan['seed'], workers=1,
                             shard_games=plan['shard_games'], **({'parallel_games': parallel_games} if batch_config else {}))
    for event in audit_generation_events(events, root, root.parent / 'opening-audits', plan['model_sha256'],
                                         plan['seed'], settings.simulations, batch_config=batch_config):
        print(json.dumps(event, sort_keys=True, allow_nan=False), flush=True)


def generate(source, root, model, model_sha, seed, games, protocol, log, deadline, *, strict=False, batch_config=None):
    if batch_config and not strict:
        raise ValueError('Batched scale generation needs the per-shard audit.')
    shards = root / 'shards'
    shards.mkdir(parents=True, exist_ok=True)
    marker = root / 'generation.json'
    if not marker.exists():
        command = [sys.executable, '-u', str(source / 'selfplay.py'), 'generate', '--rules', RULES, '--model', str(model),
                   '--provider', protocol.provider, '--precision', protocol.precision, '--output-dir', str(shards),
                   '--search', 'puct', '--simulations', str(protocol.simulations), '--batch-size', str(protocol.leaf_batch),
                   '--seconds', '0', '--root-noise-fraction', '0.25', '--root-noise-alpha', '0.15', '--explore-plies', '14',
                   '--offer-rate', '0.25', '--workers', '1', '--seed', str(seed), '--games', str(games),
                   '--shard-games', str(protocol.shard_games)]
        if strict:
            settings = SearchSettings(RULES, seconds=0, model=str(model), offer_rate=0.25, explore_plies=14,
                                      search='puct', simulations=protocol.simulations, batch_size=protocol.leaf_batch,
                                      provider=protocol.provider, precision=protocol.precision, root_noise_fraction=0.25)
            launch = log.with_suffix('.worker.json')
            seal_json(launch, {'shards': str(shards), 'games': games, 'seed': seed, 'model_sha256': model_sha,
                               'shard_games': protocol.shard_games, 'settings': asdict(settings),
                               'source': str(source), 'batch_config': batch_config})
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--generate-audited-worker', str(launch)]
        execute(command, log, deadline)
    paths = sorted(shards.glob('*.npz'))
    evidence, ids = inspect_games(paths, seed, games, model_sha, protocol.simulations if strict else None,
                                  batch_config=batch_config)
    opening_keys, count = _training_openings(paths, RULES, 6)
    evidence['unique_d4_six_stone_openings'] = len(opening_keys)
    evidence['shard_count'] = count
    if strict:
        fingerprint = opening_audit_fingerprint()
        audits = root / 'opening-audits'
        sealed = {}
        elapsed = {}
        for path in paths:
            first, stop = [int(value) for value in path.stem.split('-g', 1)[1].split('-')]
            receipt = audits / f'{path.stem}.json'
            review, _ = opening_audit_receipt(path, receipt, model_sha, seed, stop - first, protocol.simulations,
                                              fingerprint, require_existing=True, batch_config=batch_config)
            sealed[path.name] = _hash_file(receipt)
            if batch_config:
                elapsed[path.name] = review['generation_wall_seconds']
        evidence['opening_audit_receipts_sha256'] = sealed
        if batch_config:
            batches = tuple(evidence['shared_inference_by_shard'].values())
            totals = {key: sum(row[key] for row in batches) for key in ('physical_forwards', 'logical_forward_requests',
                                                                       'evaluated_rows', 'combined_forwards')}
            evidence['batched_generation'] = {
                'config': batch_config, **totals, 'max_batch_rows': max(row['max_batch_rows'] for row in batches),
                'mean_batch_rows': totals['evaluated_rows'] / totals['physical_forwards'],
                'shard_generation_wall_seconds': elapsed,
                'observed_generation_wall_seconds': sum(value for value in elapsed.values() if value is not None),
                'shards_missing_original_wall_seconds': sum(value is None for value in elapsed.values()),
            }
    if not marker.exists():
        traces = sample_training_records(paths, None, RULES, step=0, n=protocol.audit_games)
        if not all(trace.get('record_complete') for trace in traces):
            raise ValueError('Generated game audit lacks full native records.')
        review = {'summary': summarize_traces(traces), 'games': traces}
        seal_json(root / 'generated-game-review.json', review)
        if review['summary']['critical_flags']:
            raise ValueError(f'Neural generation triggered a game quality alert: {root / "generated-game-review.json"}')
    seal_json(marker, evidence)
    emit('generation_sealed', path=str(marker), seed=seed, games=games, generating_model_sha256=model_sha)
    return paths, evidence, ids, opening_keys


def resume_checkpoint(work, profile):
    partial, staged = work / 'model.partial.pt', work / 'model.next.pt'
    current = checked_checkpoint(partial, profile) if partial.exists() else None
    if staged.exists():
        next_progress = checked_checkpoint(staged, profile)
        if current is not None and next_progress['fit_interval'] <= current['fit_interval']:
            raise ValueError('Staged checkpoint does not advance the latest published interval.')
        os.replace(staged, partial)
        current = next_progress
    return partial, staged, current


def fit(source, root, protocol, initial, initial_sha, new_shards, replay, validation, log, deadline, slice_seconds):
    work = root / 'fit'
    work.mkdir(exist_ok=True)
    if (work / 'game-reviews/HALT.json').exists():
        raise RuntimeError(f'An unresolved repeated gameplay alert blocks resumption: {work / "game-reviews/HALT.json"}')
    final = work / 'model.pt'
    partial, staged, latest = resume_checkpoint(work, protocol.profile)
    if latest is None or latest['epoch'] < protocol.fit_epochs:
        remaining = deadline - time.monotonic()
        if remaining < 120:
            raise Paused('Fit requires a two-minute scheduling reserve for its next interval.')
        soft_budget = min(remaining - 45, slice_seconds) if slice_seconds else remaining - 45
        start = ['--resume', str(partial)] if latest else ['--initialize-from', str(initial)]
        command = [sys.executable, '-u', str(source / 'train.py'), 'fit', '--rules', RULES, '--profile', protocol.profile,
                   '--device', protocol.provider, '--precision', protocol.precision, '--seed', str(protocol.fit_seed),
                   '--epochs', str(protocol.fit_epochs), '--batch-size', str(protocol.fit_batch), '--shuffle-buffer',
                   str(protocol.fit_batch * 4), '--learning-rate', str(protocol.learning_rate), '--warmup-steps', '8',
                   '--decay-steps', '96', '--virtual-epoch-shards', str(protocol.fit_interval_shards),
                   '--audit-every-updates', str(protocol.audit_every), '--audit-games', str(protocol.audit_games),
                   '--log-every-updates', '4', '--max-fit-seconds', str(soft_budget), '--output', str(staged), *start,
                   '--data', *(str(path) for path in [*new_shards, *replay]), '--validation-data',
                   *(str(path) for path in validation)]
        if protocol.provider == 'cuda':
            command.append('--activation-checkpoint')
        execute(command, log, deadline)
        partial, staged, latest = resume_checkpoint(work, protocol.profile)
    if not latest or latest['epoch'] < protocol.fit_epochs:
        ready_interval = latest['fit_interval'] if latest else 0
        raise Paused(f'Fit saved interval {ready_interval} for {root.name}; resume the same run path.')
    if latest['epoch'] != protocol.fit_epochs or latest['initial_checkpoint_sha256'] != initial_sha:
        raise ValueError('Final fit checkpoint does not identify the prescribed generation input.')
    if final.exists():
        if not final.samefile(partial):
            raise ValueError('Final checkpoint no longer points to the sealed fit output.')
    else:
        os.link(partial, final)
    evidence = {'path': str(final), 'sha256': _hash_file(final), 'initial_checkpoint_sha256': initial_sha,
                'epochs': latest['epoch'], 'fit_interval': latest['fit_interval'], 'optimizer_updates': latest['optimizer_updates'],
                'metrics': latest['metrics'], 'training_generation_seeds': latest['training_generation_seeds'],
                'validation_game_ids_sha256': latest['settings']['validation_game_ids_sha256']}
    seal_json(work / 'fit-complete.json', evidence)
    emit('fit_sealed', path=str(final), sha256=evidence['sha256'], optimizer_updates=evidence['optimizer_updates'])
    return final, evidence


def run(project, source, work, protocol, attempt, deadline, slice_seconds):
    relative, expected_sha = CAST[protocol.profile]
    anchor = project / relative
    if _hash_file(anchor) != expected_sha:
        raise ValueError('Frozen initial checkpoint digest differs.')
    seal_json(work / 'protocol.json', {'schema': 'gomoku-renju-neural-iteration-v1', 'parameters': asdict(protocol),
                                       'anchor': str(anchor), 'anchor_sha256': expected_sha,
                                       'source_sha256': {file: _hash_file(source / file) for file in
                                                         ('selfplay.py', 'train.py', 'model.py', 'records.py',
                                                          'training_audit.py', 'engine.py', 'env.py')},
                                       'root_noise_fraction': 0.25, 'exploratory_train_plies': 14})
    replay, old = prepare_replay(project, work, protocol)
    val_paths, val, val_ids, val_openings = generate(source, work / 'validation', anchor, expected_sha,
                                                     protocol.validation_seed, protocol.validation_games, protocol,
                                                     attempt / 'validation-generation.jsonl', deadline)
    initial, initial_sha = anchor, expected_sha
    stages, prior_ids = [], set(old['game_ids'])
    for number, seed in enumerate(protocol.generation_seeds, 1):
        stage = work / f'generation-{number}'
        paths, new, new_ids, new_openings = generate(source, stage / 'data', initial, initial_sha, seed,
                                                     protocol.games_per_generation, protocol,
                                                     attempt / f'generation-{number}-selfplay.jsonl', deadline)
        if not new_ids.isdisjoint(val_ids | prior_ids):
            raise ValueError('A self-play generation shares a training or frozen validation identity.')
        prior_ids.update(new_ids)
        output, fitted = fit(source, stage, protocol, initial, initial_sha, paths, [replay], val_paths,
                              attempt / f'generation-{number}-fit.jsonl', deadline, slice_seconds)
        report = {'generation': number, 'selfplay': new, 'fit': fitted, 'old_replay': old, 'validation': val,
                  'new_game_fraction': new['games'] / (new['games'] + old['games']),
                  'new_position_fraction': new['positions'] / (new['positions'] + old['positions']),
                  'new_validation_d4_openings_overlap': len(new_openings.intersection(val_openings))}
        seal_json(stage / 'completed-generation.json', report)
        emit('generation_complete', generation=number, new_games=new['games'], path=str(stage),
             generation_model_sha256=initial_sha, trained_checkpoint_sha256=fitted['sha256'],
             new_position_fraction=report['new_position_fraction'])
        stages.append(report)
        initial, initial_sha = output, fitted['sha256']
    if stages[1]['selfplay']['generated_by_sha256'] != stages[0]['fit']['sha256'] or stages[0]['fit']['sha256'] == expected_sha:
        raise ValueError('Second-generation data did not come from the first-generation trained model.')
    seal_json(work / 'done.json', {'generations': stages, 'final_checkpoint_sha256': initial_sha})


def scale_protocol(cycle_games):
    if (not cycle_games or cycle_games[0] != 1024 or any(count < 16 or count % 16 for count in cycle_games)
            or not 1024 <= sum(cycle_games) <= 4096):
        raise ValueError('Scale cycles use whole 16-game shards and 1,024–4,096 total new neural games.')
    return replace(PROTOCOLS['ultra'], games_per_generation=cycle_games[0], validation_games=256,
                   fit_batch=192, fit_interval_shards=32, fit_seed=SCALE_SEED,
                   generation_seeds=tuple(SCALE_SEED + i for i in range(1, len(cycle_games) + 1)),
                   validation_seed=SCALE_SEED), tuple(cycle_games)


def _committed_generation(stage, report):
    data = report['selfplay']
    shards = sorted((stage / 'data/shards').glob('*.npz'))
    evidence, ids = inspect_games(shards, data['seed'], data['games'], data['generated_by_sha256'], 64)
    if evidence['shard_sha256'] != data['shard_sha256']:
        raise ValueError(f'Old neural shard digest differs under {stage}.')
    return shards, ids


def _scale_parent(project, previous):
    complete = previous / 'done.json'
    sealed = json.loads(complete.read_text())
    a, b = stages = sealed['generations']
    if ((a['generation'], b['generation'], a['selfplay']['games'], b['selfplay']['games']) != (1, 2, 128, 128)
            or a['selfplay']['generated_by_sha256'] != CAST['ultra'][1]
            or a['fit']['sha256'] != b['selfplay']['generated_by_sha256']
            or b['fit']['sha256'] != sealed['final_checkpoint_sha256']):
        raise ValueError('Sealed input must be the completed two-generation Ultra pilot.')
    old = []
    for number, report in enumerate(stages, 1):
        stage = previous / f'generation-{number}'
        fit = stage / 'fit'
        if (fit / 'game-reviews/HALT.json').exists():
            raise ValueError(f'Unresolved pilot training review: {fit}')
        review = json.loads((stage / 'data/generated-game-review.json').read_text())
        if review['summary']['critical_flags'] or not report['fit']['metrics']['validation']:
            raise ValueError(f'Pilot generation {number} lacks acceptable native review or validation evidence.')
        if json.loads((stage / 'completed-generation.json').read_text()) != report:
            raise ValueError(f'Pilot generation {number} receipt changed.')
        old.append(_committed_generation(stage, report))
    initial = _scope_path(previous / 'generation-2/fit/model.pt', project)
    if _hash_file(initial) != sealed['final_checkpoint_sha256']:
        raise ValueError('Pilot G2 checkpoint differs from its sealed digest.')
    checked_checkpoint(initial, 'ultra')
    return initial, sealed['final_checkpoint_sha256'], old, _hash_file(complete)


def _scope_path(path, project):
    actual = path.resolve(strict=True)
    if not actual.is_relative_to(project):
        raise ValueError(f'Artifact escaped the project: {actual}')
    return actual


def _replay_recipe(old, count, seed):
    rng = np.random.default_rng(seed)
    pools = [rng.permutation(sorted(ids)).tolist() for _, ids in old]
    if count > sum(map(len, pools)):
        raise ValueError('Insufficient older native games for the frozen replay ratio.')
    selections = [set() for _ in pools]
    while count:
        for pool, selected in zip(pools, selections):
            if pool:
                selected.add(pool.pop())
                count -= 1
                if count == 0:
                    break
    return selections


def prepare_neural_replay(destination, old, count, seed):
    return materialize_native(destination, old, _replay_recipe(old, count, seed), seed)


def materialize_native(destination, old, selected, seed):
    count = sum(map(len, selected))
    destination.mkdir(exist_ok=True)
    emitted, provenance = [], []
    for generation, ((paths, _), ids) in enumerate(zip(old, selected), 1):
        for source in paths:
            with np.load(source, allow_pickle=False) as shard:
                game_ids = shard['game_ids']
                keys = set(game_ids.tolist()).intersection(ids)
                if not keys:
                    continue
                records = _native_records(shard, game_ids, source)
                if records is None:
                    raise ValueError('Scale neural replay requires the original native history.')
                mask = np.isin(game_ids, sorted(keys))
                fields = {name: shard[name][mask] for name in DATA_COLUMNS}
                payload = {game: records[game] for game in sorted(keys)}
                outcomes = [record['result']['winner'] for record in payload.values()]
                summary = {'rules': RULES, 'games': len(payload), 'positions': int(mask.sum()),
                           'black_wins': outcomes.count(1), 'white_wins': outcomes.count(-1), 'draws': outcomes.count(0),
                           'native_records': len(payload), 'game_record_schema': NATIVE_GAME_RECORD_SCHEMA}
                fields.update(rules=shard['rules'], generation_spec=shard['generation_spec'],
                              generation_summary=np.asarray(json.dumps(summary)), game_record_schema=shard['game_record_schema'],
                              game_records_utf8=np.frombuffer(json.dumps(payload, ensure_ascii=False, separators=(',', ':'),
                                                                         allow_nan=False).encode(), dtype=np.uint8))
            target = destination / f'g{generation:02d}-{source.name}'
            if not target.exists():
                with _atomic_output(target) as temporary, temporary.open('wb') as stream:
                    np.savez_compressed(stream, **fields)
            with np.load(target, allow_pickle=False) as actual:
                if any(not np.array_equal(actual[k], array) for k, array in fields.items()):
                    raise ValueError(f'Frozen neural replay changed: {target}')
            emitted.append(target)
            provenance.append({'source': str(source), 'source_sha256': _hash_file(source), 'path': str(target),
                               'sha256': _hash_file(target), 'games': sorted(keys), 'positions': int(mask.sum())})
    seen = {game for row in provenance for game in row['games']}
    if len(seen) != count or sum(len(row['games']) for row in provenance) != count or set(emitted) != set(destination.glob('*.npz')):
        raise ValueError('Neural replay games were lost or counted twice.')
    evidence = {'games': count, 'positions': sum(row['positions'] for row in provenance), 'seed': seed, 'shards': provenance}
    seal_json(destination / 'manifest.json', evidence)
    return emitted, evidence


def scale_classical_replay(project, work, protocol):
    directory = project / 'data/expansion-v2/anchor/renju/fit'
    paths = sorted(directory.glob('*.npz'))
    if len(paths) != 1045:
        raise ValueError('Expected the sealed 90k fit anchor partition.')
    replay = work / 'classical-replay'
    replay.mkdir(exist_ok=True)
    rng = np.random.default_rng(protocol.fit_seed)
    old, emitted, entries = set(), [], []
    for index in rng.permutation(len(paths)):
        path = paths[index]
        with np.load(path, allow_pickle=False) as shard:
            game_ids = shard['game_ids']
            ids = sorted(set(game_ids.tolist()).difference(old))
            if len(ids) < 8:
                continue
            keys = rng.choice(ids, 8, replace=False).tolist()
            if shard['rules'].item() != RULES or any(not game.startswith('renju:s20261211:g') for game in keys):
                raise ValueError('Wrong certified classical replay source.')
            mask = np.isin(game_ids, keys)
            fields = {name: shard[name][mask] for name in DATA_COLUMNS}
            fields.update(rules=shard['rules'], generation_spec=shard['generation_spec'])
        target = replay / path.name
        if not target.exists():
            with _atomic_output(target) as temporary, temporary.open('wb') as stream:
                np.savez_compressed(stream, **fields)
        with np.load(target, allow_pickle=False) as actual:
            if any(not np.array_equal(actual[k], data) for k, data in fields.items()):
                raise ValueError(f'Fixed old replay shard changed: {target}')
        old.update(keys)
        emitted.append(target)
        entries.append({'path': str(target), 'sha256': _hash_file(target), 'source': str(path),
                        'source_sha256': _hash_file(path), 'games': sorted(keys), 'positions': int(mask.sum())})
        if len(emitted) == 4:
            break
    if len(old) != 32 or set(emitted) != set(replay.glob('*.npz')):
        raise ValueError('Need 32 distinct classical games from four old anchor shards.')
    evidence = {'games': 32, 'game_ids': sorted(old), 'positions': sum(row['positions'] for row in entries), 'shards': entries}
    seal_json(replay / 'manifest.json', evidence)
    return emitted, evidence


def native_openings(paths):
    games = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            ids, boards = shard['game_ids'], shard['boards']
            records = _native_records(shard, ids, path)
            if records is None:
                raise ValueError('Expected original native results for game opening exclusion.')
            indices = np.flatnonzero(np.count_nonzero(boards, axis=(1, 2)) == 6)
            first = {}
            for row in indices:
                first.setdefault(ids[row], row)
            if set(first) != set(records) or not games.keys().isdisjoint(first):
                raise ValueError('Missing or duplicated six-stone native opening.')
            games.update((game, (_opening_sha256(boards[row]), records[game]['result']['winner'])) for game, row in first.items())
    return games


def select_native_holdout(paths, excluded, seed):
    stages = native_openings(paths)
    rng = np.random.default_rng(seed)
    frozen = set(excluded)
    counts = {1: 0, -1: 0}
    chosen = set()
    for game in rng.permutation(sorted(stages)):
        key, winner = stages[game]
        if key in frozen or winner not in counts or counts[winner] == 32:
            continue
        chosen.add(game)
        frozen.add(key)
        counts[winner] += 1
    if len(chosen) != 64:
        raise ValueError(f'Unable to freeze an independent 32 black/32 white validation set: {counts}')
    return chosen, {stages[game][0] for game in chosen}


def select_native_training(paths, validation_openings, target):
    all_games = native_openings(paths)
    accepted = [game for game, (opening, _) in all_games.items() if opening not in validation_openings]
    if len(accepted) < target:
        raise ValueError('Bounded overgeneration could not fill the prescribed disjoint training quota.')
    chosen = set(accepted[:target])
    return chosen, {all_games[game][0] for game in chosen}, len(all_games) - len(accepted)


def quality_check(work, evidence_cycle, current_sha, opponent_sha, role, known_openings, *, receipt=None):
    source = receipt or work / 'evidence' / f'after-cycle-{evidence_cycle}-{role}.json'
    if not source.is_file():
        raise Paused(f'Awaiting the independent 200-game paired {role} arena report at {source}.')
    result = json.loads(source.read_text())
    pairs = result['pairs_detail']
    identity = result['candidate_sha256'], result['baseline_sha256'], result['pairs'], result['games']
    if identity != (current_sha, opponent_sha, 100, 200) or len(pairs) != 100:
        raise ValueError(f'Arena report is for different weights or a different paired budget: {source}')
    for key in ('settings', 'candidate_settings', 'baseline_settings'):
        settings = result[key]
        if (settings['rules'], settings['search'], settings['simulations'], settings['batch_size'], settings['seconds'],
            settings['root_noise_fraction'], settings['explore_plies']) != (RULES, 'puct', 64, 8, 0, 0, 0):
            raise ValueError(f'Different search settings in {source}')
    for key in ('provider', 'precision'):
        if result['candidate_settings'][key] != result['baseline_settings'][key]:
            raise ValueError(f'Different inference settings in {source}')
    opened = {row['opening_sha256'] for row in pairs}
    if len(opened) != 100 or not opened.isdisjoint(known_openings) or result['opening_filter']['opening_plies'] != 6:
        raise ValueError(f'Arena contains duplicate or exposed openings: {source}')
    colors = {}
    for side, label in ((1, 'candidate_black'), (-1, 'candidate_white')):
        games = [row[label] for row in pairs]
        if any(game['winner_color'] not in (1, -1, 0) or game['candidate_outcome'] != side * game['winner_color']
               or not game['forward_calls'] for game in games):
            raise ValueError(f'Invalid game results or no actual model forward in {source}')
        colors[side] = sum((game['candidate_outcome'] + 1) / 2 for game in games) / 100
    interval = _paired_bootstrap_ci95(pairs, result['seed'], 0, 10_000)
    score = (colors[1] + colors[-1]) / 2
    if not np.isclose(score, result['score'], atol=1e-12, rtol=0):
        raise ValueError(f'Aggregate win score differs from raw paired outcomes: {source}')
    accepted = interval[0] > 0.5 if role == 'champion' or evidence_cycle == 0 else score >= 0.5
    evidence = {'source': str(source), 'sha256': _hash_file(source), 'candidate_sha256': current_sha,
                'opponent_sha256': opponent_sha, 'paired_score_ci95': interval, 'score': score,
                'candidate_black_score': colors[1], 'opponent_black_score': 1 - colors[-1],
                'candidate_white_score': colors[-1], 'opponent_white_score': 1 - colors[1], 'accepted': accepted}
    emit('scale_strength_check', cycle=evidence_cycle, role=role, **evidence)
    if not accepted:
        raise Paused(f'Current candidate did not pass the same-opening {role} arena at {source}.')
    return evidence


def generation_wall_profile(work, cycle):
    cold, warm = [], []
    for log in sorted((work / 'attempts').glob(f'attempt-*/cycle-{cycle}-selfplay.jsonl')):
        new_shards = []
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('status') == 'written':
                new_shards.append(row['elapsed'])
        if new_shards:
            cold.append(new_shards[0])
            warm.extend(new_shards[1:])
    return {'cold_shard_seconds': cold, 'warm_shard_count': len(warm),
            'warm_p90_seconds_per_16_games': float(np.quantile(warm, 0.9)) if warm else None}


def anchor_and_pilot_openings(project, previous, old):
    anchor_file = project / 'runs/round-robin-20261202-v1/openings-renju.npz'
    if _hash_file(anchor_file) != SCALE_OPENING_INDEX_SHA:
        raise ValueError('Frozen anchor opening bank differs.')
    anchor_openings, shards = _read_opening_index(anchor_file, RULES, 6)
    known = set(anchor_openings)
    for paths, _ in old:
        known.update(key for key, _ in native_openings(paths).values())
        shards += len(paths)
    pilot_validation = sorted((previous / 'validation/shards').glob('*.npz'))
    evidence = json.loads((previous / 'validation/generation.json').read_text())
    if {path.name: _hash_file(path) for path in pilot_validation} != evidence['shard_sha256']:
        raise ValueError('Pilot validation was changed after sealing.')
    known.update(key for key, _ in native_openings(pilot_validation).values())
    return known, shards + len(pilot_validation)


def run_scale(project, source, work, previous, protocol, cycle_games, attempt, deadline, slice_seconds,
              batch_config=None, initial_arena_receipt=None):
    initial, initial_sha, old, parent_receipt = _scale_parent(project, previous)
    known, _ = anchor_and_pilot_openings(project, previous, old)
    pilot_quality = quality_check(work, 0, initial_sha, CAST['ultra'][1], 'anchor', known,
                                 receipt=initial_arena_receipt)
    seal_json(work / 'protocol.json', {'schema': 'gomoku-renju-neural-scale-v1', 'parameters': asdict(protocol),
                                       'cycles_new_games': cycle_games, 'parent_receipt_sha256': parent_receipt,
                                       'pilot_final_sha256': initial_sha, 'native_replay_fraction': 0.25,
                                       **({'batched_generation': batch_config} if batch_config else {}),
                                       'pilot_quality': pilot_quality, 'validation_games_per_winning_color': 32,
                                       'classical_800k_role': 'separate baseline, excluded from this fit',
                                       'source_sha256': {file: _hash_file(source / file) for file in
                                                         ('selfplay.py', 'train.py', 'model.py', 'records.py',
                                                          'training_audit.py', 'engine.py', 'env.py')}})
    classical, old_classical = scale_classical_replay(project, work, protocol)
    validation = work / 'validation'
    raw_val_paths, validation_source, raw_val_ids, _ = generate(
        source, validation / 'raw', initial, initial_sha, protocol.validation_seed, protocol.validation_games, protocol,
        attempt / 'validation-generation.jsonl', deadline, strict=True, batch_config=batch_config)
    val_ids, val_openings = select_native_holdout(raw_val_paths, known, protocol.validation_seed)
    val_paths, val = materialize_native(validation / 'shards', [(raw_val_paths, raw_val_ids)], [val_ids],
                                         protocol.validation_seed)
    val.update(raw_candidates=validation_source, validation_d4_openings=sorted(val_openings), black_wins=32, white_wins=32,
               scope='Winner-stratified validation. Metrics do not estimate the natural game win prevalence.')
    seal_json(validation / 'heldout.json', val)
    known.update(val_openings)
    ids = set().union(*(games for _, games in old))
    if len(ids) != 256 or not ids.isdisjoint(val_ids):
        raise ValueError('Pilot or validation games were duplicated.')
    stages = []
    for cycle, (seed, count) in enumerate(zip(protocol.generation_seeds, cycle_games), 1):
        root = work / f'cycle-{cycle}'
        raw_paths, raw, raw_ids, _ = generate(source, root / 'data/raw', initial, initial_sha, seed, count + 32, protocol,
                                              attempt / f'cycle-{cycle}-selfplay.jsonl', deadline, strict=True,
                                              batch_config=batch_config)
        new_ids, openings, rejected = select_native_training(raw_paths, val_openings, count)
        if not new_ids.isdisjoint(ids | val_ids | set(old_classical['game_ids'])):
            raise ValueError('New neural games are already present in the lineage or holdout.')
        paths, new = materialize_native(root / 'data/shards', [(raw_paths, raw_ids)], [new_ids], seed)
        new.update(generated_by_sha256=initial_sha, raw_candidates=raw, validation_openings_rejected=rejected)
        seal_json(root / 'data/selected-games.json', new)
        replay, replay_info = prepare_neural_replay(root / 'native-replay', old, count // 4, SCALE_SEED + cycle)
        output, fitted = fit(source, root, protocol, initial, initial_sha, paths, [*replay, *classical], val_paths,
                              attempt / f'cycle-{cycle}-fit.jsonl', deadline, slice_seconds)
        ids.update(new_ids)
        known.update(openings)
        original_count = new['positions'] + replay_info['positions'] + old_classical['positions']
        report = {'cycle': cycle, 'selfplay': new, 'fit': fitted, 'validation': val,
                  'native_replay': replay_info, 'classical_anchor_replay': old_classical,
                  'new_position_fraction': new['positions'] / original_count,
                  'total_unique_neural_games_including_pilot': len(ids),
                  'validation_opening_overlap': 0,
                  'generation_wall_profile': generation_wall_profile(work, cycle)}
        seal_json(root / 'completed-cycle.json', report)
        emit('scale_cycle_complete', cycle=cycle, new_games=count, new_position_fraction=report['new_position_fraction'],
             path=str(root), model_sha256=fitted['sha256'])
        stages.append(report)
        old.append((paths, new_ids))
        if cycle < len(cycle_games):
            anchor_quality = quality_check(work, cycle, fitted['sha256'], CAST['ultra'][1], 'anchor', known)
            champion_quality = quality_check(work, cycle, fitted['sha256'], initial_sha, 'champion', known)
            seal_json(root / 'strength-passed.json', {'anchor': anchor_quality, 'champion': champion_quality})
        initial, initial_sha = output, fitted['sha256']
    seal_json(work / 'done.json', {'schema': 'gomoku-renju-neural-scale-complete-v1', 'cycles': stages,
                                   'new_unique_neural_games': len(ids) - 256, 'final_checkpoint_sha256': initial_sha})


def _opening_index(path, keys, size):
    encoded = np.frombuffer(b''.join(bytes.fromhex(key) for key in sorted(keys)), dtype=np.uint8).reshape(-1, 32)
    metadata = {'rules': RULES, 'opening_plies': 6, 'matched_training_shards': size,
                'unique_training_openings': len(keys)}
    if not path.exists():
        with _atomic_output(path) as temporary, temporary.open('wb') as stream:
            np.savez_compressed(stream, keys=encoded, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    actual, files = _read_opening_index(path, RULES, 6)
    if actual != keys or files != size:
        raise ValueError('The shared paired opening bank differs from its archived inputs.')
    return _hash_file(path)


def _arena_candidate(project, work, previous, cycle, role):
    initial, initial_sha, records, _ = _scale_parent(project, previous)
    known, shard_count = anchor_and_pilot_openings(project, previous, records)
    anchor_rel, anchor_sha = CAST['ultra']
    opponent, opponent_sha = project / anchor_rel, anchor_sha
    chain = [(initial, initial_sha)]
    if cycle:
        validation = work / 'validation'
        held = json.loads((validation / 'heldout.json').read_text())
        selected_val = [_scope_path(Path(row['path']), project) for row in held['shards']]
        if any(_hash_file(path) != row['sha256'] for path, row in zip(selected_val, held['shards'])):
            raise ValueError('Changed held-out scale shard.')
        known.update(key for key, _ in native_openings(selected_val).values())
        shard_count += len(selected_val)
        for index in range(1, cycle + 1):
            stage = work / f'cycle-{index}'
            report = json.loads((stage / 'completed-cycle.json').read_text())
            if report['cycle'] != index or report['fit']['initial_checkpoint_sha256'] != chain[-1][1]:
                raise ValueError(f'Unsealed or disconnected scale checkpoint: {stage}')
            path = _scope_path(stage / 'fit/model.pt', project)
            sha = report['fit']['sha256']
            if _hash_file(path) != sha:
                raise ValueError(f'Changed candidate checkpoint: {path}')
            chain.append((path, sha))
            data = report['selfplay']['shards']
            shards = [_scope_path(Path(row['path']), project) for row in data]
            if any(_hash_file(path) != row['sha256'] for path, row in zip(shards, data)):
                raise ValueError(f'Changed selected neural archive: {stage}')
            known.update(key for key, _ in native_openings(shards).values())
            shard_count += len(shards)
        if role == 'champion':
            opponent, opponent_sha = chain[-2]
            gate = work / f'cycle-{cycle - 1}/strength-passed.json'
            if cycle > 1 and json.loads(gate.read_text())['champion']['candidate_sha256'] != opponent_sha:
                raise ValueError('Previous checkpoint is not the sealed incumbent.')
    if _hash_file(opponent) != opponent_sha:
        raise ValueError('The comparison baseline differs from its immutable artifact.')
    candidate, candidate_sha = chain[-1]
    return candidate, candidate_sha, opponent, opponent_sha, known, shard_count


def run_strength_arena(project, work, previous, cycle, role, deadline):
    candidate, candidate_sha, opponent, opponent_sha, known, shards = _arena_candidate(project, work, previous, cycle, role)
    settings = SearchSettings(RULES, depth=4, seconds=0, explore_plies=0, offer_rate=0.25, search='puct',
                              simulations=64, batch_size=8, provider='cuda', precision='bf16')
    seed = SCALE_SEED + 200 + cycle
    arena = work / 'arena' / f'cycle-{cycle}'
    score_files = arena / role
    score_files.mkdir(parents=True, exist_ok=True)
    bank = arena / 'opening-index.npz'
    index_sha = _opening_index(bank, known, shards)
    openings, opening_filter = _unseen_arena_openings(settings, (), seed, 0, 100, bank)
    opening_filter['opening_index_sha256'] = index_sha
    seal_json(score_files / 'protocol.json', {'candidate_sha256': candidate_sha, 'baseline_sha256': opponent_sha,
                                             'seed': seed, 'settings': asdict(settings),
                                             'opening_filter': opening_filter, 'openings': openings})
    models = None
    records = []
    for index, opening in openings.items():
        path = score_files / f'pair-{index:06d}.json'
        if path.exists():
            pair = json.loads(path.read_text())
            if (pair['index'], pair['opening_sha256']) != (index, opening):
                raise ValueError(f'Persisted pair differs from its frozen opening: {path}')
        else:
            if deadline - time.monotonic() < 90:
                raise Paused(f'Arena has {len(records)} complete pairs; resume with the same arguments.')
            if models is None:
                models = (_load_model(candidate, settings), _load_model(opponent, settings))
            pair = _arena_pair((settings, settings, settings, seed, index), models)
            pair['opening_sha256'] = opening
            seal_json(path, pair)
            if len(records) % 10 == 0:
                emit('scale_arena_progress', pairs=len(records) + 1, role=role, cycle=cycle)
        records.append(pair)
    by_color = {}
    outcomes = []
    for color in ('black', 'white'):
        scored = [pair[f'candidate_{color}']['candidate_outcome'] for pair in records]
        by_color[color] = {'wins': scored.count(1), 'draws': scored.count(0), 'losses': scored.count(-1),
                           'candidate_score': sum((value + 1) / 2 for value in scored) / 100}
        outcomes.extend(scored)
    by_color['black']['opponent_score_same_color'] = 1 - by_color['white']['candidate_score']
    by_color['white']['opponent_score_same_color'] = 1 - by_color['black']['candidate_score']
    report = {'rules': RULES, 'seed': seed, 'pairs': 100, 'games': 200, 'wins': outcomes.count(1),
              'draws': outcomes.count(0), 'losses': outcomes.count(-1),
              'score': sum((value + 1) / 2 for value in outcomes) / 200, 'colors': by_color,
              'settings': asdict(settings), 'candidate_settings': asdict(settings), 'baseline_settings': asdict(settings),
              'candidate_sha256': candidate_sha, 'baseline_sha256': opponent_sha, 'opening_filter': opening_filter,
              'paired_bootstrap_ci95': _paired_bootstrap_ci95(records, seed, 0, 10_000),
              'paired_bootstrap_resamples': 10_000, 'pairs_detail': records}
    evidence = work / 'evidence'
    evidence.mkdir(exist_ok=True)
    target = evidence / f'after-cycle-{cycle}-{role}.json'
    seal_json(target, report)
    emit('scale_arena_complete', path=str(target), sha256=_hash_file(target), score=report['score'],
         paired_ci95=report['paired_bootstrap_ci95'], colors=by_color)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=(*PROTOCOLS, 'scale', 'scale-arena'))
    parser.add_argument('--budget-seconds', type=int, required=True)
    parser.add_argument('--fit-slice-seconds', type=float, default=0.0)
    parser.add_argument('--previous-run', type=Path, help='Sealed Ultra two-generation pilot, required in scale mode.')
    parser.add_argument('--cycle-games', type=int, nargs='+', default=SCALE_DEFAULT)
    parser.add_argument('--plan-only', action='store_true', help='Print scale layout without loading a model or writing a run.')
    parser.add_argument('--arena-cycle', type=int, default=0, help='0 compares the sealed pilot G2 checkpoint.')
    parser.add_argument('--arena-role', choices=('anchor', 'champion'), default='anchor')
    parser.add_argument('--parallel-games', type=int, choices=(1, 4), default=1,
                        help='Number of self-play games sharing inference in the scale generation stage.')
    parser.add_argument('--initial-arena-receipt', type=Path,
                        help='Sealed 200-game pilot anchor report from the independent arena run.')
    args = parser.parse_args()
    project, source, work = (path.resolve() for path in (args.project, args.source, args.work))
    if any(not path.is_relative_to(project) for path in (source, work)) or args.budget_seconds < 120:
        parser.error('All paths must be scoped within the project and the budget must allow at least two minutes.')
    if args.fit_slice_seconds < 0:
        parser.error('Fit slice must be nonnegative.')
    deadline = time.monotonic() + args.budget_seconds
    scale = args.mode == 'scale'
    arena = args.mode == 'scale-arena'
    if not scale and (args.parallel_games != 1 or args.initial_arena_receipt):
        parser.error('Batched generation and external pilot evidence apply only to --mode scale.')
    initial_arena_receipt = args.initial_arena_receipt
    if initial_arena_receipt:
        initial_arena_receipt = initial_arena_receipt.resolve()
        if not initial_arena_receipt.is_relative_to(project):
            parser.error('Pilot arena evidence must be project-local.')
    if scale or arena:
        if not args.previous_run or args.budget_seconds > 41_400:
            parser.error('Scale requires the sealed parent run path and at most 41,400 seconds per attempt.')
        previous = args.previous_run.resolve()
        if not previous.is_relative_to(project) or previous == work:
            parser.error('The sealed parent must be a separate project-local run.')
        try:
            protocol, cycle_games = scale_protocol(args.cycle_games)
        except ValueError as exc:
            parser.error(str(exc))
        if args.arena_cycle < 0 or (args.arena_cycle == 0 and args.arena_role == 'champion'):
            parser.error('Cycle zero compares only with the original Ultra anchor.')
        batch_config = (batched_generation_config(source, args.parallel_games, protocol.leaf_batch)
                        if args.parallel_games > 1 else None)
        if args.plan_only:
            emit('scale_plan', parameters=asdict(protocol), cycles=cycle_games, parent=str(previous),
                 parent_receipt_exists=(previous / 'done.json').is_file(), budget_seconds=args.budget_seconds,
                 old_native_replay_games=[count // 4 for count in cycle_games], work=str(work),
                 mode=args.mode, arena_cycle=args.arena_cycle, arena_role=args.arena_role,
                 **({'batched_generation': batch_config, 'loaded_source': str(source),
                     'initial_arena_receipt': str(initial_arena_receipt)} if batch_config else {}))
            return
    else:
        if args.plan_only or args.previous_run or args.cycle_games != SCALE_DEFAULT:
            parser.error('Scale options require --mode scale.')
        protocol = PROTOCOLS[args.mode]
    if protocol.provider == 'cuda':
        gpu = torch.cuda.get_device_properties(0)
        if torch.cuda.device_count() != 1 or 'A800' not in gpu.name or gpu.total_memory < 79 * 1024 ** 3:
            raise RuntimeError('Expected one allocated full A800 with at least 79 GiB.')
    work.mkdir(parents=True, exist_ok=True)
    (work / 'attempts').mkdir(exist_ok=True)
    with (work / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=work / 'attempts'))
        emit('attempt_opened', path=str(attempt), mode=args.mode)
        try:
            if arena:
                run_strength_arena(project, work, previous, args.arena_cycle, args.arena_role, deadline)
            elif scale:
                run_scale(project, source, work, previous, protocol, cycle_games, attempt, deadline,
                          args.fit_slice_seconds, batch_config, initial_arena_receipt)
            else:
                run(project, source, work, protocol, attempt, deadline, args.fit_slice_seconds)
        except Paused as pause:
            seal_json(attempt / 'status.json', {'state': 'resumable', 'reason': str(pause)})
            emit('resumable', reason=str(pause), attempt=str(attempt))
            return
        receipt = (work / 'evidence' / f'after-cycle-{args.arena_cycle}-{args.arena_role}.json'
                   if arena else work / 'done.json')
        seal_json(attempt / 'status.json', {'state': 'complete', 'done': str(receipt)})
        emit('attempt_complete' if arena else 'iteration_complete', receipt=str(receipt))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--generate-audited-worker':
        audited_generation_worker(Path(sys.argv[2]))
    else:
        main()
