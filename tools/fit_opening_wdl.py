"""Fit the two existing Ultra value layers on matched Renju swap returns."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from engine import renju_swap_placement_mask
from env import GomokuEnv
from model import _position_batch, validate_metadata
from selfplay import _hash_file, _opening_sha256
from train import TorchPredictor, load_shard


SCHEMA = 'renju-swap-wdl-v1'
G2_SHA = '04f0a822f71dcdfa3d86c645386e4931688c32ed4cca0f43fd9101cb0ea64c07'
G2_COMPLETE_SHA = 'd41bad8a90497a94e738a3dd76e7ca85ccfc0c401f318123bd121a4d1c3dc3ca'
SEED = 202661220
PROTECT_GAMES = 64
FEATURES = ('boards', 'players', 'legal_masks', 'last_moves')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sealed(path, digest):
    require(_hash_file(path) == digest, f'Frozen input differs: {path}')
    return Path(path)


def emit(event, **row):
    print(json.dumps({'event': event, **row}, allow_nan=False), flush=True)


def save(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(staged, path)
        finally:
            if staged.exists():
                staged.unlink()


def json_save(path, payload):
    data = (json.dumps(payload, indent=2, allow_nan=False) + '\n').encode()
    save(path, lambda writer: writer.write(data))


def verify_placement_masks():
    env = GomokuEnv(15, 'renju')
    for stage, point in enumerate(((7, 7), (8, 7), (6, 8), (8, 8), (7, 9)), 1):
        require(env.apply_action({'kind': 'move', 'move': list(point)}), f'Illegal mask fixture {stage}.')
        mask = renju_swap_placement_mask(env.board, stage)
        require(env.apply_action({'kind': 'swap', 'swap': False}), f'Could not retain color at stage {stage}.')
        expected = [env.can_place(row, col) for row in range(15) for col in range(15)]
        require(np.array_equal(mask, expected), f'Mask differs from legal keep placements at stage {stage}.')


def load_openings(data, receipt):
    with np.load(data, allow_pickle=False) as archive:
        rows = {key: archive[key] for key in archive.files}
    boards, stages, colors, last = (rows[name] for name in ('boards', 'stages', 'colors', 'last_moves'))
    returns, split, games = (rows[name] for name in ('returns', 'splits', 'game_ids'))
    g, p = rows['opening_groups'], rows['prefix_groups']
    n = len(boards)
    require(boards.shape == (n, 15, 15) and last.shape == (n, 2) and returns.shape == (n, 2)
            and all(value.shape == (n,) for value in (stages, colors, split, games, g, p, rows['seats'])),
            'Opening columns do not align.')
    require(np.isin(boards, (-1, 0, 1)).all() and np.isin(stages, (1, 2, 3, 4, 5)).all()
            and np.array_equal(colors, np.where(stages % 2 == 0, 1, -1))
            and np.array_equal((boards == 1).sum((1, 2)), (stages + 1) // 2)
            and np.array_equal((boards == -1).sum((1, 2)), stages // 2)
            and np.isin(returns, (0, .5, 1)).all() and np.equal(returns.sum(1), 1).all()
            and np.isin(rows['seats'], (0, 1)).all() and np.issubdtype(last.dtype, np.integer)
            and ((0 <= last) & (last < 15)).all()
            and np.array_equal(boards[np.arange(n), last[:, 0], last[:, 1]], -colors),
            'Opening rows do not represent paired returns from the pre-decision seat.')
    train, test = (split == name for name in ('train', 'test'))
    require((train | test).all() and train.any() and test.any() and
            not set(games[train]) & set(games[test]) and not set(g[train]) & set(g[test]) and
            len(set(zip(games.tolist(), stages.tolist()))) == n and
            all(_opening_sha256(board) == key for board, key in zip(boards, p)), 'Opening independence or D4 proof failed.')
    counts = {name: dict(Counter(map(str, stages[split == name]))) for name in ('train', 'test')}
    require(counts == receipt['stage_by_split'] and n == receipt['decisions'] and len(set(games)) == receipt['games'],
            'Opening source does not match its receipt.')
    masks = np.stack([renju_swap_placement_mask(board, int(stage)) for board, stage in zip(boards, stages)])
    return rows, (boards, colors, masks, last), (2 * (1 - returns[:, 0])).astype(np.int64)


def ordinary(shards, cap=None):
    columns = {name: [] for name in (*FEATURES, 'outcomes', 'game_ids')}
    for path in shards:
        block = load_shard(path, 'renju')
        for name in columns:
            columns[name].append(block[name])
    rows = {name: np.concatenate(parts) for name, parts in columns.items()}
    game_ids, colors = rows['game_ids'], rows['players']
    if cap is None:
        indices = np.arange(len(colors))
    else:
        rng = np.random.default_rng(SEED)
        seen, selected = set(), []
        for color in (1, -1):
            candidates = rng.permutation(np.flatnonzero(colors == color))
            accepted = 0
            for i in candidates:
                if game_ids[i] in seen:
                    continue
                seen.add(game_ids[i])
                selected.append(int(i))
                accepted += 1
                if accepted == cap // 2:
                    break
            require(accepted == cap // 2, 'Not enough ordinary replay games of both mover colors.')
        indices = np.array(selected)
    return tuple(rows[name][indices] for name in FEATURES), rows['outcomes'][indices], rows['game_ids'][indices]


def bank(network, inputs, torch, name):
    boards, player, masks, last = inputs
    # Identical early openings can share a forward without combining outcomes.
    combined = np.ascontiguousarray(np.column_stack((boards.reshape(-1, 225), player, last)))
    _, unique, inverse = np.unique(combined, axis=0, return_index=True, return_inverse=True)
    pooled = []
    with torch.inference_mode():
        for step in range(0, len(unique), 4):
            ix = unique[step:step+4]
            features, _ = _position_batch(boards[ix], player[ix], masks[ix], last[ix])
            trunk = network.trunk(torch.from_numpy(features))
            pooled.append(network.wdl[:4](trunk).numpy())
            if step == 0 or (step + len(ix)) % 64 == 0 or step + len(ix) == len(unique):
                emit('feature_bank', split=name, unique_done=step+len(ix), unique_total=len(unique))
    return np.concatenate(pooled)[inverse]


def frozen_features(out, network, samples, torch):
    path, receipt = out / 'frozen-features.npz', out / 'frozen-features.json'
    if receipt.exists():
        sealed(path, json.loads(receipt.read_text())['sha256'])
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in samples}
    values = {name: bank(network, inputs, torch, name) for name, inputs in samples.items()}
    save(path, lambda stream: np.savez_compressed(stream, **values))
    json_save(receipt, {'sha256': _hash_file(path)})
    return values


def fit_head(out, plan, predictor, features, labels, use_train):
    torch = predictor._torch
    loss_fn = torch.nn.functional
    base = predictor._network.wdl[4:]
    candidate = deepcopy(base).requires_grad_(True)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=plan['learning_rate'])
    opening = torch.from_numpy(features['opening'][use_train])
    targets = torch.from_numpy(labels[use_train])
    keep_normal = torch.from_numpy(features['ordinary_train'])
    with torch.no_grad():
        old_normal = base(keep_normal).softmax(1)
    path = out / 'head-resume.pt'
    history = []
    if path.exists():
        prior = torch.load(path, map_location='cpu', weights_only=True)
        require(prior['plan'] == plan, 'Resume checkpoint belongs to a different fit.')
        candidate.load_state_dict(prior['head'])
        optimizer.load_state_dict(prior['optimizer'])
        history = prior['history']
        emit('resume', next_epoch=len(history)+1)
    for epoch in range(len(history)+1, plan['epochs']+1):
        candidate.train()
        optimizer.zero_grad(set_to_none=True)
        phase_loss = loss_fn.cross_entropy(candidate(opening), targets)
        preservation = loss_fn.kl_div(candidate(keep_normal).log_softmax(1),
                                      old_normal, reduction='batchmean')
        loss = phase_loss + plan['ordinary_kl_weight'] * preservation
        loss.backward()
        optimizer.step()
        row = {'epoch': epoch, 'opening_nll': phase_loss.item(), 'ordinary_kl': preservation.item()}
        history.append(row)
        save(path, lambda stream: torch.save({'plan': plan, 'history': history, 'head': candidate.state_dict(),
                                             'optimizer': optimizer.state_dict()}, stream))
        if epoch == 1 or epoch % 10 == 0 or epoch == plan['epochs']:
            emit('fit', **row)
    return candidate.eval(), history


def value_metrics(wdl, targets):
    if not len(targets):
        return None
    actual = np.clip(wdl[np.arange(len(targets)), targets], 1e-12, 1)
    return {'nll': float(-np.log(actual).mean()), 'accuracy': float(np.mean(wdl.argmax(1) == targets)),
            'outcomes_win_draw_loss': np.bincount(targets, minlength=3).tolist()}


def paired_interval(first, second, game_ids):
    # Positions in a game remain together in every resample.
    order = np.unique(game_ids, return_inverse=True)[1]
    totals = np.bincount(order, weights=second-first)
    counts = np.bincount(order)
    ids = np.random.default_rng(SEED).integers(len(counts), size=(2000, len(counts)))
    interval = np.quantile(totals[ids].sum(1) / counts[ids].sum(1), [.025, .975]).tolist()
    return {'change': float(np.mean(second-first)), 'paired_game_bootstrap_95': interval}


def opening_report(rows, labels, baseline, experimental):
    train, test = (rows['splits'] == name for name in ('train', 'test'))
    prefix, games = rows['prefix_groups'], rows['game_ids']
    seen = np.isin(prefix, np.unique(prefix[train]))
    returns = rows['returns']
    choices = [(wdl[:, 2] > wdl[:, 0]).astype(np.int64) for wdl in (baseline, experimental)]
    scores = [returns[np.arange(len(returns)), actions] for actions in choices]

    def group(mask):
        data = {'positions': int(mask.sum()), 'games': len(set(games[mask])), 'd4_prefixes': len(set(prefix[mask]))}
        if not data['positions']:
            return data
        for name, wdl, actions, payoff in zip(('g2_anchor', 'fitted'), (baseline, experimental), choices, scores):
            data[name] = {**value_metrics(wdl[mask], labels[mask]), 'swap_rate': float(actions[mask].mean()),
                          'seat_score': float(payoff[mask].mean())}
        data['decision_change_rate'] = float((choices[0][mask] != choices[1][mask]).mean())
        data['seat_score_change'] = paired_interval(scores[0][mask], scores[1][mask], games[mask])
        return data

    return {'train': group(train), 'test': group(test), 'test_unseen_prefix': group(test & ~seen),
            'stages': {str(stage): {
                'train': group(train & (rows['stages'] == stage)),
                'test': group(test & (rows['stages'] == stage)),
                'test_seen_prefix': group(test & seen & (rows['stages'] == stage)),
                'test_unseen_prefix': group(test & ~seen & (rows['stages'] == stage)),
            } for stage in range(1, 6)}}


def write_candidate(path, predictor, head, plan, sample, expected):
    torch = predictor._torch
    original = predictor._network.state_dict()
    changed = {}
    for name, value in head.state_dict().items():
        # Sequential slicing preserves the named keys of the original value layers.
        key = f'wdl.{name}'
        require(key in original and original[key].shape == value.shape, f'Incompatible native tensor: {key}')
        changed[key] = value
    differences = [key for key, value in changed.items() if not torch.equal(original[key], value)]
    require(differences, 'Fitted value layer did not change.')
    metadata = dict(predictor.metadata, opening_wdl_schema=SCHEMA,
                    opening_wdl_anchor_sha256=plan['anchor_sha256'], opening_wdl_dataset_sha256=plan['opening_sha256'])
    validate_metadata(metadata, 'renju', 'ultra')
    if not path.exists():
        save(path, lambda stream: torch.save({'model': {**original, **changed}, 'metadata': metadata}, stream))
    loaded = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    require(loaded['metadata'] == metadata and loaded['model'].keys() == original.keys(),
            'Native checkpoint keys or metadata differ.')
    require(all(torch.equal(loaded['model'][key], changed.get(key, tensor)) for key, tensor in original.items()),
            'Native checkpoint changed weights outside the intended head or mismatches the resume.')
    del loaded
    old_policy, _ = predictor.predict_batch(*sample)
    new = TorchPredictor(path, 'renju', 'ultra', provider='cpu', precision='fp32')
    new_policy, wdl = new.predict_batch(*sample)
    require(np.array_equal(old_policy, new_policy) and np.allclose(wdl, expected, atol=3e-5, rtol=3e-5),
            'The standard native loader did not preserve policy or reproduce fitted value.')
    architecture = {name: metadata[name] for name in ('schema', 'profile', 'residual_blocks', 'channels', 'features')}
    return {'sha256': _hash_file(path), 'architecture': architecture, 'changed_tensors': differences,
            'parameters': sum(p.numel() for p in predictor._network.parameters()),
            'verified_native_positions': len(expected), 'policy_bitwise_unchanged': True,
            'opening_wdl_schema': metadata['opening_wdl_schema'], 'export_source_sha256': _hash_file(Path(__file__))}


def run(args):
    import torch

    require(args.epochs > 0 and 1 <= args.threads <= 12, 'Use positive epochs and between one and twelve CPU threads.')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    verify_placement_masks()
    root = args.project / 'runs' / 'renju-ultra-neural-iteration-v1' / 'formal'
    g2 = root / 'generation-2'
    anchor = g2 / 'fit' / 'model.pt'
    ref = json.loads(sealed(g2 / 'completed-generation.json', G2_COMPLETE_SHA).read_text())
    receipt = json.loads(sealed(args.data_dir / 'receipt.json', args.receipt_sha256).read_text())
    require(ref['fit']['sha256'] == G2_SHA == receipt['checkpoint_sha256'] and
            receipt['schema'] == 'renju-swap-monte-carlo-v1', 'Wrong G2 anchor or opening schema.')
    rows, opening, labels = load_openings(sealed(args.data_dir / 'swap.npz', receipt['dataset_sha256']), receipt)
    train_set = ref['selfplay']['shard_sha256']
    val_set = ref['validation']['shard_sha256']
    train, train_targets, train_games = ordinary(
        [sealed(g2 / 'data' / 'shards' / name, digest) for name, digest in sorted(train_set.items())], PROTECT_GAMES)
    validation, val_targets, val_games = ordinary(
        [sealed(root / 'validation' / 'shards' / name, digest) for name, digest in sorted(val_set.items())])
    require(len(val_games) == ref['validation']['positions'] and len(set(val_games)) == ref['validation']['games']
            and not set(train_games) & set(val_games)
            and not set(rows['game_ids']) & (set(train_games) | set(val_games)), 'Ordinary and opening data overlap by game.')
    plan = {'schema': SCHEMA, 'seed': SEED, 'threads': args.threads, 'epochs': args.epochs, 'learning_rate': 0.001,
            'ordinary_kl_weight': 4.0, 'anchor_sha256': G2_SHA, 'g2_complete_sha256': G2_COMPLETE_SHA,
            'opening_sha256': receipt['dataset_sha256'], 'opening_receipt_sha256': args.receipt_sha256,
            'source_sha256': _hash_file(Path(__file__)), 'normal_train': train_set, 'normal_evaluation': val_set,
            'normal_replay_game_ids': train_games.tolist()}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / 'plan.json'
    if plan_path.exists():
        require(json.loads(plan_path.read_text()) == plan, 'Output directory belongs to a different fit.')
    else:
        json_save(plan_path, plan)
    sealed(anchor, G2_SHA)
    predictor = TorchPredictor(anchor, 'renju', 'ultra', provider='cpu', precision='fp32')
    require(predictor.metadata['calibration'] == 'unvalidated', 'The fit expects G2 direct uncalibrated WDL.')
    emit('inputs_verified', opening_positions=len(labels), protected_positions=len(train_games),
         normal_validation_positions=len(val_games), anchor_sha256=G2_SHA)
    samples = {'opening': opening, 'ordinary_train': train, 'ordinary_validation': validation}
    features = frozen_features(out, predictor._network, samples, torch)
    head, history = fit_head(out, plan, predictor, features, labels, rows['splits'] == 'train')
    with torch.inference_mode():
        logits = {name: (predictor._network.wdl[4:](torch.from_numpy(value)), head(torch.from_numpy(value)))
                  for name, value in features.items()}
        outcomes = {name: tuple(item.softmax(1).numpy() for item in pair) for name, pair in logits.items()}
        training_shift = torch.nn.functional.kl_div(logits['ordinary_train'][1].log_softmax(1),
                                                   logits['ordinary_train'][0].softmax(1), reduction='batchmean')
        val_shift = torch.nn.functional.kl_div(logits['ordinary_validation'][1].log_softmax(1),
                                              logits['ordinary_validation'][0].softmax(1), reduction='batchmean')
    opens = outcomes['opening']
    normal = outcomes['ordinary_validation']
    opening_summary = opening_report(rows, labels, *opens)
    regular = {'positions': len(val_targets), 'games': len(set(val_games)), 'g2_anchor': value_metrics(normal[0], val_targets),
               'fitted': value_metrics(normal[1], val_targets), 'mean_kl_divergence_from_g2': max(0., val_shift.item()),
               'protection_train_positions': len(train_targets), 'protection_train_games': len(set(train_games)),
               'protection_train_kl': max(0., training_shift.item())}
    emit('metrics_ready', opening=opening_summary['test'], unseen=opening_summary['test_unseen_prefix'], ordinary=regular)
    chosen = np.array([np.flatnonzero((rows['splits'] == 'test') & (rows['stages'] == stage))[0]
                       for stage in (1, 4, 5)])
    sample = tuple(np.concatenate((a[chosen], b[:1])) for a, b in zip(opening, validation))
    expected = np.concatenate((opens[1][chosen], normal[1][:1]))
    native = write_candidate(out / 'model.pt', predictor, head, plan, sample, expected)
    report = {'plan': plan, 'candidate': native, 'opening': opening_summary, 'ordinary_validation': regular,
              'fitting_history': history, 'promotion': 'experimental_unpromoted',
              'interpretation': ('One fixed observed continuation per opening game; measured seat score is a paired '
                                 'Monte Carlo replay under the generating policy. The fourth-stage offer is outside '
                                 'these returns. Early D4 prefixes may repeat across disjoint six-stone opening families.')}
    json_save(out / 'report.json', report)
    save(out / 'predictions.npz', lambda stream: np.savez_compressed(
        stream, stages=rows['stages'], game_ids=rows['game_ids'], splits=rows['splits'], prefix_groups=rows['prefix_groups'],
        opening_groups=rows['opening_groups'], returns=rows['returns'], opening_base=opens[0], opening_fitted=opens[1],
        validation_game_ids=val_games, validation_targets=val_targets, validation_base=normal[0], validation_fitted=normal[1]))
    artifacts = ('model.pt', 'report.json', 'predictions.npz', 'head-resume.pt', 'frozen-features.npz', 'plan.json')
    checksums = ''.join(f'{native["sha256"] if name == "model.pt" else _hash_file(out / name)}  {name}\n' for name in artifacts)
    save(out / 'SHA256SUMS.txt', lambda stream: stream.write(checksums.encode()))
    json_save(out / 'done', {'report_sha256': _hash_file(out / 'report.json'), 'candidate_sha256': native['sha256']})
    emit('complete', candidate=native)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--threads', type=int, default=8)
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
