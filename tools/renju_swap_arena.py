"""Compare learned versus sampled Taraguchi-10 swaps from the first move."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from engine import (legal_move_mask, rank_renju_swap, rank_white_sixth,
                    sample_renju_opening_action, white_sixth_candidates)
from env import GomokuEnv, RENJU
from records import GameRecord
from selfplay import SearchSettings, _play_action, _teacher_policy
from train import TorchPredictor, _sha256


def play(seed, candidate_seat, candidate, reference, settings, continuation=None, *, stage_prior=None):
    game = GomokuEnv(rules=RENJU)
    decisions = []
    while game.opening:
        rng = np.random.default_rng(np.random.SeedSequence([seed, len(game.actions)]))
        if game.phase == "place" and len(game.history_log) == 5:
            moves = white_sixth_candidates(game, rng)
            action = {"kind": "move", "move": rank_white_sixth(game.board, moves, reference)}
        else:
            action = sample_renju_opening_action(game, rng, settings.offer_rate)
        if action["kind"] == "swap":
            sampled = action["swap"]
            stage = len(game.history_log)
            comparator = sampled if stage_prior is None else stage_prior[stage]
            if game.actor == candidate_seat:
                action["swap"] = bool(rank_renju_swap(game.board, stage,
                                                     game.current_player, game.last_move, candidate))
            else:
                action["swap"] = comparator
            decisions.append({"stage": stage, "seat": game.actor,
                              "color": game.current_player, "sampled_swap": sampled,
                              "comparator_swap": comparator, "swap": action["swap"]})
        _play_action(game, action)
    colors = {color: game.seat_for_color(color) for color in (1, -1)}
    color_placement = [row["move"] for row in game.history_log]
    if continuation is None:
        start = len(game.actions)
        while not game.game_over:
            mask = legal_move_mask(game.board, game.current_player, RENJU)
            if not mask.any():
                _play_action(game, {"kind": "pass"})
                continue
            policy = _teacher_policy(game, mask, settings, reference, None)
            _play_action(game, {"kind": "move", "move": divmod(int(np.argmax(policy)), game.board_size)})
        continuation = (color_placement, game.actions[start:], game.winner, game.reason)
    else:
        placement, actions, expected_winner, expected_reason = continuation
        if color_placement != placement:
            raise RuntimeError("A seat choice changed the controlled opening's physical moves")
        for action in actions:
            _play_action(game, action)
        if not game.game_over or (game.winner, game.reason) != (expected_winner, expected_reason):
            raise RuntimeError("The paired replay changed the physical game result")
    winner = colors[game.winner] if game.winner else None
    record = GameRecord.from_env(game)
    result = {"candidate_seat": candidate_seat, "candidate_final_color": 1 if colors[1] == candidate_seat else -1,
            "winner_color": game.winner, "winner_seat": winner, "points": 0.5 if winner is None else int(winner == candidate_seat),
            "decisions": decisions, "record": record.to_dict(), "sgf": record.to_sgf()}
    return result, continuation


def seal(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        temporary = Path(stream.name)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stage_prior = None
    if args.prior_data is not None:
        with np.load(args.prior_data, allow_pickle=False) as data:
            training = data["splits"] == "train"
            stages = data["stages"]
            returns = data["returns"]
        stage_prior = {}
        for stage in range(1, 6):
            values = returns[training & (stages == stage)]
            if not len(values):
                raise ValueError(f"No training samples at swap stage {stage}")
            stage_prior[stage] = bool(values[:, 1].mean() > values[:, 0].mean())
    protocol = {"schema": "gomoku-renju-swap-arena-v2",
                "design": "paired full opening, swap decisions only, identical searched color continuation",
                "candidate_sha256": _sha256(args.candidate), "reference_sha256": _sha256(args.reference),
                "seed": args.seed, "pairs": args.pairs, "simulations": args.simulations, "provider": args.provider,
                "swap_comparator": "training stage prior" if stage_prior is not None else "sampled",
                "stage_prior": {str(k): v for k, v in stage_prior.items()} if stage_prior is not None else None,
                "prior_data_sha256": _sha256(args.prior_data) if args.prior_data is not None else None}
    manifest = out / "protocol.json"
    if not manifest.exists():
        seal(manifest, protocol)
    elif json.loads(manifest.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Arena settings differ from the saved protocol")
    settings = SearchSettings(RENJU, seconds=0, search="puct", explore_plies=0, simulations=args.simulations,
                              batch_size=8, offer_rate=0.25, provider=args.provider, precision="fp32")
    candidate = TorchPredictor(args.candidate, RENJU, "ultra", provider=args.provider)
    if candidate.metadata.get("opening_wdl_schema") != "renju-swap-wdl-v1":
        raise ValueError("The candidate does not declare the trained swap interface")
    reference = TorchPredictor(args.reference, RENJU, "ultra", provider=args.provider)
    seeds = np.random.SeedSequence(args.seed).generate_state(args.pairs)
    results = []
    for i, raw_seed in enumerate(seeds):
        seed = int(raw_seed)
        receipt = out / f"pair-{i:04d}.json"
        if receipt.exists():
            pair = json.loads(receipt.read_text(encoding="utf-8"))
            if pair["seed"] != seed or {row["candidate_seat"] for row in pair["games"]} != {0, 1}:
                raise ValueError(f"Invalid saved pair {receipt}")
        else:
            first, continuation = play(seed, 0, candidate, reference, settings, stage_prior=stage_prior)
            second, _ = play(seed, 1, candidate, reference, settings, continuation, stage_prior=stage_prior)
            pair = {"seed": seed, "games": [first, second]}
            seal(receipt, pair)
        results.append(pair)
        print(json.dumps({"pair": i, "points": sum(game["points"] for game in pair["games"])}), flush=True)
    points = np.asarray([sum(g["points"] for g in p["games"]) * 0.5 for p in results])
    rng = np.random.default_rng(args.seed + 1)
    choices = rng.integers(0, len(points), (10_000, len(points)))
    color_rows = Counter((g["candidate_final_color"], g["points"]) for p in results for g in p["games"])
    by_stage = Counter(d["stage"] for p in results for g in p["games"] for d in g["decisions"]
                       if d["seat"] == g["candidate_seat"] and d["swap"] != d["comparator_swap"])
    summary = {**protocol, "games": 2 * len(points), "score": float(points.mean()),
               "seed_paired_ci95": np.quantile(points[choices].mean(axis=1), [0.025, 0.975]).tolist(),
               "results_by_final_color": [{"color": c, "points": p, "games": n}
                                           for (c, p), n in sorted(color_rows.items())],
               "changed_decisions_vs_comparator_by_stage": dict(by_stage)}
    summary_path = out / "summary.json"
    if not summary_path.exists():
        seal(summary_path, summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--prior-data", type=Path, help="Compare against a stage prior learned from this NPZ's training rows.")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    run(args)
