"""Derive paired, seat-relative swap targets from complete single-network Renju games."""
import argparse
from collections import Counter
import copy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from records import GameRecord
from selfplay import _opening_sha256
from training_audit import _native_records


def seat_score(env, seat):
    if env.winner == 0:
        return 0.5
    return float(env.seat_for_color(env.winner) == seat)


def swap_examples(payload):
    record = GameRecord.from_dict(payload)
    game = record.position_at(0)
    if game.rules != "renju" or game.match_clock is not None or game.adjudication != "automatic":
        raise ValueError("Expected an untimed, automatic Renju self-play record")
    alternatives = []
    samples = []
    opening = None
    for action in record.actions:
        for alternate in alternatives:
            if not alternate.apply_action(action):
                raise ValueError("Seat exchange changed the legality of a recorded continuation")
        if action["kind"] == "swap":
            stage = len(game.history_log)
            if not 1 <= stage <= 5 or game.phase not in ("swap", "fifth"):
                raise ValueError("Swap decision outside its legal window")
            other = copy.deepcopy(game)
            if not other.apply_action({"kind": "swap", "swap": not action["swap"]}):
                raise ValueError("The opposite swap choice was illegal")
            alternatives.append(other)
            samples.append({"boards": game.board.copy(), "stages": stage, "colors": game.current_player,
                            "seats": game.actor, "last_moves": game.last_move,
                            "prefix_groups": _opening_sha256(game.board), "observed_swaps": action["swap"]})
        if not game.apply_action(action):
            raise ValueError("Invalid complete game")
        if opening is None and len(game.history_log) == 6:
            opening = _opening_sha256(game.board)
    if not opening or not game.game_over or game.winner != record.winner:
        raise ValueError("Self-play game has no verified outcome")
    for sample, alternate in zip(samples, alternatives):
        if (not alternate.game_over or alternate.winner != game.winner or alternate.reason != game.reason
                or not np.array_equal(alternate.board, game.board)
                or alternate.seat_for_color(1) == game.seat_for_color(1)):
            raise ValueError("The counterfactual must preserve the physical game and exchange its seats")
        keep, swap = (alternate, game) if sample["observed_swaps"] else (game, alternate)
        sample["opening_groups"] = opening
        sample["returns"] = (seat_score(keep, sample["seats"]), seat_score(swap, sample["seats"]))
    return samples


def build(shards, checkpoint, out):
    rows, sources, game_ids = [], {}, set()
    for path in shards:
        with np.load(path, allow_pickle=False) as shard:
            spec = json.loads(shard["generation_spec"].item())
            if (spec["rules"] != "renju" or spec["model_sha256"] != checkpoint or
                    spec.get("opponent_sha256") not in (None, checkpoint)):
                raise ValueError(f"Expected the same frozen neural model on both sides in {path}")
            games = _native_records(shard, shard["game_ids"], path)
            if not games or not game_ids.isdisjoint(games):
                raise ValueError(f"Missing native records or repeated game IDs in {path}")
            game_ids.update(games)
        sources[path.name] = sha256(path.read_bytes()).hexdigest()
        for game_id, payload in games.items():
            samples = swap_examples(payload)
            group = samples[0]["opening_groups"]
            split = "test" if int(group[:8], 16) % 5 == 0 else "train"
            rows.extend(dict(sample, game_ids=game_id, splits=split) for sample in samples)
    groups = {split: {r["opening_groups"] for r in rows if r["splits"] == split} for split in ("train", "test")}
    if not all(groups.values()) or not groups["train"].isdisjoint(groups["test"]):
        raise ValueError("Need two nonempty, disjoint sets of six-stone opening groups")
    out.mkdir(parents=True, exist_ok=False)
    arrays = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    with (out / "swap.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    counts = {split: dict(Counter(r["stages"] for r in rows if r["splits"] == split)) for split in groups}
    summary = {"schema": "renju-swap-monte-carlo-v1", "checkpoint_sha256": checkpoint,
               "games": len(game_ids), "decisions": len(rows), "stage_by_split": counts,
               "games_by_split": {s: len(set(arrays["game_ids"][arrays["splits"] == s])) for s in groups},
               "sources": sources, "dataset_sha256": sha256((out / "swap.npz").read_bytes()).hexdigest(),
               "interpretation": "One matched physical continuation under the generating policy per decision. "
                                 "Returns are seat scores for keep and swap. The fourth-move offer is a separate action."}
    (out / "receipt.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.shards, args.checkpoint_sha256, args.out)
