"""Compare v3 to the immediately preceding v2, with identical move budgets."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine
from env import GomokuEnv


def run(seconds, pairs):
    spec = importlib.util.spec_from_file_location("engine_v2", Path(__file__).with_name("engine_v2.py"))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    report = {"baseline": "v2", "seconds": seconds, "games": [], "fixed_depth": [],
              "hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                         for name in ("engine.py", "benchmarks/engine_v2.py")}}
    samples = [[(7, 7)], [(7, 7), (8, 8), (6, 8), (7, 8)],
               [(7, 7), (8, 8), (7, 6), (6, 6), (8, 7), (6, 7)]]
    for moves in samples:
        env = GomokuEnv()
        for move in moves:
            env.step(*move)
        timings, nodes = {}, {}
        for name, module in (("v2", old), ("v3", engine)):
            module.get_alphago_analysis_live(env.board, 2, env.current_player,
                                             time_limit=None, use_cache=False)
            times, counts = [], []
            for _ in range(3):
                stats = {}
                module.get_alphago_analysis_live(env.board, 3, env.current_player,
                                                 time_limit=None, use_cache=False, stats=stats)
                times.append(stats["elapsed"])
                counts.append(stats["nodes"])
            timings[name], nodes[name] = statistics.median(times), statistics.median(counts)
        report["fixed_depth"].append({"opening": moves, "seconds": timings, "nodes": nodes})
    print("Fixed-depth samples:", report["fixed_depth"], flush=True)
    openings = [samples[0], samples[1][:3], samples[2][:5],
                [(7, 7), (6, 7), (8, 6)],
                [(7, 7), (8, 7), (6, 6), (8, 8), (7, 9)],
                [(7, 7), (6, 6), (6, 8), (8, 6), (7, 9)]]
    for pair in range(pairs):
        for color in (1, -1):
            env = GomokuEnv()
            opening = openings[pair % len(openings)]
            for move in opening:
                env.step(*move)
            game = {"pair": pair, "v3_color": color, "opening": opening, "moves": []}
            while not env.game_over:
                player = env.current_player
                module = engine if player == color else old
                stats = {}
                results = module.get_alphago_analysis_live(env.board, 10, player,
                                                           time_limit=seconds, use_cache=False, stats=stats)
                move = results[0]["move"]
                assert env.step(*move)
                game["moves"].append({"move": move, "player": player, **stats})
            game.update(winner=env.winner,
                        outcome="win" if env.winner == color else "draw" if env.winner == 0 else "loss")
            report["games"].append(game)
            print(f"Pair {pair+1}, v3 {color:+d}: {game['outcome']}, {len(env.history_log)} plies", flush=True)
            report["summary"] = {key: sum(g["outcome"] == key for g in report["games"])
                                 for key in ("win", "draw", "loss")}
            Path(__file__).with_name("results_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=0.5)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    run(args.seconds, args.pairs)
