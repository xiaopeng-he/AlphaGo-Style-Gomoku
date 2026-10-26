"""Reproducible, cache-free comparison with the original engine snapshot."""
import argparse
import contextlib
import importlib.util
import io
import json
import platform
import statistics
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine
from env import GomokuEnv


class Deadline(Exception):
    pass


class Legacy:
    def __init__(self):
        spec = importlib.util.spec_from_file_location("legacy", Path(__file__).with_name("legacy_engine.py"))
        self.module = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(self.module)
        self.module.memory_db.clear()
        self.module.save_memory = lambda: None
        original_search = self.module.minimax_alpha_beta
        original_moves = self.module.get_ordered_moves_smart
        def search(*args, **kwargs):
            if time.perf_counter() >= self.deadline:
                raise Deadline
            return original_search(*args, **kwargs)
        def moves(*args, **kwargs):
            result = original_moves(*args, **kwargs)
            if self.fallback is None and result:
                self.fallback = tuple(result[0])
            return result
        self.module.minimax_alpha_beta = search
        self.module.get_ordered_moves_smart = moves

    def choose(self, board, player, seconds, seed):
        random.seed(seed)
        self.module.memory_db.clear()
        self.fallback = None
        completed, depth = [], 0
        def callback(results, current, target, focus, done):
            nonlocal completed, depth
            if results and focus is None:
                completed = list(results)
                depth = current
        start = time.perf_counter()
        self.deadline = start + seconds
        try:
            self.module.get_alphago_analysis_live(board.copy(), 4, player, callback)
        except Deadline:
            pass
        elapsed = time.perf_counter() - start
        move = tuple(completed[0]['move']) if completed else self.fallback
        return move, {"elapsed": elapsed, "depth": depth}


def choose_new(board, player, seconds):
    stats = {}
    results = engine.get_alphago_analysis_live(board, 10, player, time_limit=seconds,
                                               use_cache=False, stats=stats)
    return results[0]['move'], stats


def tactical_cases():
    cases = []
    for axis, (dx, dy) in enumerate(engine.DIRECTIONS):
        for gap in (0, 2, 4):
            for player in (1, -1):
                board = np.zeros((15, 15), dtype=np.int8)
                start = (5, 9) if dy < 0 else (5, 5)
                for k in range(-1, 6):
                    if k != gap:
                        board[start[0] + k * dx, start[1] + k * dy] = player if 0 <= k < 5 else -player
                expected = (start[0] + gap * dx, start[1] + gap * dy)
                cases.append((f"axis{axis}-gap{gap}-color{player}", board, -player, {expected}))
    # The defensive threat competes with the mover's tempting open three.
    for axis in range(2):
        board = np.zeros((15, 15), dtype=np.int8)
        board[3:7, 3] = -1
        board[2, 3] = 1
        board[7:10, 9] = 1
        if axis:
            board = board.T.copy()
        expected = (3, 7) if axis else (7, 3)
        cases.append((f"defense-over-attack-{axis}", board, 1, {expected}))
    return cases


def run(seconds=0.3, pairs=3):
    legacy = Legacy()
    report = {"seconds_per_move": seconds, "seed": 217, "rules": "freestyle, >=5 wins",
              "baseline": "original engine, deadline wrapper, last completed iteration or original heat fallback",
              "cache": "disabled for both", "tactics": [], "games": [],
              "runtime": {"python": sys.version, "numpy": np.__version__,
                          "platform": platform.platform(), "processor": platform.processor()}}
    # Warm imports before timing the same two-ply opening search.
    opening_board = np.zeros((15, 15), dtype=np.int8)
    opening_board[7, 7] = 1
    legacy.choose(opening_board, -1, 30, 217)
    engine.get_alphago_analysis_live(opening_board, 2, -1, time_limit=None, use_cache=False)
    old_times, new_times = [], []
    for seed in range(5):
        _, stats = legacy.choose(opening_board, -1, 30, seed)
        old_times.append(stats["elapsed"])
        stats = {}
        engine.get_alphago_analysis_live(opening_board, 2, -1, time_limit=None, use_cache=False, stats=stats)
        new_times.append(stats["elapsed"])
    report["two_ply_opening"] = {"legacy_seconds": old_times, "new_seconds": new_times,
                                 "median_speedup": statistics.median(old_times) / statistics.median(new_times)}
    print("Two-ply warm speedup:", round(report["two_ply_opening"]["median_speedup"], 1), flush=True)
    for index, (name, board, player, acceptable) in enumerate(tactical_cases()):
        old_move, old_stats = legacy.choose(board, player, seconds, 217 + index)
        new_move, new_stats = choose_new(board, player, seconds)
        report["tactics"].append({"name": name, "legacy_pass": old_move in acceptable,
                                  "new_pass": new_move in acceptable,
                                  "legacy": old_stats, "new": new_stats})
    print("Tactics:", sum(c["legacy_pass"] for c in report["tactics"]),
          "->", sum(c["new_pass"] for c in report["tactics"]), "/", len(report["tactics"]), flush=True)
    openings = [[(7, 7)], [(7, 7), (8, 8), (6, 8)],
                [(7, 7), (7, 8), (8, 7), (6, 7), (8, 9)],
                [(7, 7), (6, 7), (8, 6)],
                [(7, 7), (8, 7), (6, 6), (8, 8), (7, 9)],
                [(7, 7), (6, 6), (6, 8), (8, 6), (7, 9)]]
    for pair in range(pairs):
        for new_color in (1, -1):
            env = GomokuEnv()
            opening = openings[pair % len(openings)]
            for move in opening:
                env.step(*move)
            log = []
            while not env.game_over:
                player = env.current_player
                if player == new_color:
                    move, stats = choose_new(env.board, player, seconds)
                else:
                    move, stats = legacy.choose(env.board, player, seconds, 217 + pair * 225 + len(log))
                if move is None or not env.step(*move):
                    raise AssertionError(f"Illegal move: {move}")
                log.append({"player": player, "move": move, **stats})
            outcome = "win" if env.winner == new_color else "draw" if env.winner == 0 else "loss"
            report["games"].append({"pair": pair, "new_color": new_color,
                                     "opening": opening, "outcome": outcome,
                                     "winner": env.winner, "moves": log})
            print(f"Pair {pair + 1}, new color {new_color:+d}: {outcome}, {len(env.history_log)} plies", flush=True)
            Path(__file__).with_name("results.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8")
    report["summary"] = {name: sum(g["outcome"] == name for g in report["games"])
                          for name in ("win", "draw", "loss")}
    Path(__file__).with_name("results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["summary"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=0.3)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    run(args.seconds, args.pairs)
