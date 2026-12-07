"""One cancellable search worker; pygame and game state stay on the UI thread."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
import sys
import threading

from app_paths import data_directory, install_model_directory
from engine import (get_alphago_analysis_live, get_neural_analysis, legal_move_mask,
                    rank_renju_swap, rank_white_sixth, white_sixth_scores)
from env import FREESTYLE, RENJU
from model import DISTILLED_PROFILES, OnnxModel, PROFILES


class AnalysisWorker:
    def __init__(self, profile="light", model_path=None, provider="cpu", model_rules=None):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gomoku")
        self.messages = Queue()
        self.cancel_event = None
        self.future = None
        self.version = 0
        self.closed = False
        self.table = {}
        self.search_profile = None
        self.profile = profile
        self.provider = provider
        self.model_path = Path(model_path) if model_path else None
        self.model_rules = model_rules
        self.model_key = None
        self.model = None
        self.model_error = None

    def model_status(self, rules, profile):
        """Report the resolved artifact or the missing requested path without loading it."""
        supported = profile in PROFILES or (rules == FREESTYLE and profile in DISTILLED_PROFILES)
        if not supported:
            return {"path": None, "exists": False, "explicit": False}
        if (self.model_path is not None and profile == self.profile and
                self.model_rules in (None, rules)):
            return {"path": self.model_path, "exists": self.model_path.is_file(), "explicit": True}
        filename = f"{rules}-{profile}.onnx"
        preferred = install_model_directory()
        directories = [preferred, data_directory(__file__) / "models", Path(__file__).resolve().parent / "models"]
        if getattr(sys, "frozen", False):
            directories.insert(0, Path(sys.executable).resolve().parent / "models")
        paths = (folder / filename for folder in dict.fromkeys(directories))
        existing = next((path for path in paths if path.is_file()), None)
        return {"path": existing or preferred / filename, "exists": existing is not None, "explicit": False}

    def model_file(self, rules, profile):
        status = self.model_status(rules, profile)
        return status["path"] if status["exists"] else None

    def load_model(self, rules, profile=None, loading=None):
        profile = self.profile if profile is None else profile
        status = self.model_status(rules, profile)
        path = status["path"]
        if not status["exists"]:
            error = f"Model artifact not found: {path}" if path and (status["explicit"] or profile in DISTILLED_PROFILES) else None
            return None, error
        try:
            stat = path.stat()
        except OSError as exc:
            return None, str(exc)
        key = (rules, profile, path, stat.st_size, stat.st_mtime_ns)
        if key != self.model_key:
            self.model_key, self.model, self.model_error = key, None, None
            if loading is not None:
                loading(True)
            try:
                architecture = DISTILLED_PROFILES.get(profile, profile)
                self.model = OnnxModel(path, rules, architecture, provider=self.provider)
            except Exception as exc:
                self.model_error = str(exc)
            finally:
                if loading is not None:
                    loading(False)
        return self.model, self.model_error

    def cancel(self):
        self.version += 1
        if self.cancel_event is not None:
            self.cancel_event.set()
        if self.future is not None:
            self.future.cancel()
        return self.version

    def start_white_sixth(self, board, moves, profile="ultra"):
        snapshot = board.copy()
        return self._start_opening(
            {"kind": "move", "move": moves[0]},
            lambda model: {"kind": "move", "move": rank_white_sixth(snapshot, moves, model)},
            profile,
        )

    def start_renju_swap(self, board, stage, color, last_move, fallback, profile="ultra", sixth=None):
        snapshot = board.copy()

        def decide(model):
            if model.metadata.get("opening_wdl_schema") == "renju-swap-wdl-v1":
                swap = rank_renju_swap(snapshot, stage, color, last_move, model)
            elif sixth is not None:
                white_score = float(white_sixth_scores(snapshot, sixth, model).max())
                swap = 1.0 - white_score > white_score
            else:
                return None
            return {"kind": "swap", "swap": bool(swap)}

        return self._start_opening(fallback, decide, profile)

    def _start_opening(self, fallback, decide, selected):
        version = self.cancel()
        cancel = self.cancel_event = threading.Event()

        def run():
            action, profile, error = fallback, None, None
            provider, provider_error = None, None
            try:
                if not cancel.is_set():
                    model, error = self.load_model(RENJU, selected, self._loading_callback(version, cancel))
                    if model is not None and not cancel.is_set():
                        decision = decide(model)
                        if decision is not None:
                            action, profile = decision, selected
                            provider = getattr(model, "provider", None)
                            provider_error = getattr(model, "provider_error", None)
            except Exception as exc:
                error = str(exc)
            if not cancel.is_set():
                self.messages.put((version, {"opening_action": action, "is_computing": False, "error": None,
                                             "model_loading": False,
                                             "model_profile": profile, "model_error": error,
                                             "model_provider": provider, "model_provider_error": provider_error}))

        self.future = self.executor.submit(run)
        return version

    def _loading_callback(self, version, cancel):
        def notify(loading):
            if not cancel.is_set():
                self.messages.put((version, {"model_loading": loading, "error": None}))
        return notify

    def start(self, board, player, depth, seconds, diversity=False, persist=False,
              rules=FREESTYLE, last_move=None, allow_model=True, assume_in_progress=False, profile=None,
              *, simulations=None, max_tree_depth=None, strict_depth=False):
        if self.closed:
            raise RuntimeError("Analysis worker is closed.")
        version = self.cancel()
        cancel = self.cancel_event = threading.Event()
        snapshot = board.copy()
        selected = self.profile if profile is None else profile
        requested_simulations = depth * 32 if simulations is None else simulations
        student = rules == FREESTYLE and selected in DISTILLED_PROFILES

        def run():
            search_profile = (len(snapshot), rules, selected, depth if strict_depth else None)
            if self.search_profile != search_profile:
                self.table.clear()
                self.search_profile = search_profile
            policy, wdl, model_error = None, None, None
            calibrated = False
            model_profile, model = None, None
            search_kind = "classical"
            simulations_completed = None

            def callback(results, current, target, focus, done):
                if not cancel.is_set():
                    self.messages.put((version, {
                        "results": [dict(r) for r in results], "live_depth": current,
                        "target_depth": target, "live_focus_move": focus,
                        "is_computing": not done, "error": None,
                        "wdl": wdl if done else None, "wdl_calibrated": done and calibrated,
                        "search_kind": search_kind, "simulations_completed": simulations_completed,
                        "target_simulations": requested_simulations if search_kind == "neural" else None,
                        "model_profile": model_profile, "model_error": model_error, "model_loading": False,
                        "model_provider": getattr(model, "provider", None) if model_profile else None,
                        "model_provider_error": getattr(model, "provider_error", None)}))

            def neural_progress(results, current, target, focus, done):
                nonlocal model_profile, simulations_completed
                if not done and results:
                    model_profile = selected
                    simulations_completed = results[0]["simulations"]
                    callback(results, current, max_tree_depth, focus, False)
            try:
                if not cancel.is_set():
                    if allow_model and len(snapshot) == 15 and (selected in PROFILES or student):
                        model, model_error = self.load_model(rules, selected, self._loading_callback(version, cancel))
                    if model is not None and not cancel.is_set():
                        try:
                            calibrated = model.metadata["calibration"] == "temperature-scaled"
                            accelerated = getattr(model, "provider", self.provider) in ("cuda", "directml")
                            explicit_neural = simulations is not None or max_tree_depth is not None
                            if student or explicit_neural or (selected != "light" and (selected != "large" or accelerated)):
                                stats = {}
                                batch = 8 if accelerated else 2
                                search_kind = "neural"
                                rows = get_neural_analysis(snapshot, player, model, rules=rules, last_move=last_move,
                                                           time_limit=seconds, simulations=requested_simulations,
                                                           batch_size=batch, max_tree_depth=max_tree_depth,
                                                           cancel_event=cancel, stats=stats, progress_callback=neural_progress)
                                if rows and rows[0]["source"] != "rule_tactic":
                                    wdl = stats["root_wdl"]
                                if stats.get("forward_calls", 0):
                                    model_profile = selected
                                simulations_completed = stats["completed_simulations"]
                                callback(rows, stats["depth"], max_tree_depth, None, True)
                                return
                            mask = legal_move_mask(snapshot, player, rules)
                            if mask.any():
                                policy, wdl = model.predict(snapshot, player, mask, last_move)
                                model_profile = selected
                        except Exception as exc:
                            policy, wdl, calibrated, model_error = None, None, False, str(exc)
                            model_profile, search_kind, simulations_completed = None, "classical", None
                get_alphago_analysis_live(snapshot, depth, player, callback,
                                          diversity_mode=diversity, time_limit=seconds,
                                          cancel_event=cancel, persist=persist,
                                          transposition_table=self.table, rules=rules, policy=policy,
                                          assume_in_progress=assume_in_progress,
                                          use_cache=not assume_in_progress and not strict_depth)
            except Exception as exc:
                if not cancel.is_set():
                    self.messages.put((version, {"is_computing": False, "model_loading": False,
                                                  "results": [], "error": str(exc), "model_provider": None,
                                                  "model_provider_error": None}))
        self.future = self.executor.submit(run)
        return version

    def poll(self):
        latest = None
        while True:
            try:
                version, message = self.messages.get_nowait()
            except Empty:
                return latest
            if version == self.version:
                latest = message

    def close(self):
        self.cancel()
        self.closed = True
        self.executor.shutdown(wait=True)
