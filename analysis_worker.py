"""One cancellable search worker; pygame and game state stay on the UI thread."""
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
import threading

from engine import get_alphago_analysis_live


class AnalysisWorker:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gomoku")
        self.messages = Queue()
        self.cancel_event = None
        self.future = None
        self.version = 0
        self.closed = False
        self.table = {}
        self.board_size = None

    def cancel(self):
        self.version += 1
        if self.cancel_event is not None:
            self.cancel_event.set()
        if self.future is not None:
            self.future.cancel()
        return self.version

    def start(self, board, player, depth, seconds, diversity=False, persist=False):
        if self.closed:
            raise RuntimeError("Analysis worker is closed.")
        version = self.cancel()
        cancel = self.cancel_event = threading.Event()
        snapshot = board.copy()

        def run():
            if self.board_size != len(snapshot):
                self.table.clear()
                self.board_size = len(snapshot)
            def callback(results, current, target, focus, done):
                if not cancel.is_set():
                    self.messages.put((version, {
                        "results": [dict(r) for r in results], "live_depth": current,
                        "target_depth": target, "live_focus_move": focus,
                        "is_computing": not done, "error": None}))
            try:
                get_alphago_analysis_live(snapshot, depth, player, callback,
                                          diversity_mode=diversity, time_limit=seconds,
                                          cancel_event=cancel, persist=persist,
                                          transposition_table=self.table)
            except Exception as exc:
                if not cancel.is_set():
                    self.messages.put((version, {"is_computing": False,
                                                  "results": [], "error": str(exc)}))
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
