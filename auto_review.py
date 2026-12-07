"""Find teaching positions in a human player's recorded moves."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import monotonic, sleep

from engine import Position, Search, SearchStopped, check_game_over_engine
from env import FREESTYLE, GomokuEnv, MANUAL, move_result
from records import GameRecord, RecordError


FOUL_NAMES = {"overline": "长连", "double_four": "双四", "double_three": "双三"}
PRIORITY = {"foul": 5, "missed_win": 4, "missed_block": 3, "fork_defense": 2, "missed_fork": 2, "search": 1}


@dataclass(frozen=True)
class MistakePuzzle:
    id: str
    cursor: int
    move_number: int
    player: int
    played_move: tuple
    answers: tuple
    category: str
    prompt: str
    explanation: str
    opponent_reply: tuple = None
    record: GameRecord = field(default=None, repr=False)

    @property
    def better_move(self):
        return self.answers[0]

    def position(self):
        position = self.record.position_at(self.cursor)
        position.match_clock = None
        return position


@dataclass(frozen=True)
class ReviewResult:
    puzzles: tuple
    completed: int
    total: int


@dataclass(frozen=True)
class _Candidate:
    cursor: int
    move_number: int
    player: int
    played: tuple
    board: object


def _collect_candidates(record, seat, cancel_event):
    game = GomokuEnv(board_size=record.board_size, rules=record.rules, adjudication=record.adjudication,
                     time_limit_ms=record.time_limit_ms)
    candidates = []
    for cursor, action in enumerate(record.actions):
        if cancel_event.is_set():
            break
        if (game.actor == seat and not game.opening and game.phase == "place" and action["kind"] == "move"
                and (game.adjudication != MANUAL or check_game_over_engine(game.board, game.rules) == -2)):
            candidates.append(_Candidate(cursor, len(game.history_log) + 1, game.current_player,
                                         tuple(action["move"]), game.board.copy()))
        if not game.apply_action(action):
            raise RecordError(f"第 {cursor + 1} 个棋谱操作无法复放。")
    return candidates


def _puzzle_identity(board, record, player, played):
    context = bytes((record.board_size, player + 1, *played))
    version = f"{record.rules}:{record.adjudication}:".encode("ascii")
    return sha256(version + context + board.tobytes()).hexdigest()[:24]


def _make_puzzle(candidate, record, answers, category, prompt, explanation, reply=None):
    identity = _puzzle_identity(candidate.board, record, candidate.player, candidate.played)
    return MistakePuzzle(identity, candidate.cursor, candidate.move_number, candidate.player, candidate.played,
                         tuple(answers), category, prompt, explanation, reply, record)


def _wins(position, player):
    return tuple(point for point in position.candidates() if position.wins(point, player))


def _forced_fork(position, point, player):
    saved = position.push(point, player)
    try:
        return len(_wins(position, player)) >= 2 and not _wins(position, -player)
    finally:
        position.pop(saved)


def _forking_moves(position, player):
    shapes = position.points[0 if player == 1 else 1]
    return (point for point in position.candidates() if shapes[point][2] >= 2)


def _rule_puzzle(candidate, record, position):
    player, played = candidate.player, candidate.played
    size = position.size
    played_square = played[0] * size + played[1]
    if position.wins(played_square, player):
        return None
    wins = _wins(position, player)
    if wins:
        return _make_puzzle(candidate, record, (divmod(point, size) for point in wins), "missed_win",
                            "轮到你落子。哪里能直接连成五子？", "这些落点可以立即连成五子。")
    opposing_wins = _wins(position, -player)
    slot = opposing_wins[0] if len(opposing_wins) == 1 else None
    if position.allowed(played_square, player):
        if slot is not None and played_square != slot and position.allowed(slot, player):
            threat = divmod(slot, size)
            return _make_puzzle(candidate, record, (threat,), "missed_block",
                                "对手下一手有五连。你该堵在哪里？",
                                "实战落子给对手留下了五连。封住这个点就能化解眼前的威胁。", threat)
        if record.rules == FREESTYLE:
            forks = tuple(_forking_moves(position, player))
            if forks and not _forced_fork(position, played_square, player):
                answers = tuple(divmod(point, size) for point in forks if _forced_fork(position, point, player))
                if answers:
                    return _make_puzzle(candidate, record, answers, "missed_fork",
                                        "哪一手能同时留下两个下回合成五的落点？",
                                        "这手留下至少两处五连机会，对手无法同时封住，也无法抢先连成五子。")
        return None
    _, reason = move_result(candidate.board, *played, player, record.rules)
    legal = [point for point, stone in enumerate(position.cells) if not stone and position.allowed(point, player)]
    if legal:
        ordered, _ = position.ordered(player)
        preferred = [slot] if slot in legal else ordered
        answers = (divmod(point, size) for point in dict.fromkeys([*preferred, *legal]))
        return _make_puzzle(candidate, record, answers, "foul", "黑棋走这一手。试找一个可以合法落子的位置。",
                            f"实战落子形成{FOUL_NAMES[reason]}，属于黑棋禁手。")
    return None


def _fork_reply(position, move, player):
    saved = position.push(move, player)
    try:
        return next((point for point in _forking_moves(position, -player)
                     if _forced_fork(position, point, -player)), None)
    finally:
        position.pop(saved)


def _fork_defense(candidate, record, cancel_event, deadline):
    """Check all affected moves before teaching prevention of a proven two-way threat."""
    position = Position(candidate.board, record.rules)
    player = candidate.player
    x, y = candidate.played
    played = x * position.size + y
    if _wins(position, player) or _wins(position, -player):
        return None
    reply = _fork_reply(position, played, player)
    if reply is None:
        return None
    answers = []
    # A placement away from existing stones can neither block the fork nor create a counter-threat.
    for point in position.candidates():
        if cancel_event.is_set() or monotonic() >= deadline:
            return None
        if point != played and _fork_reply(position, point, player) is None:
            answers.append(point)
    if answers:
        ordered, _ = position.ordered(player)
        preferred = [point for point in ordered if point in answers]
        ranked = dict.fromkeys(preferred + answers)
        return _make_puzzle(candidate, record, (divmod(point, position.size) for point in ranked), "fork_defense",
                            "怎样防住对手的双重威胁？",
                            "实战落子让对手可以制造两处五连机会。推荐落点可以提前拆招或抢先威胁成五。",
                            divmod(reply, position.size))
    return None


def _search_puzzle(candidate, record, budget, cancel_event):
    """Require a large same-side index gap at two completed full-window depths."""
    position = Position(candidate.board, record.rules)
    moves, kind = position.ordered(candidate.player, 9)
    x, y = candidate.played
    actual = x * position.size + y
    if kind != "quiet" or not position.allowed(actual, candidate.player):
        return None
    moves = list(dict.fromkeys([*moves[:9], actual]))
    if len(moves) < 2:
        return None
    search = Search(position, budget, cancel_event)
    good_by_depth = []
    try:
        for depth in (1, 2):
            rows = search.root(moves, depth, candidate.player, None, (), depth, full_window=True)
            highest = rows[0]["win_rate"]
            played_index = next(row["win_rate"] for row in rows if row["move"] == candidate.played)
            if highest < 55 or played_index > 43 or highest - played_index < 26:
                return None
            good_by_depth.append(tuple(row["move"] for row in rows if highest - row["win_rate"] <= 4))
    except SearchStopped:
        return None
    answers = tuple(move for move in good_by_depth[-1] if move in good_by_depth[0])
    if answers:
        return _make_puzzle(candidate, record, answers, "search", "回到落子前。试找一手能改善局势的棋。",
                            "这几手在两层搜索中都明显优于实战落子。可以回到棋谱比较后续变化。")
    return None


def analyze_game(record, human_seat, *, cancel_event=None, progress=None, time_limit=8.0, max_puzzles=5):
    """Review recorded human placements without touching the live game or its cached search."""
    if human_seat not in (0, 1):
        raise ValueError("Invalid human seat for review.")
    if time_limit < 0 or max_puzzles < 1:
        raise ValueError("Invalid review budget.")
    cancelled = cancel_event if cancel_event is not None else Event()
    deadline = monotonic() + time_limit
    candidates = _collect_candidates(record, human_seat, cancelled)
    total, completed = len(candidates), 0
    tactical, quiet, advisory = [], [], []
    if progress is not None:
        progress(completed, total)
    for candidate in reversed(candidates):
        if cancelled.is_set() or monotonic() >= deadline:
            break
        position = Position(candidate.board, record.rules)
        puzzle = _rule_puzzle(candidate, record, position)
        if puzzle is not None:
            tactical.append(puzzle)
        elif candidate.move_number >= 7:
            quiet.append(candidate)
        completed += 1
        if progress is not None:
            progress(completed, total)
    if record.rules == FREESTYLE:
        unchecked = []
        for candidate in quiet[:16]:
            start = monotonic()
            if cancelled.is_set() or len(tactical) >= max_puzzles or deadline - start < 0.05:
                break
            puzzle = _fork_defense(candidate, record, cancelled, min(start + 0.12, deadline))
            if puzzle is not None:
                tactical.append(puzzle)
            else:
                unchecked.append(candidate)
        quiet = unchecked
    # Once enough tactical drills exist, spend no time looking for less certain alternatives.
    for candidate in quiet[:16]:
        if cancelled.is_set() or len(tactical) + len(advisory) >= max_puzzles:
            break
        seconds_left = deadline - monotonic()
        if seconds_left < 0.05:
            break
        if candidate.move_number < 10:
            continue
        puzzle = _search_puzzle(candidate, record, min(0.35, seconds_left), cancelled)
        if puzzle is not None:
            advisory.append(puzzle)
    if cancelled.is_set():
        return ReviewResult((), completed, total)
    ordered = sorted(tactical + advisory, key=lambda p: (PRIORITY[p.category], p.cursor), reverse=True)
    selected, seen = [], set()
    for puzzle in ordered:
        pattern = puzzle.category, puzzle.player, puzzle.answers
        if pattern not in seen:
            selected.append(puzzle)
            seen.add(pattern)
        if len(selected) >= max_puzzles:
            break
    return ReviewResult(tuple(sorted(selected, key=lambda p: p.cursor)), completed, total)


class MistakeReview:
    """Single background review with snapshot polling for the desktop event loop."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gomoku-review")
        self._event = None
        self._future = None
        self._progress = (None, 0, 0)

    def start(self, record, *, computer_seat):
        self.cancel()
        event = self._event = Event()

        def update(completed, total):
            if not event.is_set():
                self._progress = event, completed, total

        self._future = self._executor.submit(analyze_game, record, 1 - computer_seat,
                                             cancel_event=event, progress=update)

    def poll(self):
        event, completed, total = self._progress
        if event is not self._event:
            completed, total = 0, 0
        if self._future is None:
            return {"status": "idle", "completed": 0, "total": 0, "result": None}
        if not self._future.done():
            return {"status": "running", "completed": completed, "total": total, "result": None}
        try:
            result = self._future.result()
        except Exception as error:
            return {"status": "error", "completed": completed, "total": total, "result": None, "error": str(error)}
        return {"status": "done", "completed": result.completed, "total": result.total, "result": result}

    def cancel(self):
        if self._event is not None:
            self._event.set()
            self._future.cancel()
            self._event, self._future = None, None
        self._progress = (None, 0, 0)

    def close(self):
        self.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)


@dataclass(frozen=True)
class _PracticeItem:
    puzzle: MistakePuzzle
    attempts: int = 0
    solved: bool = False


def _write_item(item):
    puzzle = item.puzzle
    record = puzzle.record.to_dict()
    record.pop("variations", None)
    record.update(actions=record["actions"][:puzzle.cursor], result=None)
    return {"id": puzzle.id, "record": record, "move_number": puzzle.move_number, "player": puzzle.player,
            "played_move": puzzle.played_move, "answers": puzzle.answers, "category": puzzle.category,
            "prompt": puzzle.prompt, "explanation": puzzle.explanation, "opponent_reply": puzzle.opponent_reply,
            "attempts": item.attempts, "solved": item.solved}


def _read_item(data):
    record = GameRecord.from_dict(data["record"])
    cursor = record.action_count
    env = record.position_at(cursor)

    def coordinate(value):
        if (not isinstance(value, list) or len(value) != 2 or
                any(type(number) is not int or not 0 <= number < record.board_size for number in value)):
            raise ValueError("Invalid practice coordinate.")
        return tuple(value)

    played = coordinate(data["played_move"])
    answers = tuple(coordinate(move) for move in data["answers"])
    reply = data.get("opponent_reply")
    if (env.game_over or env.opening or env.phase != "place" or env.current_player != data["player"]
            or not env.can_place(*played) or not answers or played in answers
            or len(answers) != len(set(answers)) or not all(env.can_place(*move) for move in answers)
            or any(move_result(env.board, *move, env.current_player, env.rules, check_full_board=False)[0] == -env.current_player
                   for move in answers)
            or data["category"] not in PRIORITY
            or _puzzle_identity(env.board, record, env.current_player, played) != data["id"]
            or data["move_number"] != len(env.history_log) + 1
            or not all(isinstance(data[key], str) for key in ("prompt", "explanation"))
            or type(data["attempts"]) is not int or data["attempts"] < 0 or type(data["solved"]) is not bool):
        raise ValueError("Invalid recorded practice position.")
    puzzle = MistakePuzzle(data["id"], cursor, data["move_number"], env.current_player, played, answers,
                          data["category"], data["prompt"], data["explanation"],
                          None if reply is None else coordinate(reply), record)
    return _PracticeItem(puzzle, data["attempts"], data["solved"])


@contextmanager
def _practice_lock(path):
    # The file lock survives atomic replacement and is released when the app closes.
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = monotonic() + 0.25
        while True:
            try:
                acquire()
                break
            except OSError:
                if monotonic() >= deadline:
                    raise
                sleep(0.01)
        yield


class PracticeBook:
    """A bounded, atomically saved list of training positions and solved status."""

    def __init__(self, path, limit=48):
        self.path = None if path is None else Path(path)
        self.limit = limit
        self.load_error = None
        try:
            self._entries = {} if self.path is None else self._read()
        except OSError as error:
            self._entries = {}
            self.load_error = str(error)

    @property
    def items(self):
        return tuple(entry.puzzle for entry in self._entries.values())

    def solved(self, puzzle_id):
        entry = self._entries.get(puzzle_id)
        return entry is not None and entry.solved

    def attempts(self, puzzle_id):
        entry = self._entries.get(puzzle_id)
        return 0 if entry is None else entry.attempts

    def _read(self):
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if type(payload["version"]) is not int or payload["version"] != 1 or not isinstance(payload["items"], list):
                raise ValueError("Unexpected practice book format.")
            items = [_read_item(data) for data in payload["items"][:self.limit]]
        except FileNotFoundError:
            return {}
        except (ValueError, TypeError, KeyError) as error:
            raise OSError("练习题文件无法读取。") from error
        return {item.puzzle.id: item for item in items}

    def _commit(self, entries):
        entries = dict(list(entries.items())[:self.limit])
        if self.path is None:
            self._entries = entries
            return
        payload = {"version": 1, "items": [_write_item(item) for item in entries.values()]}
        temporary = None
        try:
            with NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            os.replace(temporary, self.path)
            self._entries = entries
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @contextmanager
    def _edit(self):
        if self.path is None:
            yield self._entries.copy()
        else:
            with _practice_lock(self.path.with_suffix(self.path.suffix + ".lock")):
                yield self._read()

    def add_review(self, result):
        if not result.puzzles:
            return 0
        with self._edit() as previous:
            added = {puzzle.id: _PracticeItem(puzzle) for puzzle in result.puzzles if puzzle.id not in previous}
            if added:
                self._commit({**added, **previous})
            else:
                self._entries = previous
            return len(added)

    def mark_attempt(self, puzzle_id, solved):
        with self._edit() as previous:
            entry = previous.get(puzzle_id)
            if entry is not None:
                previous[puzzle_id] = _PracticeItem(entry.puzzle, entry.attempts + 1, entry.solved or bool(solved))
                self._commit(previous)
