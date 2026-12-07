"""One resumable, locally saved desktop match."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from env import AUTOMATIC, GomokuEnv
from records import GameRecord, RecordError


FORMAT = "gobang-match-session"
VERSION = 1
MAX_BYTES = 256 * 1024
UNREAD = object()


class SessionError(ValueError):
    """The resume slot is unreadable or does not describe a supported match."""


class SessionConflictError(SessionError):
    """Another instance is writing the slot or has replaced it."""


@dataclass(frozen=True)
class MatchSession:
    record: GameRecord
    computer_seat: int

    def __post_init__(self):
        record = self.record
        if (type(self.computer_seat) is not int or self.computer_seat not in (0, 1)
                or record.board_size != 15 or record.adjudication != AUTOMATIC
                or record.time_limit_ms is not None or record.winner is not None
                or not record.action_count or record.variations):
            raise SessionError("只能续弈已有落子的普通人机对局。")

    @cached_property
    def move_count(self):
        return sum(action["kind"] in ("move", "select") for action in self.record.actions)

    @classmethod
    def from_env(cls, env, computer_seat):
        try:
            record = GameRecord.from_env(env)
        except RecordError as error:
            raise SessionError("当前人机对局无法保存供续弈。") from error
        return cls(record, computer_seat)

    def restore(self):
        """Rebuild both the board and the pre-action seats used by Undo."""
        game = GomokuEnv(board_size=self.record.board_size, rules=self.record.rules)
        actors = []
        for action in self.record.actions:
            actor = game.seat_for_color(action["player"]) if "player" in action else game.actor
            if not game.apply_action(action):
                raise SessionError("续局中的操作无法复原。")
            actors.append(actor)
        return game, actors


def _read_slot(path):
    try:
        with path.open("rb") as stream:
            content = stream.read(MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(content) > MAX_BYTES:
        raise SessionError("续局存档过大，无法读取。")
    return content


@contextmanager
def _slot_lock(path):
    # Keep the lock on a separate file so replacing the slot does not release it.
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise SessionConflictError("另一个窗口正在保存续局，请稍后重试。") from error
        yield


def _atomic_write(path, content):
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class MatchSessionStore:
    """Replace only the revision this app instance last successfully read or wrote."""

    def __init__(self, path):
        self.path = Path(path)
        self._revision = UNREAD

    def load(self):
        self._revision = UNREAD
        content = _read_slot(self.path)
        restored = None
        if content is not None:
            try:
                payload = json.loads(content.decode("utf-8"))
                if (payload["format"] != FORMAT or type(payload["version"]) is not int
                        or payload["version"] != VERSION or not isinstance(payload["revision"], str)):
                    raise ValueError("Unsupported match session format")
                match = payload["session"]
                if match is not None:
                    restored = MatchSession(GameRecord.from_dict(match["record"]), match["computer_seat"])
            except (ValueError, TypeError, KeyError) as error:
                raise SessionError("续局存档无法读取，原文件已保留。") from error
        self._revision = content
        return restored

    def save(self, session):
        if self._revision is UNREAD:
            raise SessionError("需要先读取续局存档。")
        if session is None and self._revision is None:
            return
        match = None if session is None else {"computer_seat": session.computer_seat,
                                              "record": session.record.to_dict()}
        payload = {"format": FORMAT, "version": VERSION, "revision": uuid4().hex, "session": match}
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(content) > MAX_BYTES:
            raise SessionError("续局存档过大，无法保存。")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _slot_lock(self.path.with_suffix(self.path.suffix + ".lock")):
            if _read_slot(self.path) != self._revision:
                raise SessionConflictError("另一个窗口已更新续局，旧局面没有覆盖存档。")
            _atomic_write(self.path, content)
            self._revision = content
