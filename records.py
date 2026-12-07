"""Versioned game records and detached replay positions."""

from copy import deepcopy
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from string import ascii_letters
from tempfile import NamedTemporaryFile
from typing import Optional

from env import GomokuEnv


FORMAT = "gobang-game"
VERSION = 1
ACTION_FIELDS = {
    "move": ({"move"}, {"win_rate_before_move"}),
    "swap": ({"swap"}, set()),
    "offer": ({"moves"}, set()),
    "select": ({"move"}, set()),
    "pass": (set(), set()),
    "claim": ({"player"}, {"reason"}),
    "resign": ({"player"}, set()),
    "offer_draw": ({"player"}, set()),
    "accept_draw": ({"player"}, set()),
    "clock": ({"op"}, {"ms", "seat"}),
}
SGF_RULES = {"freestyle": "Freestyle", "renju": "Renju:Taraguchi-10"}
ADJUDICATION_ACTIONS = {"claim", "resign", "offer_draw", "accept_draw"}


class RecordError(ValueError):
    """The document is incomplete, unsupported, or inconsistent with its rules."""


def _result(env):
    return {"winner": env.winner, "reason": env.reason} if env.game_over else None


def _apply(env, action, index):
    if not isinstance(action, dict) or not isinstance(action.get("kind"), str):
        raise RecordError(f"第 {index} 项操作格式不正确")
    kind = action["kind"]
    if kind not in ACTION_FIELDS:
        raise RecordError(f"第 {index} 项操作类型无法识别")
    required, optional = ACTION_FIELDS[kind]
    fields = action.keys() - {"kind"}
    valid_fields = required <= fields <= (required | optional)
    if not valid_fields or not env.apply_action(action):
        raise RecordError(f"第 {index} 项操作不符合棋谱规则")


def _write_new(path, content):
    path = Path(path)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                dir=path.parent, delete=False)
    temporary_path = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        # Windows rename and POSIX link fail when the destination already exists.
        if os.name == "nt":
            os.rename(temporary_path, path)
        else:
            os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def _invalid_json_number(value):
    raise RecordError(f"棋谱包含无效数值 {value}")


def _sgf_escape(value):
    return value.replace("\\", "\\\\").replace("]", "\\]")


def _sgf_nodes(env, actions):
    nodes = []
    for index, action in enumerate(actions, len(env.actions) + 1):
        player = env.current_player
        move_count = len(env.history_log)
        _apply(env, action, index)
        kind = action["kind"]
        node = ";"
        if len(env.history_log) > move_count:
            entry = env.history_log[-1]
            if entry["move"] is not None:
                x, y = entry["move"]
                color = "B" if entry["player"] == 1 else "W"
                node += f"{color}[{ascii_letters[x]}{ascii_letters[y]}]"
        if kind == "pass":
            node += "B[]" if player == 1 else "W[]"
        elif kind != "move":
            comment = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
            category = {"clock": "比赛计时"}.get(kind, "裁判操作" if kind in ADJUDICATION_ACTIONS else "开局操作")
            node += f"C[{category} {_sgf_escape(comment)}]"
        nodes.append(node)
    return nodes


@dataclass(frozen=True)
class GameRecord:
    """Main line and analysis variations, with opening and adjudication events."""

    board_size: int
    rules: str
    winner: Optional[int]
    reason: Optional[str]
    _actions: tuple
    adjudication: str = "automatic"
    _variations: tuple = ()
    time_limit_ms: Optional[tuple] = None

    @property
    def action_count(self):
        return len(self._actions)

    @property
    def actions(self):
        return deepcopy(list(self._actions))

    @property
    def variations(self):
        return deepcopy(list(self._variations))

    @classmethod
    def from_env(cls, env):
        payload = {"format": FORMAT, "version": VERSION, "board_size": env.board_size,
                   "rules": env.rules, "result": _result(env), "actions": env.actions,
                   "adjudication": env.adjudication}
        if env.match_clock is not None:
            payload["time_limit_ms"] = list(env.match_clock.initial_ms)
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or payload.get("format") != FORMAT:
            raise RecordError("不是可识别的弈鉴棋谱")
        version = payload.get("version")
        if type(version) is not int or version != VERSION:
            raise RecordError("当前软件不支持此棋谱版本")
        size = payload.get("board_size")
        if type(size) is not int or not 1 <= size <= len(ascii_letters):
            raise RecordError("棋谱棋盘尺寸无效")
        rules = payload.get("rules")
        if not isinstance(rules, str) or rules not in SGF_RULES:
            raise RecordError("棋谱规则无法识别")
        adjudication = payload.get("adjudication", "automatic")
        if adjudication not in ("automatic", "manual") or (adjudication == "manual" and rules != "renju"):
            raise RecordError("棋谱裁判模式无效")
        try:
            env = GomokuEnv(board_size=size, rules=rules, adjudication=adjudication,
                            time_limit_ms=payload.get("time_limit_ms"))
        except ValueError as exc:
            raise RecordError("棋盘尺寸或赛钟配置不符合棋谱规则") from exc

        actions = payload.get("actions")
        if not isinstance(actions, list):
            raise RecordError("棋谱缺少操作列表")
        for index, action in enumerate(actions, 1):
            _apply(env, action, index)

        result = payload.get("result")
        if ("result" not in payload or result != _result(env) or
                (result is not None and type(result.get("winner")) is not int)):
            raise RecordError("棋谱结果与实际局面不一致")
        winner = env.winner if env.game_over else None
        limits = env.match_clock.initial_ms if env.match_clock is not None else None
        record = cls(size, rules, winner, env.reason, tuple(deepcopy(env.actions)), adjudication,
                     time_limit_ms=limits)
        return record.with_variations(payload.get("variations", []))

    def to_dict(self):
        result = {"winner": self.winner, "reason": self.reason} if self.winner is not None else None
        payload = {"format": FORMAT, "version": VERSION, "board_size": self.board_size,
                   "rules": self.rules, "result": result, "actions": self.actions}
        if self.adjudication != "automatic":
            payload["adjudication"] = self.adjudication
        if self.time_limit_ms is not None:
            payload["time_limit_ms"] = list(self.time_limit_ms)
        if self._variations:
            payload["variations"] = self.variations
        return payload

    @classmethod
    def read(cls, path):
        try:
            with Path(path).open(encoding="utf-8-sig") as stream:
                data = json.load(stream, parse_constant=_invalid_json_number)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise RecordError("棋谱文件不是有效的 UTF-8 JSON") from exc
        return cls.from_dict(data)

    def write(self, path):
        content = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        return _write_new(path, content + "\n")

    def position_at(self, cursor):
        """Replay actions through cursor, with cursor 0 representing the initial position."""
        if type(cursor) is not int or not 0 <= cursor <= self.action_count:
            raise IndexError("棋谱位置超出范围")
        env = GomokuEnv(board_size=self.board_size, rules=self.rules, adjudication=self.adjudication,
                        time_limit_ms=self.time_limit_ms)
        for index, action in enumerate(self._actions[:cursor], 1):
            _apply(env, action, index)
        return env

    def with_variations(self, variations):
        """Return a record whose branches have been checked from their main-line base."""
        if not isinstance(variations, list):
            raise RecordError("棋谱变化需要是列表")
        checked = []
        for index, variation in enumerate(variations, 1):
            if not isinstance(variation, dict) or variation.keys() != {"base", "name", "actions"}:
                raise RecordError(f"第 {index} 条变化格式不正确")
            base, name, actions = variation["base"], variation["name"], variation["actions"]
            if (type(base) is not int or not 0 <= base <= self.action_count or
                    not isinstance(name, str) or not name.strip() or not isinstance(actions, list)):
                raise RecordError(f"第 {index} 条变化的起点、名称或操作列表无效")
            env = self.position_at(base)
            for offset, action in enumerate(actions, 1):
                try:
                    _apply(env, action, offset)
                except RecordError as exc:
                    raise RecordError(f"第 {index} 条变化无效。{exc}") from exc
            checked.append({"base": base, "name": name, "actions": env.actions[base:]})
        return replace(self, _variations=tuple(checked))

    def variation_position(self, index, cursor=None):
        """Replay a branch-relative cursor. Zero returns the branch's main-line base."""
        if type(index) is not int or not 0 <= index < len(self._variations):
            raise IndexError("棋谱变化超出范围")
        variation = self._variations[index]
        actions = variation["actions"]
        if cursor is None:
            cursor = len(actions)
        if type(cursor) is not int or not 0 <= cursor <= len(actions):
            raise IndexError("棋谱变化位置超出范围")
        env = self.position_at(variation["base"])
        for offset, action in enumerate(actions[:cursor], 1):
            _apply(env, action, offset)
        return env

    def to_sgf(self):
        """Export the main line and side branches, with auxiliary events as comments."""
        root = [f";FF[4]GM[4]SZ[{self.board_size}]CA[UTF-8]RU[{SGF_RULES[self.rules]}]"]
        if self.winner is not None:
            result = {1: "B+", -1: "W+", 0: "0"}[self.winner]
            if self.reason == "resignation":
                result += "R"
            if self.reason == "timeout":
                result += "T"
            root.append(f"RE[{result}]")
        if self.adjudication == "manual":
            root.append("GC[人工申告规则]")
        if self.time_limit_ms is not None and self.time_limit_ms[0] == self.time_limit_ms[1]:
            root.append(f"TM[{self.time_limit_ms[0] / 1000:g}]")
        main = _sgf_nodes(self.position_at(0), self._actions)
        forks = {}
        for variation in self._variations:
            base = variation["base"]
            title = f";C[变化 · {_sgf_escape(variation['name'])}]"
            nodes = _sgf_nodes(self.position_at(base), variation["actions"])
            forks.setdefault(base, []).append(title + "".join(nodes))

        suffix = ""
        end = len(main)
        for base in sorted(forks, reverse=True):
            trunk = "".join(main[base:end]) + suffix
            children = [trunk or ";C[主线结束]", *forks[base]]
            suffix = "".join(f"({child})" for child in children)
            end = base
        return "(" + "".join(root + main[:end]) + suffix + ")\n"

    def write_sgf(self, path):
        return _write_new(path, self.to_sgf())
