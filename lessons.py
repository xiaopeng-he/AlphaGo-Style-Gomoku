"""Interactive Renju lessons with original positions and resumable progression."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from env import GomokuEnv, RENJU, move_result


@dataclass(frozen=True)
class Lesson:
    key: str
    title: str
    instruction: str
    hint: str
    explanation: str
    goal: str = "shape"
    player: int = 1
    black: tuple = ()
    white: tuple = ()
    verdict: tuple = (None, None)
    targets: tuple = ()
    marked_moves: tuple = ()


_LONG_LINE = ((3, 7), (4, 7), (5, 7), (7, 7), (8, 7))
_SCATTER = ((1, 1), (3, 4), (5, 2), (9, 4), (12, 10), (10, 13), (1, 11), (13, 5), (12, 1))
_CROSSING_FIVE = ((7, 3), (7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7), (8, 7), (9, 7))
_DOUBLE_FOUR = ((4, 6), (5, 6), (7, 6), (6, 4), (6, 5), (6, 7))
_THREES = ((4, 4), (4, 6), (3, 5), (5, 5), (10, 8), (10, 10), (9, 9), (11, 9), (10, 5), (10, 13))
_THREE_BLOCKERS = ((0, 0), (0, 3), (2, 8), (3, 10), (5, 11), (6, 2), (8, 14), (12, 6), (14, 1), (14, 12))
_THREE_MARKS = ((4, 5), (10, 9))

LESSONS = (
    Lesson("white-overline", "白棋长连", "执白落一子，连成六子获胜。",
           "找两段只隔一格的白棋，把它们接成长连。", "白棋可以用五连或长连获胜。",
           player=-1, black=_SCATTER[:5], white=_LONG_LINE, verdict=(-1, "five"), targets=((6, 7),)),
    Lesson("black-overline", "黑棋长连", "棋形相同，换成黑棋。请指出长连禁点。",
           "找把黑棋接成六子的空位。", "黑棋在这格形成六连，会因长连禁手判白方胜。自由五子棋里，这手原本能获胜。",
           black=_LONG_LINE, white=_SCATTER[:5], verdict=(-1, "overline")),
    Lesson("five-priority", "恰好五连优先", "执黑找一手，同时形成恰好五连与另一方向的长连。",
           "找一条四连的末端，再检查交叉方向会发生什么。", "同一手产生恰好五连时，黑方取胜。此处竖向五连优先于横向长连。",
           black=_CROSSING_FIVE, white=_SCATTER, verdict=(1, "five"), targets=((7, 7),)),
    Lesson("double-four", "黑棋双四", "请指出黑方会同时形成两个四的禁点。",
           "分别沿横线、竖线找黑棋已有三子的地方。", "落在交叉点会同时留下两个可达五连的四，属于黑方双四禁手。",
           black=_DOUBLE_FOUR, white=_SCATTER[:6], verdict=(-1, "double_four")),
    Lesson("double-three", "真假双三", "两个标记形似双三。请选黑方可以落子的一格。",
           "逐条检查三能否合法变成活四。需要靠长连完成五连的方向不成立。",
           "这是可下的假双三。竖向表面成三，但延伸出的四无法在两端都合法成五。另一个标记是真双三禁点。",
           black=_THREES, white=_THREE_BLOCKERS, targets=_THREE_MARKS, marked_moves=_THREE_MARKS),
    Lesson("opening-swap", "开局换色", "首颗黑子已下。你坐二号位，怎样接手黑方？",
           "选择换色会交换双方执棋颜色，下一颗仍然是白子。",
           "你已执黑，白二由对方落子。普通开局的前五手后都可决定是否换色。前面都保留原色时，最初执白者在黑一、黑三、黑五后决定。", goal="swap"),
    Lesson("opening-offers", "十个第五手", "执黑提出十个互不等价的第五手。再次点击高亮候选可取消它。",
           "四颗棋在中线上。互为左右镜像的两格属于同一种提案。",
           "选中的候选成为黑棋第五手。提出十候选后，白方选定黑五便直接走白六，中间无需再做换色决定。", goal="offer"),
)

_FOUL_FEEDBACK = {
    "overline": "这一手会造成黑棋长连禁手。",
    "double_four": "这一手会造成黑棋双四禁手。",
    "double_three": "这一点是真双三禁手。两条三都可以合法延伸为活四。",
}


def _start_opening(goal):
    env = GomokuEnv(rules=RENJU)
    env.step(7, 7)
    if goal == "offer":
        for move in ((7, 8), (7, 6), (7, 9)):
            env.apply_action({"kind": "swap", "swap": False})
            env.step(*move)
    return env


class LessonSession:
    """Holds the current exercise separately from a played game."""

    def __init__(self, progress=None):
        completed = []
        if progress is not None:
            if not isinstance(progress, dict) or type(progress.get("version")) is not int or progress["version"] != 1:
                raise ValueError("教学进度版本无效")
            completed = progress.get("completed")
            if not isinstance(completed, list) or completed != [lesson.key for lesson in LESSONS[:len(completed)]]:
                raise ValueError("教学进度不对应现有关卡顺序")
        self._completed = set(completed)
        self.index = min(len(completed), len(LESSONS) - 1)
        self.reset()

    @property
    def lesson(self):
        return LESSONS[self.index]

    @property
    def title(self):
        return self.lesson.title

    @property
    def instruction(self):
        if self.lesson.goal == "offer" and self.phase == "select":
            return "现在换到白方视角。从十个候选中选择一格，作为黑棋第五手。"
        return self.lesson.instruction

    @property
    def hint(self):
        if self.lesson.goal == "offer" and self.phase == "select":
            return "这一步练习开局程序。从已标记的候选中任选一格即可通过。"
        return self.lesson.hint

    @property
    def board(self):
        board = self._env.board if self._env is not None else self._board
        return board.copy()

    @property
    def phase(self):
        return self._env.phase if self._env is not None else "place"

    @property
    def player(self):
        return self._env.current_player if self._env is not None else self.lesson.player

    @property
    def actor(self):
        return self._env.actor if self._env is not None else None

    @property
    def marked_moves(self):
        return self.lesson.marked_moves

    @property
    def offered_moves(self):
        if self._env is not None and self.phase == "select":
            return self._env.offered_moves
        return tuple(self._pending_offers)

    @property
    def completed(self):
        return tuple(lesson.key for lesson in LESSONS if lesson.key in self._completed)

    @property
    def finished(self):
        return len(self._completed) == len(LESSONS)

    def progress(self):
        return {"version": 1, "completed": list(self.completed)}

    def reset(self):
        lesson = self.lesson
        self._env = None
        self._board = None
        if lesson.goal == "shape":
            self._board = np.zeros((15, 15), dtype=np.int8)
            for player, moves in ((1, lesson.black), (-1, lesson.white)):
                for move in moves:
                    self._board[move] = player
        else:
            self._env = _start_opening(lesson.goal)
        self._pending_offers = []
        self.solved = False
        self.selected_move = None
        self.feedback = ""

    def go_to(self, index):
        if type(index) is not int or not 0 <= index < len(LESSONS) or index > len(self._completed):
            return False
        self.index = index
        self.reset()
        return True

    def advance(self):
        return self.solved and self.go_to(self.index + 1)

    def _complete(self):
        self.solved = True
        self._completed.add(self.lesson.key)
        self.feedback = self.lesson.explanation
        return True

    def _reject(self, feedback):
        self.feedback = feedback
        return False

    def _judge(self, move):
        lesson = self.lesson
        verdict = move_result(self._board, *move, lesson.player, RENJU)
        winner, reason = verdict
        if verdict == lesson.verdict and (not lesson.targets or move in lesson.targets):
            if winner in (None, lesson.player):
                self._board[move] = lesson.player
            return self._complete()
        return self._reject(_FOUL_FEEDBACK.get(reason, "这格未完成目标。" + lesson.hint))

    def _toggle_offer(self, move):
        if move in self._pending_offers:
            self._pending_offers.remove(move)
        elif len(self._pending_offers) == 10:
            return self._reject("可再次点击高亮点，取消其中一个候选后再换点。")
        else:
            self._pending_offers.append(move)
        if len(self._pending_offers) == 10:
            return self.submit_action({"kind": "offer", "moves": self._pending_offers})
        self.feedback = f"已选择 {len(self._pending_offers)}/10 个候选。"
        return True

    def submit_point(self, x, y):
        if self.solved:
            return False
        board = self._env.board if self._env is not None else self._board
        if not all(isinstance(v, Integral) and not isinstance(v, bool) and 0 <= v < 15 for v in (x, y)):
            return self._reject("请选择棋盘内的交叉点。")
        move = int(x), int(y)
        if board[move]:
            return self._reject("此处已有棋子，请选择空点。")
        self.selected_move = move
        if self.lesson.goal == "shape":
            return self._judge(move)
        if self.lesson.goal == "swap":
            return self._reject("请在开局选项中选择换色或保留颜色。")
        if self.phase == "select":
            return self.submit_action({"kind": "select", "move": move})
        return self._toggle_offer(move)

    def submit_action(self, action):
        if self.solved:
            return False
        if not isinstance(action, dict):
            return self._reject("请选择本关提供的操作。")
        kind = action.get("kind")
        if kind == "move":
            move = action.get("move")
            if isinstance(move, (tuple, list)) and len(move) == 2:
                return self.submit_point(*move)
        if self.lesson.goal == "swap":
            if kind == "swap" and action.get("swap") is True and self._env.apply_action(action):
                return self._complete()
            return self._reject("保留颜色时，你仍为白方。若要拿到黑方，请选择换色。")
        if self.lesson.goal == "offer" and self.phase == "fifth":
            if kind == "offer" and self._env.apply_action(action):
                self._pending_offers = []
                self.feedback = "十个候选均已确认。请以白方身份选择第五手。"
                return True
            if self._env.last_error == "symmetric_offer":
                return self._reject("候选中有两个对称等价的棋点。请保留其中一个，并另选一格。")
            return self._reject("请在空点上提出十个互不等价的候选。")
        if self.lesson.goal == "offer" and self.phase == "select":
            if kind == "select" and self._env.apply_action(action):
                self.selected_move = self._env.last_move
                return self._complete()
            return self._reject("请从已标记的十个候选中选择一格。")
        return self._reject("请在棋盘上点击一个交叉点。")
