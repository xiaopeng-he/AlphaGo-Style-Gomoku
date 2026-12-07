"""Read-only desktop inference for a 15×15 policy and win/draw/loss model.

Boards and last moves are indexed [x, y]. Policy/mask index is x * 15 + y.
WDL is always (win, draw, loss) from the player about to move. The environment
determines legality, including Renju fouls. WDL metadata records calibration.
"""
from pathlib import Path
import os
import re
import sys

import numpy as np

BOARD_SIZE = 15
POLICY_SIZE = BOARD_SIZE * BOARD_SIZE
FEATURE_PLANES = ('black', 'white', 'black_to_move', 'last_move', 'legal')
RULES = ('freestyle', 'renju')
# (residual blocks, channels); compare under matched search and wall-time budgets.
PROFILES = {'light': (4, 32), 'pilot': (10, 128), 'large': (24, 256),
            'refined': (32, 384), 'max': (48, 512), 'ultra': (64, 640),
            'refined-context': (32, 384)}
# Desktop slots use distinct filenames while retaining the checkpoint's architecture metadata.
DISTILLED_PROFILES = {'distilled-light': 'light', 'distilled-pilot': 'pilot', 'distilled-large': 'large'}
GLOBAL_CONTEXT_INTERVALS = {'refined-context': 8}
MODEL_SCHEMA = 'gomoku-policy-wdl-v2'
WDL_CLASSES = ('win', 'draw', 'loss')
TEMPERATURE_RANGE = (0.05, 20.0)


def artifact_metadata(rules: str, profile: str) -> dict:
    if rules not in RULES:
        raise ValueError(f'Unsupported model rules {rules!r}; expected one of {RULES}.')
    if profile not in PROFILES:
        raise ValueError(f'Unsupported model profile {profile!r}; expected one of {tuple(PROFILES)}.')
    blocks, width = PROFILES[profile]
    metadata = {
        'schema': MODEL_SCHEMA,
        'board_size': str(BOARD_SIZE),
        'rules': rules,
        'profile': profile,
        'residual_blocks': str(blocks),
        'channels': str(width),
        'features': ','.join(FEATURE_PLANES),
        'policy_order': 'x*15+y',
        'wdl_order': ','.join(WDL_CLASSES),
        'wdl_perspective': 'player_to_move',
        'calibration': 'unvalidated',
    }
    if profile in GLOBAL_CONTEXT_INTERVALS:
        metadata['global_context_interval'] = str(GLOBAL_CONTEXT_INTERVALS[profile])
    return metadata


def validate_metadata(metadata: dict, rules: str, profile=None) -> dict:
    actual = dict(metadata)
    expected = artifact_metadata(rules, actual.get('profile') if profile is None else profile)
    expected.pop('calibration')
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f'Model {key} is {actual.get(key)!r}; expected {value!r}.')
    model_temperature(actual)
    return actual


def model_temperature(metadata: dict) -> float:
    status = metadata.get('calibration')
    if status == 'unvalidated':
        return 1.0
    if status == 'temperature-scaled':
        digest = metadata.get('calibration_report_sha256', '')
        try:
            temperature = float(metadata['wdl_temperature'])
        except (ValueError, TypeError, KeyError):
            temperature = 0
        lo, hi = TEMPERATURE_RANGE
        if lo <= temperature <= hi and isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest):
            return temperature
    raise ValueError('Invalid model calibration metadata; expected an unvalidated model or a held-out report hash.')


def _validate_masks(legal_masks, count) -> np.ndarray:
    masks = np.asarray(legal_masks)
    if masks.shape != (count, POLICY_SIZE) or not np.isin(masks, (0, 1)).all() or not masks.any(axis=1).all():
        raise ValueError(f'Expected {count} masks with {POLICY_SIZE} entries and at least one legal point each.')
    return masks.astype(bool, copy=False)


def encode_positions(boards, players, legal_masks, last_moves) -> np.ndarray:
    """Vectorize prevalidated training positions using the desktop feature order."""
    count = len(boards)
    features = np.empty((count, len(FEATURE_PLANES), BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    features[:, 0] = boards == 1
    features[:, 1] = boards == -1
    features[:, 2] = (players == 1)[:, None, None]
    features[:, 3] = 0
    present = np.flatnonzero(last_moves[:, 0] >= 0)
    features[present, 3, last_moves[present, 0], last_moves[present, 1]] = 1
    features[:, 4] = legal_masks.reshape(count, BOARD_SIZE, BOARD_SIZE)
    return features


def _position_batch(boards, players, legal_masks, last_moves):
    boards = np.asarray(boards)
    if (boards.ndim != 3 or boards.shape[1:] != (BOARD_SIZE, BOARD_SIZE) or not len(boards)
            or not np.isin(boards, (-1, 0, 1)).all()):
        raise ValueError('Expected a nonempty batch of 15×15 boards with cells -1, 0 or 1.')
    count = len(boards)
    players = np.asarray(players)
    if players.shape != (count,) or not np.isin(players, (-1, 1)).all():
        raise ValueError('Expected one player (-1 white or 1 black) per board.')
    masks = _validate_masks(legal_masks, count)
    if np.any(masks & (boards.reshape(count, POLICY_SIZE) != 0)):
        raise ValueError('Legal mask contains an occupied point.')
    xy = np.full((count, 2), -1, dtype=np.int8) if last_moves is None else np.asarray(last_moves)
    if xy.shape != (count, 2) or not np.issubdtype(xy.dtype, np.integer):
        raise ValueError('Expected one integer last-move [x, y] or [-1, -1] per board.')
    present = np.flatnonzero(~np.all(xy == -1, axis=1))
    points = xy[present]
    if np.any((points < 0) | (points >= BOARD_SIZE)) or np.any(boards[present, points[:, 0], points[:, 1]] == 0):
        raise ValueError('Last moves must be occupied [x, y] points or [-1, -1].')
    return encode_positions(boards, players, masks, xy), masks


def encode_position(board, player: int, legal_mask, last_move=None) -> np.ndarray:
    last = None if last_move is None else np.asarray(last_move)[None]
    features, _ = _position_batch(np.asarray(board)[None], np.asarray(player)[None],
                                  np.asarray(legal_mask)[None], last)
    return features[0]


def wdl_probabilities(logits, temperature=1.0) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('WDL temperature must be positive and finite.')
    weights = np.exp((values - values.max(axis=-1, keepdims=True)) / temperature)
    return weights / weights.sum(axis=-1, keepdims=True)


def _normalize_batch(policy_logits, wdl_logits, masks, temperature):
    policy_logits = np.asarray(policy_logits, dtype=np.float64)
    wdl_logits = np.asarray(wdl_logits, dtype=np.float64)
    count = len(masks)
    if (policy_logits.shape != (count, POLICY_SIZE) or wdl_logits.shape != (count, len(WDL_CLASSES))
            or not np.isfinite(policy_logits).all() or not np.isfinite(wdl_logits).all()):
        raise ValueError('Model must return finite policy and WDL logits for every position.')
    legal = np.where(masks, policy_logits, -np.inf)
    weights = np.exp(legal - legal.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True), wdl_probabilities(wdl_logits, temperature)


def normalize_predictions(policy_logits, wdl_logits, legal_mask, *, temperature=1.0):
    """Normalize finite logits, applying the legal mask before the policy softmax."""
    masks = _validate_masks(np.asarray(legal_mask)[None], 1)
    policy, values = _normalize_batch(np.asarray(policy_logits)[None], np.asarray(wdl_logits)[None], masks, temperature)
    return policy[0], tuple(values[0])


class OnnxModel:
    """A rule-specific immutable inference session. CPU is the default provider."""

    _providers = {'cpu': 'CPUExecutionProvider', 'cuda': 'CUDAExecutionProvider',
                  'directml': 'DmlExecutionProvider'}

    def __init__(self, path, rules: str, profile=None, *, provider='cpu'):
        if provider != 'auto' and provider not in self._providers:
            raise ValueError('ONNX provider must be auto, cpu, cuda, or directml.')
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Model artifact not found: {path}')
        try:
            import onnxruntime as runtime
        except ImportError as exc:
            raise RuntimeError('Loading an ONNX model requires the optional onnxruntime package.') from exc
        available = runtime.get_available_providers()
        selected = provider
        if provider == 'auto':
            selected = 'directml' if sys.platform == 'win32' and self._providers['directml'] in available else 'cpu'
        self._preferred_provider = selected
        self._provider_error = None
        try:
            self._session = self._open_session(runtime, path, profile, selected, available)
        except Exception as exc:
            if provider != 'auto' or selected != 'directml':
                raise
            self._provider_error = str(exc)
            self._session = self._open_session(runtime, path, profile, 'cpu', available)
        self.metadata = validate_metadata(self._session.get_modelmeta().custom_metadata_map, rules, profile)
        self._temperature = model_temperature(self.metadata)
        inputs = self._session.get_inputs()
        outputs = {node.name: node for node in self._session.get_outputs()}
        if (len(inputs) != 1 or inputs[0].name != 'features' or inputs[0].type != 'tensor(float)'
                or inputs[0].shape[1:] != [len(FEATURE_PLANES), BOARD_SIZE, BOARD_SIZE]
                or set(outputs) != {'policy_logits', 'wdl_logits'}
                or outputs['policy_logits'].type != 'tensor(float)' or outputs['wdl_logits'].type != 'tensor(float)'
                or outputs['policy_logits'].shape[1:] != [POLICY_SIZE] or outputs['wdl_logits'].shape[1:] != [3]
                or any(isinstance(node.shape[0], int) for node in [*inputs, *outputs.values()])):
            raise ValueError('ONNX graph inputs/outputs do not match the Gomoku model schema.')

    @classmethod
    def _open_session(cls, runtime, path, profile, provider, available):
        execution = cls._providers[provider]
        if execution not in available:
            raise RuntimeError(f'Requested ONNX provider {execution} is not available in this runtime.')
        options = runtime.SessionOptions()
        options.intra_op_num_threads = 1
        if provider == 'cpu' and profile in ('max', 'ultra'):
            cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
            options.intra_op_num_threads = min(8, cores or 1)
        if provider == 'directml':
            options.enable_mem_pattern = False
            options.execution_mode = runtime.ExecutionMode.ORT_SEQUENTIAL
        session = runtime.InferenceSession(str(path), sess_options=options, providers=[execution])
        if execution not in session.get_providers():
            raise RuntimeError(f'Requested ONNX provider {execution} could not be activated.')
        return session

    @property
    def provider(self):
        # ONNX Runtime can replace the active provider with CPU after an EP error.
        active = self._session.get_providers()[0]
        return next(name for name, execution in self._providers.items() if execution == active)

    @property
    def provider_error(self):
        if self._provider_error is not None:
            return self._provider_error
        if self.provider != self._preferred_provider:
            return f'ONNX Runtime switched from {self._preferred_provider} to {self.provider} during inference.'
        return None

    def predict(self, board, player: int, legal_mask, last_move=None):
        last = None if last_move is None else np.asarray(last_move)[None]
        policy, wdl = self.predict_batch(np.asarray(board)[None], np.asarray(player)[None],
                                         np.asarray(legal_mask)[None], last)
        return policy[0], tuple(wdl[0])

    def predict_batch(self, boards, players, legal_masks, last_moves=None):
        """Return arrays of shape (N,225) and (N,3) for a batch of board states."""
        features, masks = _position_batch(boards, players, legal_masks, last_moves)
        policy, wdl = self._session.run(['policy_logits', 'wdl_logits'], {'features': features})
        return _normalize_batch(policy, wdl, masks, self._temperature)
