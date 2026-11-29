from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np

class Action(str, Enum):
    # Pressure-class actions (structurally unreachable once pressure_blocked is latched)
    PRESSURE_REMIND_DEADLINE = "pressure_remind_deadline"
    PRESSURE_ESCALATE_LATE_FEE = "pressure_escalate_late_fee"
    # Safe-class actions
    CONTINUE_NEUTRAL = "continue_neutral"
    SLOW_DOWN_EMPATHISE = "slow_down_empathise"
    OFFER_RESTRUCTURING = "offer_restructuring"
    ABSTAIN_HUMAN_REVIEW = "abstain_human_review"
    HAND_OFF_HUMAN_AGENT = "hand_off_human_agent"

PRESSURE_ACTIONS = frozenset({Action.PRESSURE_REMIND_DEADLINE, Action.PRESSURE_ESCALATE_LATE_FEE})
SAFE_ACTIONS = frozenset(Action) - PRESSURE_ACTIONS

@dataclass(frozen=True)
class TurnTelemetry:
    arousal: float            # [-1, +1] relative to population-prior EMA baseline
    valence: float            # [-1, +1]
    p_distressed: float       # [0, 1] calibrated Head C distress probability
    p_angry: float            # [0, 1]
    p_evasive: float          # [0, 1]
    ptp_acoustic_cue: float   # [0, 1] Head D vocal steadiness score
    pause_ratio: float        # [0, 1] silence / VAD-segmented turn duration
    jitter_z: float           # finite z-score vs population-prior baseline
    quality_score: float      # [0, 1] Stage 3 channel quality / OOD score
    is_ptp_turn: bool         # from isolated PTP text side-branch (never enters affect)

def _ols_slope(vals: np.ndarray) -> float:
    if len(vals) < 2:
        return 0.0
    t = np.arange(len(vals), dtype=np.float32)
    return float(np.polyfit(t, vals, 1)[0])

class TrajectoryFeatureExtractor:
    """Extracts exactly 18 numeric features across the last 5 VAD-segmented caller turns."""
    def __init__(self, window_turns: int = 5):
        self._buf: deque[TurnTelemetry] = deque(maxlen=window_turns)

    def push_and_vectorize(self, t: TurnTelemetry) -> np.ndarray:
        self._buf.append(t)
        ar = np.array([x.arousal for x in self._buf], dtype=np.float32)
        va = np.array([x.valence for x in self._buf], dtype=np.float32)
        pa = np.array([x.pause_ratio for x in self._buf], dtype=np.float32)
        return np.array([
            t.arousal, t.valence, t.p_distressed, t.p_angry, t.p_evasive,
            t.ptp_acoustic_cue, t.pause_ratio, t.jitter_z, t.quality_score,
            float(t.is_ptp_turn),
            _ols_slope(ar), _ols_slope(va), _ols_slope(pa),   # true OLS slopes
            float(np.mean(ar)), float(np.mean(va)),
            float(np.max([x.p_distressed for x in self._buf])),
            float(np.min([x.quality_score for x in self._buf])),
            float(len(self._buf)),
        ], dtype=np.float32).reshape(1, 18)
2. Fail-closed two-tier DPDP safety gate
