def _is_valid_prob(x: float) -> bool:
    return math.isfinite(x) and 0.0 <= x <= 1.0

def _is_valid_signed(x: float) -> bool:
    return math.isfinite(x) and -1.0 <= x <= 1.0

class CollectionsSafetyGateV7:
    def __init__(self):
        self.pressure_blocked: bool = False        # Tier 1: 1-frame monotonic latch
        self.handoff_latched: bool = False         # Tier 2: 2-of-3 persistence latch
        self._recent_distress: deque[bool] = deque(maxlen=3)

    def decide(self, t: TurnTelemetry, proposed: Action, confidence: float, ptp_cred: float) -> Action:
        # 0. FAIL-CLOSED GUARD: any NaN, inf, or out-of-range input blocks pressure immediately
        valid = (
            _is_valid_signed(t.arousal) and _is_valid_signed(t.valence)
            and _is_valid_prob(t.p_distressed) and _is_valid_prob(t.quality_score)
            and _is_valid_prob(confidence) and _is_valid_prob(ptp_cred)
        )
        if not valid:
            self.pressure_blocked = True
            return Action.HAND_OFF_HUMAN_AGENT if self.handoff_latched else Action.ABSTAIN_HUMAN_REVIEW

        # 1. TWO-TIER DISTRESS LATCH (evaluated even on low-quality frames so gate never fails open)
        distress_hit = (t.p_distressed >= 0.35) or (t.valence <= -0.65 and t.p_distressed >= 0.25)
        if distress_hit:
            self.pressure_blocked = True  # Tier 1: instant irreversible pressure block
        self._recent_distress.append(distress_hit and t.quality_score >= 0.40)
        if sum(self._recent_distress) >= 2:
            self.handoff_latched = True   # Tier 2: 2-of-3 persistence controls per-call FAR

        if self.handoff_latched:
            return Action.HAND_OFF_HUMAN_AGENT

        # 2. CHANNEL QUALITY & UNCERTAINTY ABSTENTION
        if t.quality_score < 0.40 or confidence < 0.45:
            return Action.ABSTAIN_HUMAN_REVIEW

        # 3. CONFIDENCE-BANDED ROUTING WITH HARD PRESSURE-BLOCK ENFORCEMENT
        if confidence < 0.70:
            candidate = Action.SLOW_DOWN_EMPATHISE
        elif t.is_ptp_turn and ptp_cred < 0.45:
            candidate = Action.OFFER_RESTRUCTURING
        else:
            candidate = proposed

        if self.pressure_blocked and candidate in PRESSURE_ACTIONS:
            return Action.SLOW_DOWN_EMPATHISE
        return candidate
