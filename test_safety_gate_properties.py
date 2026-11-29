from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule, invariant

wild_floats = st.floats(allow_nan=True, allow_infinity=True)

class DPDPGateStateMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.gate = CollectionsSafetyGateV7()
        self.ever_blocked = False
        self.last_action = Action.CONTINUE_NEUTRAL

    @rule(
        ar=wild_floats, va=wild_floats, pd=wild_floats, q=wild_floats,
        conf=wild_floats, ptp=wild_floats, is_ptp=st.booleans(),
        proposed=st.sampled_from(list(Action)),
    )
    def step_call(self, ar, va, pd, q, conf, ptp, is_ptp, proposed):
        t = TurnTelemetry(ar, va, pd, 0.2, 0.1, 0.5, 0.2, 0.0, q, is_ptp)
        self.last_action = self.gate.decide(t, proposed, conf, ptp)
        if self.gate.pressure_blocked:
            self.ever_blocked = True

    @invariant()
    def no_pressure_action_after_latch(self):
        if self.ever_blocked:
            assert self.gate.pressure_blocked is True
            assert self.last_action not in PRESSURE_ACTIONS

TestDPDPGate = DPDPGateStateMachine.TestCase
