"""
Traffic signal controller for the self-contained simulation.

Manages all 16 intersection traffic signals.  The four inner intersections
(B1, B2, C1, C2) can be controlled by the RL agent; the remaining twelve
use fixed-time cycling.  Emergency-vehicle preemption overrides any mode.

Phase convention (matches ``env/traffic_signal.py``):
    Action 0 → NS_GREEN   (north-south through/right green)
    Action 1 → NS_LEFT    (north-south protected left)
    Action 2 → EW_GREEN   (east-west through/right green)
    Action 3 → EW_LEFT    (east-west protected left)
"""

from __future__ import annotations

import random
from enum import IntEnum
from typing import Dict, List, Optional, Set


# =====================================================================
# Signal phases
# =====================================================================

class SignalPhase(IntEnum):
    """Green phases available at a 4-way intersection."""

    NS_GREEN = 0
    NS_LEFT = 1
    EW_GREEN = 2
    EW_LEFT = 3

    # Yellow sub-phases are tracked separately via ``is_yellow``


# ACTION_TO_PHASE: same mapping as TrafficSignal.ACTION_TO_PHASE
ACTION_TO_PHASE: Dict[int, SignalPhase] = {
    0: SignalPhase.NS_GREEN,
    1: SignalPhase.NS_LEFT,
    2: SignalPhase.EW_GREEN,
    3: SignalPhase.EW_LEFT,
}

# Which incoming travel directions get green for each phase
PHASE_GREEN_DIRS: Dict[SignalPhase, Set[str]] = {
    SignalPhase.NS_GREEN: {"N", "S"},
    SignalPhase.NS_LEFT:  {"N", "S"},
    SignalPhase.EW_GREEN: {"E", "W"},
    SignalPhase.EW_LEFT:  {"E", "W"},
}

# Timing defaults (seconds)
DEFAULT_GREEN_TIME: float = 30.0
DEFAULT_YELLOW_TIME: float = 3.0
MIN_GREEN_TIME: float = 10.0

# Fixed-time phase order for edge intersections
FIXED_PHASE_ORDER: List[SignalPhase] = [
    SignalPhase.NS_GREEN,
    SignalPhase.EW_GREEN,
]


# =====================================================================
# Single intersection signal
# =====================================================================

class IntersectionSignal:
    """
    Traffic signal state for one intersection.

    Supports three control modes:

    * **fixed** — deterministic cycle (NS green → yellow → EW green → yellow).
    * **random** — randomly picks a new phase every 15-30 s.
    * **rl** — phase is set externally by :class:`server.rl_bridge.RLBridge`.
    """

    __slots__ = (
        "id", "phase", "countdown", "is_controlled", "mode",
        "is_yellow", "yellow_countdown", "_pending_phase",
        "_preempt_direction", "_preempt_timer",
        "_random_interval", "time_in_phase",
    )

    def __init__(
        self,
        signal_id: str,
        is_controlled: bool = False,
        mode: str = "fixed",
    ) -> None:
        self.id: str = signal_id
        self.is_controlled: bool = is_controlled
        self.mode: str = mode                         # 'rl', 'fixed', 'random'

        # Phase state
        self.phase: SignalPhase = SignalPhase.NS_GREEN
        self.countdown: float = DEFAULT_GREEN_TIME    # time remaining in current phase
        self.is_yellow: bool = False
        self.yellow_countdown: float = 0.0
        self._pending_phase: Optional[SignalPhase] = None
        self.time_in_phase: float = 0.0

        # Emergency preemption
        self._preempt_direction: Optional[str] = None
        self._preempt_timer: float = 0.0

        # Random-mode helpers
        self._random_interval: float = random.uniform(15.0, 30.0)

    # -----------------------------------------------------------------
    # Tick
    # -----------------------------------------------------------------

    def update(self, dt: float) -> None:
        """Advance signal timers by *dt* seconds."""

        # --- Emergency preemption overrides everything ---
        if self._preempt_direction is not None:
            self._preempt_timer -= dt
            if self._preempt_timer <= 0:
                self._preempt_direction = None
            # While preempted, keep the forced phase and skip normal logic
            return

        # --- Yellow phase ---
        if self.is_yellow:
            self.yellow_countdown -= dt
            if self.yellow_countdown <= 0:
                # End yellow → switch to pending phase
                self.is_yellow = False
                if self._pending_phase is not None:
                    self.phase = self._pending_phase
                    self._pending_phase = None
                self.countdown = (
                    DEFAULT_GREEN_TIME
                    if self.mode != "random"
                    else self._random_interval
                )
                self.time_in_phase = 0.0
            return

        # Increment time spent in current green phase
        self.time_in_phase += dt

        # --- RL mode — phase is set externally, just count down ---
        if self.mode == "rl":
            self.countdown -= dt
            # Don't auto-cycle; wait for rl_bridge to call set_phase()
            return

        # --- Fixed / random cycling ---
        self.countdown -= dt
        if self.countdown <= 0:
            if self.mode == "random":
                new_phase = random.choice(list(SignalPhase))
                while new_phase == self.phase:
                    new_phase = random.choice(list(SignalPhase))
                self._random_interval = random.uniform(15.0, 30.0)
            else:
                # Fixed: cycle through FIXED_PHASE_ORDER
                idx = (FIXED_PHASE_ORDER.index(self.phase) + 1) % len(FIXED_PHASE_ORDER) \
                    if self.phase in FIXED_PHASE_ORDER else 0
                new_phase = FIXED_PHASE_ORDER[idx]
            self._begin_yellow(new_phase)

    # -----------------------------------------------------------------
    # Phase changes
    # -----------------------------------------------------------------

    def set_phase(self, phase: SignalPhase) -> None:
        """
        Externally request a new green phase (used by RL bridge).

        If the phase is different from the current one, a yellow transition
        is inserted automatically.
        """
        if phase == self.phase and not self.is_yellow:
            # Same phase — just reset countdown
            self.countdown = DEFAULT_GREEN_TIME
            return

        # Enforce minimum green time constraint in RL mode to prevent rapid toggling
        if self.mode == "rl" and not self.is_yellow:
            if self.time_in_phase < MIN_GREEN_TIME:
                # Keep current green phase, ignore rapid change
                return

        self._begin_yellow(phase)

    def _begin_yellow(self, next_phase: SignalPhase) -> None:
        """Start a yellow transition toward *next_phase*."""
        self.is_yellow = True
        self.yellow_countdown = DEFAULT_YELLOW_TIME
        self._pending_phase = next_phase
        self.time_in_phase = 0.0

    # -----------------------------------------------------------------
    # Emergency preemption
    # -----------------------------------------------------------------

    def preempt_for_emergency(self, direction: str) -> None:
        """
        Immediately force the signal green for the given direction.

        The preemption lasts for 10 seconds or until cancelled.
        """
        # Pick the matching phase
        if direction in ("N", "S"):
            target = SignalPhase.NS_GREEN
        else:
            target = SignalPhase.EW_GREEN

        # Immediate switch (no yellow for emergencies)
        self.phase = target
        self.is_yellow = False
        self._pending_phase = None
        self._preempt_direction = direction
        self._preempt_timer = 10.0
        self.countdown = 10.0
        self.time_in_phase = 0.0

    # -----------------------------------------------------------------
    # Query
    # -----------------------------------------------------------------

    def allows_passage(self, from_direction: str) -> bool:
        """
        Can a vehicle approaching from *from_direction* pass?

        ``from_direction`` is the direction the vehicle is **travelling**
        (e.g. a vehicle going North entered from the South).  We check
        whether that travel direction has a green light.
        """
        if self.is_yellow:
            return False
        return from_direction in PHASE_GREEN_DIRS.get(self.phase, set())

    def get_state(self) -> Dict:
        """JSON-serialisable snapshot."""
        return {
            "id": self.id,
            "phase": self.phase.name,
            "phase_index": int(self.phase),
            "countdown": round(self.countdown, 1),
            "is_yellow": self.is_yellow,
            "is_controlled": self.is_controlled,
            "mode": self.mode,
            "preempted": self._preempt_direction is not None,
            "preempt_direction": self._preempt_direction,
            "green_directions": list(
                PHASE_GREEN_DIRS.get(self.phase, set())
            ),
        }


# =====================================================================
# Signal controller (manages all 16 intersections)
# =====================================================================

class SignalController:
    """
    Top-level controller that owns one :class:`IntersectionSignal` per
    intersection in the 4×4 grid.
    """

    def __init__(
        self,
        all_nodes: List[str],
        controlled: Set[str],
        default_mode: str = "rl",
    ) -> None:
        """
        Args:
            all_nodes: Every intersection ID.
            controlled: Subset of IDs managed by the RL agent.
            default_mode: Initial mode for controlled intersections
                          ('rl', 'fixed', 'random').
        """
        self.signals: Dict[str, IntersectionSignal] = {}
        for nid in all_nodes:
            is_ctrl = nid in controlled
            mode = default_mode if is_ctrl else "fixed"
            self.signals[nid] = IntersectionSignal(
                signal_id=nid,
                is_controlled=is_ctrl,
                mode=mode,
            )

    # -----------------------------------------------------------------
    # Tick
    # -----------------------------------------------------------------

    def update(
        self,
        dt: float,
        rl_actions: Optional[Dict[str, int]] = None,
    ) -> None:
        """
        Advance all signals by *dt* seconds.

        Args:
            rl_actions: Optional mapping ``{intersection_id: action_int}``
                        for RL-controlled signals.  Ignored for non-RL
                        intersections.
        """
        # Apply RL actions first
        if rl_actions:
            for sig_id, action in rl_actions.items():
                sig = self.signals.get(sig_id)
                if sig is not None and sig.is_controlled and sig.mode == "rl":
                    phase = ACTION_TO_PHASE.get(action, SignalPhase.NS_GREEN)
                    sig.set_phase(phase)

        # Tick all signals
        for sig in self.signals.values():
            sig.update(dt)

    # -----------------------------------------------------------------
    # Emergency preemption (called by SimulationEngine)
    # -----------------------------------------------------------------

    def handle_emergency_preemption(self, emergency_info: List[Dict]) -> None:
        """
        Preempt signals for approaching emergency vehicles.

        Args:
            emergency_info: List of dicts with keys ``to_node`` and
                            ``direction`` (from ``GridWorld.check_emergency_vehicles``).
        """
        for info in emergency_info:
            sig = self.signals.get(info["to_node"])
            if sig is not None:
                sig.preempt_for_emergency(info["direction"])

    # -----------------------------------------------------------------
    # Mode switching
    # -----------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """Change control mode for **controlled** intersections."""
        for sig in self.signals.values():
            if sig.is_controlled:
                sig.mode = mode

    # -----------------------------------------------------------------
    # Queries
    # -----------------------------------------------------------------

    def get_all_states(self) -> Dict[str, Dict]:
        """Return per-intersection signal state dicts."""
        return {sid: sig.get_state() for sid, sig in self.signals.items()}
