"""
Per-intersection traffic signal controller.
Wraps TraCI calls for a single traffic light junction.
Handles state extraction, phase management, and action application.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple


class TrafficSignal:
    """
    Controller for a single traffic-light-controlled intersection.
    
    Manages signal phases, extracts local observations, and applies
    actions via the SUMO TraCI interface.
    
    Attributes:
        id: Junction/traffic-light ID in SUMO.
        incoming_lanes: List of lane IDs feeding into this intersection.
        phases: Available signal phase definitions.
    """

    # Standard 4-phase signal program for a 4-way intersection
    PHASE_DEFS = [
        "GGrrGGrr",  # Phase 0: NS through/right green
        "yyrryyrr",  # Yellow transition
        "rrGGrrGG",  # Phase 1: EW through/right green
        "rryyrryy",  # Yellow transition
        "GrrrGrrr",  # Phase 2: NS left green
        "yrrrYrrr",  # Yellow transition
        "rrrGrrrG",  # Phase 3: EW left green
        "rrryrrry",  # Yellow transition
    ]

    # Action -> phase index mapping (green phases only)
    ACTION_TO_PHASE = {
        0: 0,   # NS green
        1: 4,   # NS left
        2: 2,   # EW green
        3: 6,   # EW left
    }

    def __init__(
        self,
        ts_id: str,
        delta_time: int = 5,
        yellow_time: int = 3,
        min_green: int = 10,
        sumo=None,
    ):
        """
        Initialize traffic signal controller.
        
        Args:
            ts_id: Traffic signal ID in SUMO.
            delta_time: Time between action decisions (seconds).
            yellow_time: Duration of yellow phase (seconds).
            min_green: Minimum green phase duration (seconds).
            sumo: TraCI connection object (traci or libsumo).
        """
        self.id = ts_id
        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.sumo = sumo

        self.incoming_lanes: List[str] = []
        self.outgoing_lanes: List[str] = []
        self.current_phase: int = 0
        self.time_since_last_change: int = 0
        self.next_action_time: int = 0
        self.yellow_phase: bool = False
        self._last_waiting_time: float = 0.0
        self._last_queue_length: float = 0.0

    def initialize(self, sumo) -> None:
        """
        Initialize signal with active SUMO connection.
        Must be called after traci.start().
        
        Args:
            sumo: Active TraCI connection.
        """
        self.sumo = sumo

        # Get incoming and outgoing lanes for this intersection
        links = self.sumo.trafficlight.getControlledLinks(self.id)
        incoming = set()
        outgoing = set()
        for link_group in links:
            for link in link_group if isinstance(link_group, list) else [link_group]:
                if len(link) >= 2:
                    incoming.add(link[0])     # incoming lane
                    outgoing.add(link[1])     # outgoing lane

        self.incoming_lanes = sorted(list(incoming))
        self.outgoing_lanes = sorted(list(outgoing))

        # Set initial phase
        self.sumo.trafficlight.setRedYellowGreenState(
            self.id, self.PHASE_DEFS[0]
        )
        self.current_phase = 0
        self.yellow_phase = False

    def get_state(self) -> np.ndarray:
        """
        Extract local observation for this intersection.
        
        Returns:
            State vector containing per-direction traffic features:
            [queue_length, waiting_time, density, avg_speed, current_phase_onehot]
            Shape: (obs_dim,) — typically 20 (5 features × 4 directions)
        """
        if self.sumo is None:
            return np.zeros(20, dtype=np.float32)

        # Group lanes by direction (up to 4 directions)
        # For simplicity, process all incoming lanes
        num_directions = min(len(self.incoming_lanes), 4)
        state = []

        for i in range(4):
            if i < len(self.incoming_lanes):
                lane = self.incoming_lanes[i]
                try:
                    queue = self.sumo.lane.getLastStepHaltingNumber(lane)
                    waiting = self.sumo.lane.getWaitingTime(lane)
                    density = self.sumo.lane.getLastStepVehicleNumber(lane)
                    speed = self.sumo.lane.getLastStepMeanSpeed(lane)
                except Exception:
                    queue, waiting, density, speed = 0, 0, 0, 0

                # Normalize features
                state.extend([
                    min(queue / 15.0, 1.0),         # Normalized queue length
                    min(waiting / 100.0, 1.0),       # Normalized waiting time
                    min(density / 10.0, 1.0),        # Normalized density
                    speed / 13.89,                   # Normalized speed (max ~50 km/h)
                ])
            else:
                state.extend([0.0, 0.0, 0.0, 0.0])

        # Add current phase as one-hot (4 actions)
        phase_onehot = [0.0] * 4
        action_phase = self.current_phase
        for action, phase in self.ACTION_TO_PHASE.items():
            if phase == self.current_phase:
                phase_onehot[action] = 1.0
                break
        state.extend(phase_onehot)

        return np.array(state, dtype=np.float32)

    def apply_action(self, action: int, sim_step: int) -> None:
        """
        Apply an action (phase selection) to the traffic signal.
        
        Handles yellow phase transitions when changing phases.
        
        Args:
            action: Action index (0-3).
            sim_step: Current simulation step.
        """
        if self.sumo is None:
            return

        new_phase = self.ACTION_TO_PHASE.get(action, 0)

        if new_phase == self.current_phase and not self.yellow_phase:
            # Same phase, no change needed
            return

        if not self.yellow_phase:
            # Insert yellow phase before switching
            yellow_idx = self.current_phase + 1
            if yellow_idx < len(self.PHASE_DEFS):
                self.sumo.trafficlight.setRedYellowGreenState(
                    self.id, self.PHASE_DEFS[yellow_idx]
                )
            self.yellow_phase = True
            self.time_since_last_change = 0
        else:
            # Yellow phase completed, switch to new green
            self.sumo.trafficlight.setRedYellowGreenState(
                self.id, self.PHASE_DEFS[new_phase]
            )
            self.current_phase = new_phase
            self.yellow_phase = False
            self.time_since_last_change = 0

    def get_waiting_time(self) -> float:
        """Get total waiting time across all incoming lanes."""
        if self.sumo is None:
            return 0.0
        total = 0.0
        for lane in self.incoming_lanes:
            try:
                total += self.sumo.lane.getWaitingTime(lane)
            except Exception:
                pass
        return total

    def get_queue_length(self) -> float:
        """Get total queue length across all incoming lanes."""
        if self.sumo is None:
            return 0.0
        total = 0.0
        for lane in self.incoming_lanes:
            try:
                total += self.sumo.lane.getLastStepHaltingNumber(lane)
            except Exception:
                pass
        return total

    def get_throughput(self) -> float:
        """Get number of vehicles passing through in last step."""
        if self.sumo is None:
            return 0.0
        total = 0.0
        for lane in self.outgoing_lanes:
            try:
                total += self.sumo.lane.getLastStepVehicleNumber(lane)
            except Exception:
                pass
        return total

    def get_pressure(self) -> float:
        """
        Get intersection pressure (incoming - outgoing vehicle count).
        Used as an alternative reward signal.
        """
        if self.sumo is None:
            return 0.0
        incoming = sum(
            self.sumo.lane.getLastStepVehicleNumber(l)
            for l in self.incoming_lanes
        )
        outgoing = sum(
            self.sumo.lane.getLastStepVehicleNumber(l)
            for l in self.outgoing_lanes
        )
        return float(incoming - outgoing)

    def get_info(self) -> Dict:
        """Get detailed info dictionary for dashboard display."""
        return {
            "id": self.id,
            "current_phase": self.current_phase,
            "yellow": self.yellow_phase,
            "waiting_time": self.get_waiting_time(),
            "queue_length": self.get_queue_length(),
            "throughput": self.get_throughput(),
            "pressure": self.get_pressure(),
        }
