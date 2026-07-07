"""
Core simulation engine that drives the real-time traffic simulation.

Maintains **two** parallel :class:`GridWorld` instances — one controlled by
the RL agent (``'rl'``) and one using fixed-time signals (``'baseline'``)
— with identical vehicle spawns so the front-end can render a live A/B
comparison.

The engine is designed to be ticked from an ``asyncio`` loop (see
``server/app.py``).  Each :meth:`tick` call advances the simulation by
``dt`` seconds of simulated time.
"""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Dict, List, Optional, Set, Tuple

from server.grid_world import GridWorld, ALL_NODES, CONTROLLED, EDGE_NODES
from server.signal_controller import SignalController, SignalPhase
from server.rl_bridge import RLBridge, CONTROLLED_IDS
from server.metrics_collector import MetricsCollector

logger = logging.getLogger(__name__)


# =====================================================================
# Spawn-rate presets (vehicles per second)
# =====================================================================

DENSITY_RATES: Dict[str, float] = {
    "low": 0.5,           # ~1 vehicle / 2 s
    "medium": 1.0,        # ~1 vehicle / s
    "high": 2.0,          # ~2 vehicles / s
    "rush_hour": 3.0,     # ~3 vehicles / s
}

# Simulation timestep (seconds of simulated time per tick)
DEFAULT_DT: float = 0.05      # 50 ms ⇒ 20 ticks per simulated second

# RL decision interval (simulated seconds between RL calls)
RL_DECISION_INTERVAL: float = 5.0   # matches config.yaml delta_time


# =====================================================================
# Simulation Engine
# =====================================================================

class SimulationEngine:
    """
    Orchestrates two parallel traffic grids, signal controllers, the RL
    bridge, and the metrics collectors.

    Public attributes:
        ``paused``        – simulation is paused
        ``speed``         – simulation speed multiplier (0.5–5.0)
        ``density``       – traffic density preset name
        ``mode``          – current signal control mode string
        ``comparison``    – whether the baseline grid is active
    """

    def __init__(self, project_root: str) -> None:
        self.project_root = project_root

        # --- Grids --------------------------------------------------------
        self.rl_grid = GridWorld()
        self.baseline_grid = GridWorld()

        # --- Signal controllers -------------------------------------------
        self.rl_signals = SignalController(ALL_NODES, CONTROLLED, default_mode="rl")
        self.baseline_signals = SignalController(ALL_NODES, CONTROLLED, default_mode="fixed")

        # --- RL bridge ----------------------------------------------------
        self.rl_bridge = RLBridge(project_root=project_root)

        # --- Metrics ------------------------------------------------------
        self.rl_metrics = MetricsCollector()
        self.baseline_metrics = MetricsCollector()

        # --- State --------------------------------------------------------
        self.paused: bool = False
        self.speed: float = 1.0
        self.density: str = "medium"
        self.mode: str = "rl_comm"         # rl_comm | rl_no_comm | rl_no_gat | fixed | random
        self.comparison: bool = True

        # --- Internal clocks ----------------------------------------------
        self._sim_time: float = 0.0        # cumulative simulated seconds
        self._tick_count: int = 0
        self._spawn_accumulator: float = 0.0
        self._rl_accumulator: float = 0.0

        # Last RL inference result (for streaming to front-end)
        self._last_rl_result: Optional[Dict] = None

        # Apply initial mode
        self._apply_mode(self.mode)

        logger.info("SimulationEngine initialised (project_root=%s)", project_root)

    # -----------------------------------------------------------------
    # Tick
    # -----------------------------------------------------------------

    def tick(self) -> Dict:
        """
        Advance the simulation by one step.

        Returns:
            Full state dict ready for WebSocket serialisation.
        """
        if self.paused:
            return self._build_state()

        dt = DEFAULT_DT * self.speed

        # --- 1. Auto-spawn vehicles --------------------------------------
        self._auto_spawn(dt)

        # --- 2. RL decision (every RL_DECISION_INTERVAL sim-seconds) ------
        self._rl_accumulator += dt
        rl_actions: Optional[Dict[str, int]] = None

        if self._rl_accumulator >= RL_DECISION_INTERVAL:
            self._rl_accumulator = 0.0
            if self.mode.startswith("rl"):
                result = self.rl_bridge.get_actions(
                    self.rl_grid,
                    self.rl_signals,
                    deterministic=True,
                )
                self._last_rl_result = result
                rl_actions = result["actions"]

        # --- 3. Emergency preemption (both grids) -------------------------
        rl_emergencies = self.rl_grid.check_emergency_vehicles()
        self.rl_signals.handle_emergency_preemption(rl_emergencies)
        if self.comparison:
            bl_emergencies = self.baseline_grid.check_emergency_vehicles()
            self.baseline_signals.handle_emergency_preemption(bl_emergencies)

        # --- 4. Update signals --------------------------------------------
        self.rl_signals.update(dt, rl_actions=rl_actions)
        if self.comparison:
            self.baseline_signals.update(dt)

        # --- 5. Update grids (vehicle movement) ---------------------------
        self.rl_grid.update(dt, self.rl_signals.signals)
        if self.comparison:
            self.baseline_grid.update(dt, self.baseline_signals.signals)

        # --- 6. Collect metrics -------------------------------------------
        gate_values = (
            self._last_rl_result.get("gate_values")
            if self._last_rl_result else None
        )
        self.rl_metrics.collect(
            self.rl_grid, self.rl_signals, dt,
            gate_values=gate_values,
            is_rl=True,
        )
        if self.comparison:
            self.baseline_metrics.collect(
                self.baseline_grid, self.baseline_signals, dt,
                is_rl=False,
            )

        # --- 7. Advance clocks --------------------------------------------
        self._sim_time += dt
        self._tick_count += 1

        return self._build_state()

    # -----------------------------------------------------------------
    # Auto-spawning
    # -----------------------------------------------------------------

    def _auto_spawn(self, dt: float) -> None:
        """Spawn vehicles based on the current density preset."""
        rate = DENSITY_RATES.get(self.density, 1.0)
        self._spawn_accumulator += rate * dt

        while self._spawn_accumulator >= 1.0:
            self._spawn_accumulator -= 1.0

            # Deterministic random seeds so both grids get identical spawns
            src = random.choice(EDGE_NODES)
            dst = random.choice(EDGE_NODES)
            while dst == src:
                dst = random.choice(EDGE_NODES)

            roll = random.random()
            if roll < 0.02:
                vtype = "ambulance"
            elif roll < 0.04:
                vtype = "fire_truck"
            elif roll < 0.20:
                vtype = "bus"
            elif roll < 0.35:
                vtype = "truck"
            else:
                vtype = "car"

            vid = f"v{self._tick_count}_{int(self._spawn_accumulator * 1000)}"
            self.rl_grid.spawn_vehicle(src, dst, vtype, vehicle_id=f"rl_{vid}")
            if self.comparison:
                self.baseline_grid.spawn_vehicle(src, dst, vtype, vehicle_id=f"bl_{vid}")

    # -----------------------------------------------------------------
    # Public controls
    # -----------------------------------------------------------------

    def spawn_vehicle(
        self,
        source: str,
        destination: str,
        vehicle_type: str = "car",
    ) -> None:
        """Manually spawn a vehicle in both grids."""
        vid = f"manual_{int(time.time() * 1000) % 100000}"
        self.rl_grid.spawn_vehicle(source, destination, vehicle_type, vehicle_id=f"rl_{vid}")
        if self.comparison:
            self.baseline_grid.spawn_vehicle(source, destination, vehicle_type, vehicle_id=f"bl_{vid}")

    def burst_traffic(self, count: int = 10) -> None:
        """Spawn *count* random vehicles immediately."""
        for i in range(count):
            src = random.choice(EDGE_NODES)
            dst = random.choice(EDGE_NODES)
            while dst == src:
                dst = random.choice(EDGE_NODES)

            roll = random.random()
            if roll < 0.05:
                vtype = "ambulance"
            elif roll < 0.10:
                vtype = "fire_truck"
            elif roll < 0.25:
                vtype = "bus"
            elif roll < 0.40:
                vtype = "truck"
            else:
                vtype = "car"

            vid = f"burst_{i}_{int(time.time() * 1000) % 100000}"
            self.rl_grid.spawn_vehicle(src, dst, vtype, vehicle_id=f"rl_{vid}")
            if self.comparison:
                self.baseline_grid.spawn_vehicle(src, dst, vtype, vehicle_id=f"bl_{vid}")

    def set_mode(self, mode: str) -> None:
        """
        Switch signal control mode.

        Accepted values:
            ``'rl_comm'`` | ``'rl_no_comm'`` | ``'rl_no_gat'`` |
            ``'fixed'`` | ``'random'``
        """
        self.mode = mode
        self._apply_mode(mode)

    def _apply_mode(self, mode: str) -> None:
        if mode == "rl_comm":
            self.rl_signals.set_mode("rl")
            self.rl_bridge.set_communication(True)
            self.rl_bridge.set_use_gat(True)
        elif mode == "rl_no_comm":
            self.rl_signals.set_mode("rl")
            self.rl_bridge.set_communication(False)
            self.rl_bridge.set_use_gat(True)
        elif mode == "rl_no_gat":
            self.rl_signals.set_mode("rl")
            self.rl_bridge.set_communication(False)
            self.rl_bridge.set_use_gat(False)
        elif mode == "fixed":
            self.rl_signals.set_mode("fixed")
        elif mode == "random":
            self.rl_signals.set_mode("random")
        else:
            logger.warning("Unknown mode '%s', defaulting to rl_comm", mode)
            self.rl_signals.set_mode("rl")
            self.rl_bridge.set_communication(True)

    def set_density(self, density: str) -> None:
        if density in DENSITY_RATES:
            self.density = density
        else:
            logger.warning("Unknown density '%s'", density)

    def set_speed(self, multiplier: float) -> None:
        self.speed = max(0.1, min(multiplier, 10.0))

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def reset(self) -> None:
        """Full reset — clear grids, signals, metrics."""
        self.rl_grid.reset()
        self.baseline_grid.reset()
        self.rl_metrics.reset()
        self.baseline_metrics.reset()

        # Recreate signal controllers to reset timers
        self.rl_signals = SignalController(ALL_NODES, CONTROLLED, default_mode="rl")
        self.baseline_signals = SignalController(ALL_NODES, CONTROLLED, default_mode="fixed")
        self._apply_mode(self.mode)

        self._sim_time = 0.0
        self._tick_count = 0
        self._spawn_accumulator = 0.0
        self._rl_accumulator = 0.0
        self._last_rl_result = None
        self.paused = False

    def clear_traffic(self) -> None:
        """Remove all vehicles but keep signal state."""
        self.rl_grid.clear_all_vehicles()
        self.baseline_grid.clear_all_vehicles()

    def toggle_communication(self, enabled: bool) -> None:
        self.rl_bridge.set_communication(enabled)

    def toggle_comparison(self, enabled: bool) -> None:
        self.comparison = enabled
        if not enabled:
            self.baseline_grid.clear_all_vehicles()

    # -----------------------------------------------------------------
    # Build state for WebSocket
    # -----------------------------------------------------------------

    def _build_state(self) -> Dict:
        """
        Assemble the full simulation state for one WebSocket frame.
        """
        rl_state = self.rl_grid.get_state()
        rl_signals_state = self.rl_signals.get_all_states()

        state: Dict = {
            "tick": self._tick_count,
            "sim_time": round(self._sim_time, 2),
            "paused": self.paused,
            "speed": self.speed,
            "density": self.density,
            "mode": self.mode,
            "comparison": self.comparison,

            # RL grid
            "rl": {
                **rl_state,
                "signals": rl_signals_state,
            },

            # RL insights
            "rl_insights": self._last_rl_result or {},

            # Metrics (latest + rolling history)
            "rl_metrics": {
                "latest": (
                    self.rl_metrics.get_latest().to_dict()
                    if self.rl_metrics.get_latest() else {}
                ),
                "history": self.rl_metrics.get_history(100),
            },

            # Topology metadata (sent every frame — small payload)
            "topology": {
                "nodes": ALL_NODES,
                "controlled": list(CONTROLLED),
                "positions": {
                    n: list(p)
                    for n, p in __import__("server.grid_world", fromlist=["POSITIONS"]).POSITIONS.items()
                },
            },
        }

        # Baseline grid (only when comparison is on)
        if self.comparison:
            bl_state = self.baseline_grid.get_state()
            bl_signals_state = self.baseline_signals.get_all_states()
            state["baseline"] = {
                **bl_state,
                "signals": bl_signals_state,
            }
            state["baseline_metrics"] = {
                "latest": (
                    self.baseline_metrics.get_latest().to_dict()
                    if self.baseline_metrics.get_latest() else {}
                ),
                "history": self.baseline_metrics.get_history(100),
            }

        return state

    # -----------------------------------------------------------------
    # Status (for REST /api/status)
    # -----------------------------------------------------------------

    def get_status(self) -> Dict:
        return {
            "tick": self._tick_count,
            "sim_time": round(self._sim_time, 2),
            "paused": self.paused,
            "speed": self.speed,
            "density": self.density,
            "mode": self.mode,
            "comparison": self.comparison,
            "rl_total_vehicles": self.rl_grid.get_state()["total_vehicles"],
            "rl_vehicles_cleared": self.rl_grid.vehicles_cleared,
            "model_loaded": self.rl_bridge.model_loaded,
        }
