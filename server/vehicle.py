"""
Vehicle entity for the self-contained traffic simulation.

Each vehicle moves along a pre-computed route of road segments, obeys traffic
signals, follows other vehicles with a safe gap, and respects emergency-vehicle
priority rules.  Physics are kept simple (constant-acceleration kinematic model)
so the simulation runs comfortably at 20 fps on a single core.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Per-type vehicle specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VehicleSpec:
    """Immutable specification for one vehicle type."""

    max_speed: float          # m/s
    length: float             # meters
    accel: float              # m/s²
    decel: float              # m/s²
    color: str                # hex colour for the frontend
    priority: int             # higher ⇒ more important (emergency > 1)


VEHICLE_SPECS: Dict[str, VehicleSpec] = {
    "car": VehicleSpec(
        max_speed=11.1, length=4.5, accel=2.6, decel=4.5,
        color="#06b6d4", priority=1,
    ),
    "bus": VehicleSpec(
        max_speed=8.3, length=12.0, accel=1.2, decel=3.0,
        color="#f59e0b", priority=1,
    ),
    "truck": VehicleSpec(
        max_speed=8.3, length=8.0, accel=1.0, decel=3.0,
        color="#8b5cf6", priority=1,
    ),
    "ambulance": VehicleSpec(
        max_speed=16.7, length=6.0, accel=3.5, decel=5.0,
        color="#ef4444", priority=10,
    ),
    "fire_truck": VehicleSpec(
        max_speed=13.9, length=10.0, accel=2.0, decel=4.0,
        color="#f97316", priority=8,
    ),
}

EMERGENCY_TYPES = {"ambulance", "fire_truck"}

# Distance (in position-fraction) at which a vehicle starts to decelerate
# when approaching the vehicle ahead.  Translates to real metres via road
# length (default 200 m → ~0.05 = 10 m gap).
SAFE_FOLLOWING_GAP: float = 0.04          # fraction of road length
MIN_STOP_GAP: float = 0.015              # absolute minimum gap


# ---------------------------------------------------------------------------
# Vehicle class
# ---------------------------------------------------------------------------

class Vehicle:
    """
    A single vehicle moving through the 4×4 grid network.

    Movement model
    ──────────────
    * ``position_on_road`` runs from 0.0 (start) to 1.0 (end) of the
      current road segment.
    * When ``position_on_road >= 1.0`` the vehicle transitions to the next
      segment in its route (if allowed by the traffic signal).
    * Speed changes via constant acceleration / deceleration each tick.
    """

    __slots__ = (
        "id", "vehicle_type", "spec",
        "x", "y", "angle", "speed",
        "route", "current_road_idx", "position_on_road",
        "waiting", "wait_time", "total_wait_time",
        "is_emergency", "completed", "spawned_tick",
        "_flash_counter",
    )

    def __init__(
        self,
        vehicle_type: str,
        route: List[str],
        vehicle_id: Optional[str] = None,
        spawned_tick: int = 0,
    ) -> None:
        """
        Create a new vehicle.

        Args:
            vehicle_type: One of the keys in ``VEHICLE_SPECS``.
            route: Ordered list of intersection IDs the vehicle will traverse.
            vehicle_id: Optional explicit ID (auto-generated UUID if *None*).
            spawned_tick: Simulation tick when vehicle was spawned.
        """
        if vehicle_type not in VEHICLE_SPECS:
            raise ValueError(
                f"Unknown vehicle type '{vehicle_type}'. "
                f"Choose from {list(VEHICLE_SPECS)}"
            )

        self.id: str = vehicle_id or uuid.uuid4().hex[:10]
        self.vehicle_type: str = vehicle_type
        self.spec: VehicleSpec = VEHICLE_SPECS[vehicle_type]

        # Spatial state
        self.x: float = 0.0
        self.y: float = 0.0
        self.angle: float = 0.0           # degrees, 0 = east
        self.speed: float = 0.0           # current speed in m/s

        # Route tracking
        self.route: List[str] = route
        self.current_road_idx: int = 0    # index into route (road = route[i]→route[i+1])
        self.position_on_road: float = 0.0

        # Waiting / timing
        self.waiting: bool = False
        self.wait_time: float = 0.0
        self.total_wait_time: float = 0.0
        self.spawned_tick: int = spawned_tick

        # Emergency
        self.is_emergency: bool = vehicle_type in EMERGENCY_TYPES
        self.completed: bool = False

        # Internal flash counter for UI blinking
        self._flash_counter: int = 0

    # -----------------------------------------------------------------
    # Physics update
    # -----------------------------------------------------------------

    def update(
        self,
        dt: float,
        can_move: bool,
        front_vehicle_pos: Optional[float] = None,
        road_length: float = 200.0,
    ) -> None:
        """
        Advance the vehicle by one tick.

        Args:
            dt: Time step in seconds.
            can_move: ``False`` when a red signal blocks the vehicle at the
                      end of the current road segment.
            front_vehicle_pos: Position (0–1) of the vehicle directly ahead
                               on the same road, or *None* if the lane is
                               clear ahead.
            road_length: Physical length of the current road in metres.
        """
        target_speed = self.spec.max_speed
        stopping = False

        # --- 1. Determine target speed -----------------------------------

        # A. Can the vehicle pass the intersection at the end of this road?
        if not can_move and self.position_on_road >= 0.85:
            # Begin stopping for the red light
            target_speed = 0.0
            stopping = True

        # B. Is there a vehicle ahead?
        if front_vehicle_pos is not None:
            gap = front_vehicle_pos - self.position_on_road
            if gap < SAFE_FOLLOWING_GAP:
                # Too close — match or slow below leader
                target_speed = 0.0
                stopping = True
            elif gap < SAFE_FOLLOWING_GAP * 2:
                # Getting close — ease off
                frac = (gap - SAFE_FOLLOWING_GAP) / SAFE_FOLLOWING_GAP
                target_speed = min(target_speed, self.spec.max_speed * frac)

        # --- 2. Accelerate / decelerate ----------------------------------

        if self.speed < target_speed:
            self.speed = min(
                self.speed + self.spec.accel * dt,
                target_speed,
            )
        elif self.speed > target_speed:
            self.speed = max(
                self.speed - self.spec.decel * dt,
                max(target_speed, 0.0),
            )

        # --- 3. Update position ------------------------------------------

        if self.speed > 0.01:
            delta_pos = (self.speed * dt) / road_length
            self.position_on_road += delta_pos
            self.waiting = False
            self.wait_time = 0.0
        else:
            self.speed = 0.0
            if stopping:
                self.waiting = True
                self.wait_time += dt
                self.total_wait_time += dt

        # Clamp when stopped at intersection
        if not can_move and self.position_on_road >= 0.98:
            self.position_on_road = 0.98

        # Increment flash counter for emergency siren animation
        if self.is_emergency:
            self._flash_counter += 1

    # -----------------------------------------------------------------
    # Advance to next road segment
    # -----------------------------------------------------------------

    def advance_to_next_road(self) -> bool:
        """
        Move the vehicle to the start of the next road in its route.

        Returns:
            ``True`` if there is a next road, ``False`` if the route is
            complete and the vehicle should be removed.
        """
        self.current_road_idx += 1
        if self.current_road_idx >= len(self.route) - 1:
            self.completed = True
            return False
        self.position_on_road = 0.0
        return True

    # -----------------------------------------------------------------
    # Serialisation for WebSocket
    # -----------------------------------------------------------------

    def get_state(self) -> Dict:
        """Return a JSON-serialisable snapshot of this vehicle."""
        state: Dict = {
            "id": self.id,
            "type": self.vehicle_type,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "angle": round(self.angle, 1),
            "speed": round(self.speed, 2),
            "max_speed": self.spec.max_speed,
            "color": self.spec.color,
            "length": self.spec.length,
            "waiting": self.waiting,
            "wait_time": round(self.wait_time, 1),
            "is_emergency": self.is_emergency,
            "priority": self.spec.priority,
            "route": self.route,
            "current_road_idx": self.current_road_idx,
            "position_on_road": round(self.position_on_road, 4),
        }
        if self.is_emergency:
            state["flashing"] = (self._flash_counter // 3) % 2 == 0
            state["siren"] = True
        return state

    # -----------------------------------------------------------------
    # Dunder helpers
    # -----------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Vehicle(id={self.id!r}, type={self.vehicle_type!r}, "
            f"road={self.current_road_idx}, pos={self.position_on_road:.3f}, "
            f"speed={self.speed:.1f})"
        )
