"""
4×4 grid world for the self-contained traffic simulation.

The grid has 16 intersections (A0–D3) connected by bidirectional road segments.
Vehicles are spawned at edge nodes, follow BFS-computed shortest paths, and are
removed upon reaching their destination.

Coordinate convention (matches the React front-end):
    Row A ⇒ y = 3  (top)          Columns 0-3 ⇒ x = 0-3 (left to right)
    Row B ⇒ y = 2
    Row C ⇒ y = 1
    Row D ⇒ y = 0  (bottom)

Road segments are 200 m long.
"""

from __future__ import annotations

import random
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from server.vehicle import (
    Vehicle,
    VehicleSpec,
    VEHICLE_SPECS,
    EMERGENCY_TYPES,
    SAFE_FOLLOWING_GAP,
    MIN_STOP_GAP,
)


# =====================================================================
# Constants
# =====================================================================

ROWS = ["A", "B", "C", "D"]
COLS = [0, 1, 2, 3]

ALL_NODES: List[str] = [f"{r}{c}" for r in ROWS for c in COLS]

# Grid positions: (col, row_index_from_top)
# A row = top (y=3), D row = bottom (y=0)
ROW_Y = {"A": 3, "B": 2, "C": 1, "D": 0}
POSITIONS: Dict[str, Tuple[int, int]] = {
    f"{r}{c}": (c, ROW_Y[r]) for r in ROWS for c in COLS
}

# RL-controlled intersections (inner 2×2 grid)
CONTROLLED: Set[str] = {"B1", "B2", "C1", "C2"}

# Edge nodes — valid spawn/destination points
EDGE_NODES: List[str] = [
    n for n in ALL_NODES if n not in CONTROLLED
]

# Default road length in metres
ROAD_LENGTH: float = 200.0

# Build adjacency dict (horizontal + vertical neighbours)
ADJACENCY: Dict[str, List[str]] = {n: [] for n in ALL_NODES}
for r_idx, r in enumerate(ROWS):
    for c in COLS:
        node = f"{r}{c}"
        # right neighbour
        if c + 1 <= 3:
            ADJACENCY[node].append(f"{r}{c + 1}")
        # left neighbour
        if c - 1 >= 0:
            ADJACENCY[node].append(f"{r}{c - 1}")
        # neighbour below (next row letter)
        if r_idx + 1 < len(ROWS):
            ADJACENCY[node].append(f"{ROWS[r_idx + 1]}{c}")
        # neighbour above (prev row letter)
        if r_idx - 1 >= 0:
            ADJACENCY[node].append(f"{ROWS[r_idx - 1]}{c}")


# =====================================================================
# Road segment
# =====================================================================

class RoadSegment:
    """
    A directed road between two adjacent intersections.

    Vehicles live on exactly one ``RoadSegment`` at a time and move from
    ``position_on_road = 0`` (start / ``from_node``) to ``1`` (end /
    ``to_node``).
    """

    __slots__ = ("from_node", "to_node", "length", "vehicles", "_key")

    def __init__(self, from_node: str, to_node: str, length: float = ROAD_LENGTH):
        self.from_node = from_node
        self.to_node = to_node
        self.length = length
        self.vehicles: List[Vehicle] = []
        self._key = (from_node, to_node)

    # ---- helpers ----

    @property
    def congestion(self) -> float:
        """Congestion ratio 0–1.  Rough heuristic: >8 vehicles = full."""
        return min(len(self.vehicles) / 8.0, 1.0)

    @property
    def vehicle_count(self) -> int:
        return len(self.vehicles)

    def has_emergency_vehicle(self) -> bool:
        return any(v.is_emergency for v in self.vehicles)

    def get_sorted_vehicles(self) -> List[Vehicle]:
        """Return vehicles ordered by position ascending (back → front)."""
        return sorted(self.vehicles, key=lambda v: v.position_on_road)

    def __repr__(self) -> str:
        return f"Road({self.from_node}→{self.to_node}, veh={len(self.vehicles)})"


# =====================================================================
# BFS shortest path
# =====================================================================

def shortest_path(src: str, dst: str) -> Optional[List[str]]:
    """
    BFS shortest path on the grid graph.

    Returns:
        Ordered list of node IDs from *src* to *dst* inclusive, or *None*
        if no path exists (shouldn't happen on a connected grid).
    """
    if src == dst:
        return [src]
    visited: Set[str] = {src}
    queue: deque[Tuple[str, List[str]]] = deque([(src, [src])])
    while queue:
        node, path = queue.popleft()
        for neighbour in ADJACENCY.get(node, []):
            if neighbour not in visited:
                new_path = path + [neighbour]
                if neighbour == dst:
                    return new_path
                visited.add(neighbour)
                queue.append((neighbour, new_path))
    return None


# =====================================================================
# Direction helper (for signal checks)
# =====================================================================

def _direction_between(from_node: str, to_node: str) -> str:
    """
    Return the cardinal direction of travel from *from_node* to *to_node*.

    Returns one of ``'N'``, ``'S'``, ``'E'``, ``'W'``.
    """
    fx, fy = POSITIONS[from_node]
    tx, ty = POSITIONS[to_node]
    dx, dy = tx - fx, ty - fy
    if abs(dx) > abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"


# =====================================================================
# GridWorld
# =====================================================================

class GridWorld:
    """
    Self-contained 4×4 traffic grid simulation.

    Owns all :class:`RoadSegment` objects and all :class:`Vehicle` instances
    currently in the network.  The :meth:`update` method advances every
    vehicle by one time-step.
    """

    def __init__(self) -> None:
        # Build all directed road segments
        self.roads: Dict[Tuple[str, str], RoadSegment] = {}
        for node, neighbours in ADJACENCY.items():
            for nb in neighbours:
                key = (node, nb)
                self.roads[key] = RoadSegment(node, nb)

        # Statistics
        self.vehicles_cleared: int = 0
        self.total_vehicles_spawned: int = 0
        self._active_vehicles: Dict[str, Vehicle] = {}  # id → Vehicle
        self._tick: int = 0

    # -----------------------------------------------------------------
    # Spawn
    # -----------------------------------------------------------------

    def spawn_vehicle(
        self,
        source: str,
        destination: str,
        vehicle_type: str = "car",
        vehicle_id: Optional[str] = None,
    ) -> Optional[Vehicle]:
        """
        Create a vehicle, compute its route via BFS, and place it on the
        first road segment.

        Args:
            source: Starting intersection ID (should be an edge node).
            destination: Destination intersection ID.
            vehicle_type: Key into ``VEHICLE_SPECS``.
            vehicle_id: Optional explicit ID.

        Returns:
            The newly created :class:`Vehicle`, or *None* if no valid route
            exists.
        """
        route = shortest_path(source, destination)
        if route is None or len(route) < 2:
            return None

        veh = Vehicle(
            vehicle_type=vehicle_type,
            route=route,
            vehicle_id=vehicle_id,
            spawned_tick=self._tick,
        )

        # Place on first road segment
        first_road_key = (route[0], route[1])
        road = self.roads.get(first_road_key)
        if road is None:
            return None

        road.vehicles.append(veh)
        self._active_vehicles[veh.id] = veh
        self.total_vehicles_spawned += 1
        return veh

    def spawn_random_vehicle(self, vehicle_type: Optional[str] = None) -> Optional[Vehicle]:
        """
        Spawn a vehicle with random source, destination, and (optionally)
        type.  Sources and destinations are restricted to edge nodes.
        """
        src = random.choice(EDGE_NODES)
        dst = random.choice(EDGE_NODES)
        while dst == src:
            dst = random.choice(EDGE_NODES)

        if vehicle_type is None:
            # Weighted random: emergency vehicles are rare
            roll = random.random()
            if roll < 0.02:
                vehicle_type = "ambulance"
            elif roll < 0.04:
                vehicle_type = "fire_truck"
            elif roll < 0.20:
                vehicle_type = "bus"
            elif roll < 0.35:
                vehicle_type = "truck"
            else:
                vehicle_type = "car"

        return self.spawn_vehicle(src, dst, vehicle_type)

    # -----------------------------------------------------------------
    # Core update
    # -----------------------------------------------------------------

    def update(
        self,
        dt: float,
        signals: Dict[str, object],
    ) -> int:
        """
        Advance the simulation by *dt* seconds.

        Args:
            dt: Time step in seconds.
            signals: Mapping of intersection_id → ``IntersectionSignal``
                     object (must expose ``.allows_passage(from_dir)``).

        Returns:
            Number of vehicles that completed their route this tick.
        """
        self._tick += 1
        cleared_this_tick = 0

        # Process roads: for each road, update vehicles in back-to-front
        # order so the front vehicle moves first and others react.
        for road in self.roads.values():
            if not road.vehicles:
                continue

            sorted_vehs = road.get_sorted_vehicles()

            for idx, veh in enumerate(sorted_vehs):
                # --- Signal check at end of road --------------------------
                to_node = road.to_node
                from_node = road.from_node
                direction = _direction_between(from_node, to_node)

                can_move = True
                if veh.position_on_road >= 0.85:
                    signal = signals.get(to_node)
                    if signal is not None:
                        if veh.is_emergency:
                            # Emergency vehicles always pass
                            can_move = True
                        else:
                            can_move = signal.allows_passage(direction)

                # --- Front vehicle gap ------------------------------------
                front_pos: Optional[float] = None
                if idx < len(sorted_vehs) - 1:
                    if veh.is_emergency:
                        # Emergency vehicles ignore standard vehicles and only maintain gap with other emergency vehicles ahead
                        next_ev = None
                        for f_idx in range(idx + 1, len(sorted_vehs)):
                            if sorted_vehs[f_idx].is_emergency:
                                next_ev = sorted_vehs[f_idx]
                                break
                        if next_ev is not None:
                            front_pos = next_ev.position_on_road
                    else:
                        front_pos = sorted_vehs[idx + 1].position_on_road

                # --- Emergency yielding (same-road) -----------------------
                # Standard vehicles continue moving to clear the lane, while
                # intersection signals are preemptively forced green to let
                # the emergency vehicle pass smoothly without being blocked.


                veh.update(dt, can_move, front_pos, road.length)

            # --- Transition vehicles that reached end of road -------------
            remaining: List[Vehicle] = []
            for veh in road.vehicles:
                if veh.position_on_road >= 1.0:
                    if veh.advance_to_next_road():
                        # Move to next road
                        next_from = veh.route[veh.current_road_idx]
                        next_to = veh.route[veh.current_road_idx + 1]
                        next_road = self.roads.get((next_from, next_to))
                        if next_road is not None:
                            next_road.vehicles.append(veh)
                        else:
                            # Should not happen on valid grid
                            veh.completed = True
                            self.vehicles_cleared += 1
                            cleared_this_tick += 1
                            self._active_vehicles.pop(veh.id, None)
                    else:
                        # Route complete
                        self.vehicles_cleared += 1
                        cleared_this_tick += 1
                        self._active_vehicles.pop(veh.id, None)
                else:
                    remaining.append(veh)
            road.vehicles = remaining

        # --- Update pixel positions for all active vehicles ---------------
        self._update_vehicle_positions()

        return cleared_this_tick

    # -----------------------------------------------------------------
    # Vehicle pixel-coordinate interpolation
    # -----------------------------------------------------------------

    def _update_vehicle_positions(self) -> None:
        """Interpolate (x, y, angle) for every active vehicle."""
        for road in self.roads.values():
            if not road.vehicles:
                continue
            fx, fy = POSITIONS[road.from_node]
            tx, ty = POSITIONS[road.to_node]
            for veh in road.vehicles:
                t = max(0.0, min(veh.position_on_road, 1.0))
                veh.x = fx + (tx - fx) * t
                veh.y = fy + (ty - fy) * t
                veh.angle = math.degrees(math.atan2(ty - fy, tx - fx))

    # -----------------------------------------------------------------
    # Queries
    # -----------------------------------------------------------------

    def get_road_congestion(self, from_node: str, to_node: str) -> float:
        """Return congestion ratio (0–1) for the given directed road."""
        road = self.roads.get((from_node, to_node))
        return road.congestion if road else 0.0

    def check_emergency_vehicles(self) -> List[Dict]:
        """
        Return a list describing every road that currently has an
        emergency vehicle close to its end (approaching an intersection).

        Each entry: ``{"road": (from, to), "to_node": str, "direction": str}``
        """
        emergencies: List[Dict] = []
        for key, road in self.roads.items():
            for veh in road.vehicles:
                if veh.is_emergency and veh.position_on_road >= 0.75:
                    emergencies.append({
                        "road": key,
                        "to_node": road.to_node,
                        "direction": _direction_between(road.from_node, road.to_node),
                        "vehicle_id": veh.id,
                        "distance_m": (1.0 - veh.position_on_road) * road.length,
                    })
        return emergencies

    def get_intersection_stats(self, node_id: str) -> Dict:
        """
        Aggregate queue / density / speed / waiting-time for all incoming
        roads of the given intersection.  Returns a dict with 4 directions
        (N, S, E, W) each containing (queue, waiting, density, speed).
        """
        stats: Dict[str, Dict[str, float]] = {}
        for direction_label in ("N", "S", "E", "W"):
            stats[direction_label] = {
                "queue": 0.0,
                "waiting_time": 0.0,
                "density": 0.0,
                "avg_speed": 0.0,
            }

        for nb in ADJACENCY.get(node_id, []):
            road = self.roads.get((nb, node_id))
            if road is None:
                continue
            direction = _direction_between(nb, node_id)
            vehs = road.vehicles
            q = sum(1 for v in vehs if v.waiting)
            wt = sum(v.wait_time for v in vehs)
            density = len(vehs)
            avg_spd = (
                sum(v.speed for v in vehs) / len(vehs) if vehs else 0.0
            )
            stats[direction] = {
                "queue": float(q),
                "waiting_time": wt,
                "density": float(density),
                "avg_speed": avg_spd,
            }
        return stats

    # -----------------------------------------------------------------
    # State for WebSocket
    # -----------------------------------------------------------------

    def get_state(self) -> Dict:
        """Return the full world state as a JSON-serialisable dict."""
        vehicles_list: List[Dict] = []
        for road in self.roads.values():
            for veh in road.vehicles:
                vehicles_list.append(veh.get_state())

        roads_state: List[Dict] = []
        for key, road in self.roads.items():
            roads_state.append({
                "from": road.from_node,
                "to": road.to_node,
                "vehicle_count": road.vehicle_count,
                "congestion": round(road.congestion, 3),
                "has_emergency": road.has_emergency_vehicle(),
            })

        return {
            "vehicles": vehicles_list,
            "roads": roads_state,
            "total_vehicles": len(self._active_vehicles),
            "vehicles_cleared": self.vehicles_cleared,
            "total_spawned": self.total_vehicles_spawned,
            "tick": self._tick,
        }

    def clear_all_vehicles(self) -> None:
        """Remove every vehicle from the grid."""
        for road in self.roads.values():
            road.vehicles.clear()
        self._active_vehicles.clear()

    def reset(self) -> None:
        """Full reset — clear vehicles and counters."""
        self.clear_all_vehicles()
        self.vehicles_cleared = 0
        self.total_vehicles_spawned = 0
        self._tick = 0
