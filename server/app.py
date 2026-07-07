"""
FastAPI application for the real-time traffic simulation server.

Endpoints
─────────
WebSocket  ``/ws/simulation``         — 20 fps simulation state stream
POST       ``/api/spawn-vehicle``     — spawn a specific vehicle
POST       ``/api/set-mode``          — change signal control mode
POST       ``/api/set-density``       — change traffic density
POST       ``/api/set-speed``         — change simulation speed
POST       ``/api/pause``             — pause simulation
POST       ``/api/resume``            — resume simulation
POST       ``/api/reset``             — full reset
POST       ``/api/clear-traffic``     — remove all vehicles
POST       ``/api/toggle-communication`` — toggle RL comm gate
POST       ``/api/toggle-comparison`` — toggle baseline grid
POST       ``/api/burst-traffic``     — spawn N random vehicles
GET        ``/api/status``            — simulation status snapshot
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure the project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from server.simulation_engine import SimulationEngine


# =====================================================================
# Logging
# =====================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("server.app")


# =====================================================================
# Global simulation state
# =====================================================================

engine: Optional[SimulationEngine] = None
_sim_task: Optional[asyncio.Task] = None

# Target frame interval (seconds).  20 fps ⇒ 50 ms.
FRAME_INTERVAL: float = 1 / 20


# =====================================================================
# Lifespan (startup / shutdown)
# =====================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the simulation engine on startup; clean up on shutdown."""
    global engine
    logger.info("Starting SimulationEngine  (project_root=%s)", PROJECT_ROOT)
    engine = SimulationEngine(project_root=PROJECT_ROOT)
    yield
    logger.info("Shutting down")
    engine = None


# =====================================================================
# FastAPI app
# =====================================================================

app = FastAPI(
    title="MARL Traffic Simulation Server",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the React dev server and any local origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# Request / response models
# =====================================================================

class SpawnVehicleRequest(BaseModel):
    source: str = Field(..., description="Starting intersection ID")
    destination: str = Field(..., description="Destination intersection ID")
    type: str = Field("car", description="Vehicle type")


class SetModeRequest(BaseModel):
    mode: str = Field(
        ...,
        description="One of: rl_comm, rl_no_comm, rl_no_gat, fixed, random",
    )


class SetDensityRequest(BaseModel):
    density: str = Field(
        ...,
        description="One of: low, medium, high, rush_hour",
    )


class SetSpeedRequest(BaseModel):
    speed: float = Field(..., description="Speed multiplier (0.5 – 5.0)")


class ToggleCommunicationRequest(BaseModel):
    enabled: bool


class ToggleComparisonRequest(BaseModel):
    enabled: bool


class BurstTrafficRequest(BaseModel):
    count: int = Field(10, ge=1, le=200, description="Number of vehicles")


# =====================================================================
# WebSocket endpoint — 20 fps simulation stream
# =====================================================================

@app.websocket("/ws/simulation")
async def websocket_simulation(ws: WebSocket):
    """
    Stream simulation state at ~20 fps.

    On each frame the server ticks the simulation engine and sends the
    full JSON state to the connected client.  Multiple clients can
    connect simultaneously; they all see the same shared simulation.
    """
    await ws.accept()
    logger.info("WebSocket client connected")

    try:
        while True:
            t0 = asyncio.get_event_loop().time()

            # Tick the simulation and build the state
            if engine is not None:
                state = engine.tick()
            else:
                state = {"error": "Engine not initialised"}

            # Send as JSON
            await ws.send_text(json.dumps(state, default=str))

            # Maintain target frame rate
            elapsed = asyncio.get_event_loop().time() - t0
            sleep_time = max(0, FRAME_INTERVAL - elapsed)
            await asyncio.sleep(sleep_time)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as exc:
        logger.error("WebSocket error: %s", exc, exc_info=True)


# =====================================================================
# REST endpoints
# =====================================================================

@app.post("/api/spawn-vehicle")
async def spawn_vehicle(req: SpawnVehicleRequest):
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.spawn_vehicle(req.source, req.destination, req.type)
    return {"status": "ok", "source": req.source, "destination": req.destination, "type": req.type}


@app.post("/api/set-mode")
async def set_mode(req: SetModeRequest):
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.set_mode(req.mode)
    return {"status": "ok", "mode": req.mode}


@app.post("/api/set-density")
async def set_density(req: SetDensityRequest):
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.set_density(req.density)
    return {"status": "ok", "density": req.density}


@app.post("/api/set-speed")
async def set_speed(req: SetSpeedRequest):
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.set_speed(req.speed)
    return {"status": "ok", "speed": req.speed}


@app.post("/api/pause")
async def pause():
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.pause()
    return {"status": "ok", "paused": True}


@app.post("/api/resume")
async def resume():
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.resume()
    return {"status": "ok", "paused": False}


@app.post("/api/reset")
async def reset():
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.reset()
    return {"status": "ok"}


@app.post("/api/clear-traffic")
async def clear_traffic():
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.clear_traffic()
    return {"status": "ok"}


@app.post("/api/toggle-communication")
async def toggle_communication(req: ToggleCommunicationRequest):
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.toggle_communication(req.enabled)
    return {"status": "ok", "enabled": req.enabled}


@app.post("/api/toggle-comparison")
async def toggle_comparison(req: ToggleComparisonRequest):
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.toggle_comparison(req.enabled)
    return {"status": "ok", "enabled": req.enabled}


@app.post("/api/burst-traffic")
async def burst_traffic(req: BurstTrafficRequest):
    if engine is None:
        return {"error": "Engine not initialised"}
    engine.burst_traffic(req.count)
    return {"status": "ok", "count": req.count}


@app.get("/api/status")
async def status():
    if engine is None:
        return {"error": "Engine not initialised"}
    return engine.get_status()
