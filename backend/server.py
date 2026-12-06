"""Moreeb backend: REST (terrain etc.) + WebSocket live session.

    uvicorn server:app --port 8000

Training runs in a background thread inside TrainingSession and keeps going when browsers disconnect.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from moreeb.config import VehicleConfig, to_dict
from moreeb.physics import Vehicle
from moreeb.session import TrainingSession
from moreeb.terrain import Terrain

sys.setswitchinterval(0.001)  # let the asyncio/WebSocket thread run often while the trainer thread is busy
CKPT_DIR = Path(os.environ.get("MOREEB_CKPT_DIR", Path(__file__).parent / "checkpoints"))
FRAME_HZ = 40.0  # loop rate; Windows timers round to ~15.6 ms, so this lands near 32 fps and only sends new frames
STATS_HZ = 4.0

session: TrainingSession | None = None
clients: set[WebSocket] = set()
outbox: asyncio.Queue | None = None
terrain = Terrain()
_grid = terrain.grid(1.5)


def clean(o):
    """JSON-safe: numpy -> python, NaN/inf -> null (browsers reject NaN)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dumps(o) -> str:
    return json.dumps(clean(o), separators=(",", ":"))


def frame_message(s: dict) -> dict:
    r = lambda a, n: np.round(np.asarray(a, float), n).tolist()
    d = {"type": "frame", "seq": s["seq"], "mode": s["mode"], "ep": s["ep"], "t": round(float(s["t"]), 3),
         "p": r(s["p"], 3), "q": r(s["q"], 4), "v": r(s["v"], 2), "wa": r(s["wa"], 3), "om": r(s["om"], 1),
         "comp": r(s["comp"], 3), "slip": r(s["slip"], 2), "sink": r(s["sink"], 2), "mu": r(s["mu"], 2),
         "steer": round(float(s["steer"]), 3), "act": r(s["act"], 3), "ctrl": r(s["ctrl"], 3),
         "elev": round(float(s["elev"]), 2), "dist": round(float(s["dist"]), 1),
         "speed": round(float(s["speed"]), 2), "slip_mean": round(float(s["slip_mean"]), 3)}
    if s.get("obs") is not None:
        d["obs"] = r(s["obs"], 2)
    viz = s.get("viz")
    if viz:
        d["viz"] = {"a": [r(x, 2) for x in viz["actor"]], "c": [r(x, 2) for x in viz["critic"]],
                    "mean": r(s["vmean"], 3), "value": round(float(s["vvalue"]), 3)}
    return d


async def broadcast(text: str):
    dead = []
    for ws in list(clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def event_pump():
    while True:
        msg = await outbox.get()
        if clients:
            await broadcast(dumps(msg))


async def frame_pump():
    last = -1
    while True:
        await asyncio.sleep(1.0 / FRAME_HZ)
        s = session.latest if session else None
        if s is not None and s["seq"] != last and clients:
            last = s["seq"]
            await broadcast(dumps(frame_message(s)))


async def stats_pump():
    while True:
        await asyncio.sleep(1.0 / STATS_HZ)
        if clients and session:
            await broadcast(dumps(session.live_stats()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global session, outbox
    loop = asyncio.get_running_loop()
    outbox = asyncio.Queue()
    session = TrainingSession(CKPT_DIR, lambda msg: loop.call_soon_threadsafe(outbox.put_nowait, msg))
    tasks = [asyncio.create_task(f()) for f in (event_pump, frame_pump, stats_pump)]
    yield
    for t in tasks:
        t.cancel()
    session.shutdown()


app = FastAPI(title="Moreeb", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/terrain")
def get_terrain():
    return _grid


@app.get("/api/vehicle")
def get_vehicle():
    return {**to_dict(VehicleConfig()), "wheels": ["FL", "FR", "RL", "RR"]}


@app.get("/api/preview")
def preview():
    """Real physics: the truck as it will stand when training starts, with the suspension settled."""
    s = session
    if s is not None and s.status == "idle":
        # idle: the next episode starts from the env's own (random) start pose, so show that instead of a fixed pose,
        # otherwise the truck jumps sideways the moment Start is pressed
        try:
            return clean(s.env.veh.state_dict())
        except Exception:
            pass
    veh = Vehicle(terrain)
    veh.reset(0.0, 6.0, 0.0)
    veh.step_n(120, 1 / 120, 0.0, 0.0, 1.0)
    return clean(veh.state_dict())


@app.get("/api/health")
def health():
    return {"ok": True, "status": session.status if session else "starting",
            "steps": session.total_steps if session else 0, "clients": len(clients)}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        await ws.send_text(dumps(session.hello()))
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("cmd") == "hello":
                await ws.send_text(dumps(session.hello()))
            elif isinstance(msg, dict):
                session.command(msg)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        clients.discard(ws)  # training keeps running; the browser can reconnect any time


_dist = Path(__file__).parent.parent / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
