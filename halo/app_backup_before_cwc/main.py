"""
PROJECT HALO - Live Hydrological Telemetry Observatory Server
============================================================
FastAPI + WebSocket backend serving real-time telemetry, live PyTorch
LSTM Autoencoder inference, dynamic warning levels, and historical replay.
"""

import os
import sys
import json
import asyncio
from typing import List, Set
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

APP_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.normpath(os.path.join(APP_DIR, ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from inference import HALOInferenceEngine
from replay import ReplayStreamManager

app = FastAPI(title="Project HALO - Live Telemetry Observatory")

# Mount Static Files and Templates
STATIC_DIR = os.path.join(APP_DIR, "static")
TEMPLATES_DIR = os.path.join(APP_DIR, "templates")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Instantiate Inference Engine and Stream Manager
inference_engine = HALOInferenceEngine(W=48, input_dim=2, latent_dim=32)
stream_manager = ReplayStreamManager()

# Connected WebSocket clients
active_connections: Set[WebSocket] = set()


class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        dead_sockets = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                dead_sockets.append(connection)
        for dead in dead_sockets:
            self.disconnect(dead)


manager = ConnectionManager()


@app.on_event("startup")
async def startup_event():
    # Prefill first 47 samples of event stream into inference buffer
    ev_df = stream_manager.streams["event"]
    inference_engine.prefill_from_series(ev_df["water_level"].values[:47])
    # Launch background tick broadcaster
    asyncio.create_task(telemetry_broadcaster_loop())


async def telemetry_broadcaster_loop():
    """Background loop that steps the stream and broadcasts real model inference over WebSockets."""
    while True:
        try:
            if stream_manager.status == "PLAYING":
                obs = stream_manager.get_next_observation()
                if obs:
                    lvl = obs["water_level"]
                    ts = obs["timestamp"]
                    metrics = inference_engine.step(lvl, ts)

                    payload = {
                        "type": "TELEMETRY_FRAME",
                        "obs": obs,
                        "metrics": metrics
                    }
                    await manager.broadcast(payload)

            # Sleep inversely proportional to playback speed (base: 1 tick/sec at 1x)
            delay = max(0.04, 1.0 / stream_manager.speed)
            await asyncio.sleep(delay)
        except Exception as e:
            print(f"Error in telemetry loop: {e}", file=sys.stderr)
            await asyncio.sleep(0.5)


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/status")
async def get_status():
    st_info = stream_manager.get_station_info()
    return {
        "status": stream_manager.status,
        "speed": stream_manager.speed,
        "stream": stream_manager.current_stream_name,
        "station_name": st_info["name"],
        "river_name": st_info["river"],
        "basin_name": st_info.get("basin", ""),
        "index": stream_manager.current_index,
        "total_rows": len(stream_manager.current_data),
        "tau_p99": inference_engine.tau,
        "window_length": inference_engine.W,
        "model_checkpoint": os.path.basename(inference_engine.checkpoint_path)
    }


@app.post("/api/replay/control")
async def control_replay(payload: dict):
    action = payload.get("action", "")
    speed = payload.get("speed")
    stream = payload.get("stream")

    if stream and stream in stream_manager.streams:
        stream_manager.set_stream(stream)
        inference_engine.load_stream_config(stream)
        # Prefill buffer with initial samples from newly chosen stream
        df = stream_manager.streams[stream]
        inference_engine.prefill_from_series(df["water_level"].values[:inference_engine.W - 1])

    if speed is not None:
        stream_manager.set_speed(float(speed))

    if action == "start":
        stream_manager.start()
    elif action == "pause":
        stream_manager.pause()
    elif action == "reset":
        stream_manager.reset()
        df = stream_manager.streams[stream_manager.current_stream_name]
        inference_engine.prefill_from_series(df["water_level"].values[:inference_engine.W - 1])
    elif action == "step":
        obs = stream_manager.get_next_observation()
        if obs:
            lvl = obs["water_level"]
            ts = obs["timestamp"]
            metrics = inference_engine.step(lvl, ts)
            msg = {"type": "TELEMETRY_FRAME", "obs": obs, "metrics": metrics}
            await manager.broadcast(msg)
            return {"status": "STEPPED", "payload": msg}

    st_info = stream_manager.get_station_info()
    status_update = {
        "type": "STATUS_UPDATE",
        "status": stream_manager.status,
        "speed": stream_manager.speed,
        "stream": stream_manager.current_stream_name,
        "station_name": st_info["name"],
        "river_name": st_info["river"],
        "basin_name": st_info.get("basin", ""),
        "tau_p99": inference_engine.tau,
        "index": stream_manager.current_index
    }
    await manager.broadcast(status_update)
    if stream and stream in stream_manager.streams and len(stream_manager.current_data) > 0:
        obs0 = stream_manager.current_data.iloc[stream_manager.current_index]
        metrics0 = inference_engine.step(float(obs0["water_level"]), str(obs0["timestamp"]))
        await manager.broadcast({
            "type": "TELEMETRY_FRAME",
            "obs": {
                "index": stream_manager.current_index,
                "total_rows": len(stream_manager.current_data),
                "progress_pct": round((stream_manager.current_index + 1) / len(stream_manager.current_data) * 100.0, 1),
                "timestamp": str(obs0["timestamp"]),
                "water_level": round(float(obs0["water_level"]), 3),
                "stream_name": stream_manager.current_stream_name,
                "status": stream_manager.status,
                "speed": stream_manager.speed,
            },
            "metrics": metrics0,
        })
    return status_update


@app.post("/api/replay/inject")
async def inject_fault(payload: dict):
    fault_type = payload.get("fault_type", "spike")
    mag = payload.get("magnitude")
    dur = payload.get("duration")
    stream_manager.inject_fault(fault_type, magnitude=mag, duration=dur)
    
    notice = {
        "type": "FAULT_INJECTED",
        "fault_type": fault_type,
        "magnitude": mag,
        "duration": dur
    }
    await manager.broadcast(notice)
    return notice


@app.post("/api/model/switch")
async def switch_model(payload: dict):
    model_name = payload.get("model", "W48")
    global inference_engine
    if model_name == "W24":
        ckpt_path = os.path.join(BASE_DIR, "checkpoints", "W24_full", "checkpoint_best.pt")
        inference_engine = HALOInferenceEngine(checkpoint_path=ckpt_path, W=24, input_dim=2, latent_dim=32)
        inference_engine.tau = 0.00109415
    else:
        ckpt_path = os.path.join(BASE_DIR, "checkpoints", "W48", "checkpoint_best.pt")
        inference_engine = HALOInferenceEngine(checkpoint_path=ckpt_path, W=48, input_dim=2, latent_dim=32)
        inference_engine.tau = 0.0023615

    # Refill buffer
    df = stream_manager.streams[stream_manager.current_stream_name]
    inference_engine.prefill_from_series(df["water_level"].values[:inference_engine.W - 1])

    msg = {
        "type": "MODEL_SWITCHED",
        "model": model_name,
        "window_length": inference_engine.W,
        "tau": inference_engine.tau
    }
    await manager.broadcast(msg)
    return msg


@app.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Send initial handshake
        obs = stream_manager.current_data.iloc[stream_manager.current_index]
        lvl = float(obs["water_level"])
        ts = str(obs["timestamp"])
        metrics = inference_engine.step(lvl, ts)
        st_info = stream_manager.get_station_info()
        
        await websocket.send_json({
            "type": "INIT_HANDSHAKE",
            "station_id": st_info["station"],
            "station_name": st_info["name"],
            "river_name": st_info["river"],
            "basin_name": st_info.get("basin", ""),
            "model_name": "HALO LSTM-Autoencoder",
            "window_length": inference_engine.W,
            "tau_p99": inference_engine.tau,
            "stream": stream_manager.current_stream_name,
            "status": stream_manager.status,
            "speed": stream_manager.speed,
            "metrics": metrics
        })

        # Listen for client command messages over WebSocket
        while True:
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                action = cmd.get("action")
                if action in ["start", "pause", "reset", "step"]:
                    await control_replay(cmd)
                elif action == "inject":
                    await inject_fault(cmd)
                elif action == "set_speed":
                    stream_manager.set_speed(float(cmd.get("speed", 1.0)))
                elif action == "set_stream":
                    await control_replay({"stream": cmd.get("stream", "event")})
            except Exception as e:
                print(f"Error parsing client ws message: {e}", file=sys.stderr)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket connection error: {e}", file=sys.stderr)
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
