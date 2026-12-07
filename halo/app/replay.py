"""
PROJECT HALO - Telemetry Replay & Anomaly Injection Controller
==============================================================
Provides real-time historical stream replay from CAMELS-GB test datasets,
supporting Start/Pause/Reset playback, speed modulation, and dynamic
on-the-fly synthetic fault injection.
"""

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")


class ReplayStreamManager:
    def __init__(self):
        self.streams = {}
        self.load_all_streams()
        self.current_stream_name = "event"
        self.current_data = self.streams["event"]
        self.current_index = 0
        self.status = "STOPPED"  # PLAYING, PAUSED, STOPPED
        self.speed = 1.0         # 1x, 2x, 5x, 10x, 20x

        # Active injected fault queue
        self.injected_offset_queue = []
        self.active_freeze_val = None
        self.freeze_remaining_hours = 0

    def load_all_streams(self):
        # 1. Historical Event Replay (Event #80)
        p_ev = os.path.join(DATA_DIR, "replay", "replay_event.csv")
        df_ev = pd.read_csv(p_ev)
        self.streams["event"] = df_ev

        # 2. Normal Flow Replay
        p_norm = os.path.join(DATA_DIR, "replay", "replay_normal.csv")
        df_norm = pd.read_csv(p_norm)
        self.streams["normal"] = df_norm

        # 3. Synthetic Anomaly Replay
        p_syn = os.path.join(DATA_DIR, "replay", "replay_synthetic.csv")
        df_syn = pd.read_csv(p_syn)
        self.streams["synthetic"] = df_syn

        # 4. Continuous Test Split
        p_clean = os.path.join(DATA_DIR, "clean", "station_10002_clean.csv")
        df_clean = pd.read_csv(p_clean)
        df_test = df_clean[df_clean["split"] == "test"].copy().reset_index(drop=True)
        self.streams["continuous"] = df_test

        # 5. CWC Indian River Stations (Subarnarekha & Burhabalang Basins)
        self.stream_meta = {
            "event": {"station": "Station 10002", "name": "River Dee at Mar Lodge", "river": "Dee (UK)", "basin": "Dee"},
            "normal": {"station": "Station 10002", "name": "River Dee at Mar Lodge", "river": "Dee (UK)", "basin": "Dee"},
            "synthetic": {"station": "Station 10002", "name": "River Dee at Mar Lodge", "river": "Dee (UK)", "basin": "Dee"},
            "continuous": {"station": "Station 10002", "name": "River Dee at Mar Lodge", "river": "Dee (UK)", "basin": "Dee"},
        }

        cwc_defs = [
            ("cwc_adityapur", "cwc_adityapur_clean.csv", "Adityapur", "Subarnarekha", "Subarnarekha"),
            ("cwc_ghatsila", "cwc_ghatsila_clean.csv", "Ghatsila", "Subarnarekha", "Subarnarekha"),
            ("cwc_rajghat", "cwc_rajghat_clean.csv", "Rajghat", "Subarnarekha", "Subarnarekha"),
            ("cwc_gopiballavpur", "cwc_gopiballavpur_clean.csv", "Gopiballavpur", "Subarnarekha", "Subarnarekha"),
            ("cwc_jamshedpur", "cwc_jamshedpur_clean.csv", "Jamshedpur", "Subarnarekha", "Subarnarekha"),
            ("cwc_muri", "cwc_muri_clean.csv", "Muri", "Subarnarekha", "Subarnarekha"),
            ("cwc_jamsholaghat", "cwc_jamsholaghat_clean.csv", "Jamsholaghat", "Subarnarekha", "Subarnarekha"),
            ("cwc_govindpur", "cwc_govindpur_nh5_road_bridge_clean.csv", "Govindpur (Tidal)", "Burhabalang", "Burhabalang"),
        ]

        for key, fname, sname, rname, bname in cwc_defs:
            fpath = os.path.join(DATA_DIR, "clean", fname)
            if os.path.exists(fpath):
                df_cwc = pd.read_csv(fpath)
                self.streams[key] = df_cwc
                self.stream_meta[key] = {"station": key, "name": sname, "river": rname, "basin": bname}

    def get_station_info(self, stream_name=None):
        st = stream_name or self.current_stream_name
        return self.stream_meta.get(st, {"station": st, "name": st.upper(), "river": "River", "basin": "Basin"})

    def set_stream(self, stream_name):
        if stream_name in self.streams:
            self.current_stream_name = stream_name
            self.current_data = self.streams[stream_name]
            self.current_index = 0
            self.status = "STOPPED"
            self.injected_offset_queue.clear()
            self.active_freeze_val = None
            self.freeze_remaining_hours = 0
            return True
        return False

    def start(self):
        self.status = "PLAYING"

    def pause(self):
        self.status = "PAUSED"

    def reset(self):
        self.current_index = 0
        self.status = "STOPPED"
        self.injected_offset_queue.clear()
        self.active_freeze_val = None
        self.freeze_remaining_hours = 0

    def set_speed(self, speed_val):
        self.speed = max(0.5, min(50.0, float(speed_val)))

    def inject_fault(self, fault_type, magnitude=None, duration=None):
        """Queue a real-time synthetic fault into the live stream."""
        if fault_type == "spike":
            mag = magnitude if magnitude is not None else 0.85
            # Single-step impulse
            self.injected_offset_queue.append((mag, "SPIKE_FAULT"))
        elif fault_type == "rapid_rise":
            # Ramp over duration hours
            dur = duration if duration is not None else 4
            mag = magnitude if magnitude is not None else 0.60
            step = mag / dur
            for i in range(1, dur + 1):
                self.injected_offset_queue.append((step * i, "RAPID_RISE_FAULT"))
        elif fault_type == "level_shift":
            # Persistent step displacement
            mag = magnitude if magnitude is not None else 0.50
            dur = duration if duration is not None else 12
            for _ in range(dur):
                self.injected_offset_queue.append((mag, "LEVEL_SHIFT_FAULT"))
        elif fault_type == "flatline":
            dur = duration if duration is not None else 8
            self.freeze_remaining_hours = dur
        return True

    def get_next_observation(self):
        """Returns the next row from the active stream with any live injected faults applied."""
        if len(self.current_data) == 0:
            return None

        row = self.current_data.iloc[self.current_index]
        ts = str(row["timestamp"])
        raw_level = float(row["water_level"])
        ev_flag = int(row.get("high_water_event", 0)) if not pd.isna(row.get("high_water_event", 0)) else 0
        preset_anomaly = str(row.get("anomaly_type", "")) if not pd.isna(row.get("anomaly_type", "")) else ""

        effective_level = raw_level
        injected_label = ""

        # Apply flatline freeze if active
        if self.freeze_remaining_hours > 0:
            if self.active_freeze_val is None:
                self.active_freeze_val = raw_level
            effective_level = self.active_freeze_val
            injected_label = "SENSOR_FLATLINE"
            self.freeze_remaining_hours -= 1
            if self.freeze_remaining_hours == 0:
                self.active_freeze_val = None
        else:
            self.active_freeze_val = None
            # Apply additive offset from fault queue
            if len(self.injected_offset_queue) > 0:
                offset, label = self.injected_offset_queue.pop(0)
                effective_level += offset
                injected_label = label

        total_rows = len(self.current_data)
        progress = (self.current_index + 1) / total_rows * 100.0

        obs = {
            "index": self.current_index,
            "total_rows": total_rows,
            "progress_pct": round(progress, 1),
            "timestamp": ts,
            "water_level": round(effective_level, 3),
            "raw_water_level": round(raw_level, 3),
            "is_event": bool(ev_flag == 1),
            "preset_anomaly": preset_anomaly,
            "injected_fault": injected_label,
            "stream_name": self.current_stream_name,
            "status": self.status,
            "speed": self.speed
        }

        # Advance index if playing
        if self.status == "PLAYING":
            self.current_index = (self.current_index + 1) % total_rows

        return obs
