"""Persistent life-state for the fly (survives program restarts).

Distinguishes:
  - neural membrane state   (NOT persisted in v1 - recreated fresh each launch)
  - individual life state   (persisted here: age, energy, position, ...)
"""
from __future__ import annotations

import json
from pathlib import Path

import config


DEFAULTS = {
    "fly_id": config.FLY_ID,
    "age_sim_seconds": 0.0,
    "energy": 1.0,
    "position": [0.0, 0.0, 0.7],
    "heading": 0.0,
    "last_seen_target": None,
    "distance_walked": 0.0,
    "created_at": None,
}


class FlyState:
    def __init__(self, path: Path | None = None):
        self.path = path or config.STATE_FILE
        self.data = dict(DEFAULTS)
        self._last_saved_age = 0.0

    def load(self):
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                self.data.update(loaded)
                return True
            except Exception:
                return False
        return False

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def maybe_save(self, force=False):
        if force or (
            self.data["age_sim_seconds"] - self._last_saved_age
            >= config.STATE_SAVE_EVERY_SIM_SECONDS
        ):
            self.save()
            self._last_saved_age = self.data["age_sim_seconds"]
