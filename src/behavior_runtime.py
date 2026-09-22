"""behavior_runtime_v1.1 — system-level startup lifecycle.

ONE concept added on top of the frozen stack:

    START -> NEURAL_SETTLE (5 s) -> BASELINE_CALIBRATION -> ACTIVE

During NEURAL_SETTLE the MaleCNS runs normally and every decoder still computes and
logs, but behavioral outputs are NOT armed (not applied). After the settle window the
system is ACTIVE and outputs are applied.

This is deliberately NOT a per-pathway / per-decoder warm-up. There is ONE boolean,
`behavior_armed`, applied uniformly at the output stage to ALL motor outputs
(escape, steering, forward, reverse). No neural model, encoder, threshold or decoder
is changed. The MaleCNS is NOT reset at the settle boundary: it settles naturally.

Rationale: 6A3 hold-out seed 2003 produced one deterministic escape at post-settle
tick 2 under zero injection (a frozen escape-population startup transient crossing
the event threshold). The runtime, not the vision encoder, is where a startup
lifecycle belongs.
"""
from __future__ import annotations

import json
from pathlib import Path

import config

_CFG_PATH = Path(__file__).resolve().parent.parent / "config" / "behavior_runtime_v1.1.json"


def load_runtime_config(path: Path | str | None = None) -> dict:
    p = Path(path) if path else _CFG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


class BehaviorRuntime:
    """Owns the startup lifecycle state machine for one simulation instance."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or load_runtime_config()
        self.cfg = cfg
        lc = cfg["lifecycle"]
        self.startup_settle_s = float(lc["startup_settle_s"])
        self.startup_settle_ticks = int(lc.get(
            "startup_settle_ticks",
            round(self.startup_settle_s / config.BRAIN_DT),
        ))
        self.brain_dt = float(lc.get("brain_dt_s", config.BRAIN_DT))
        self._tick = 0
        # log of events observed while NOT armed (diagnostics only, never hidden)
        self.settle_events: list[dict] = []

    # ---- lifecycle ----
    @property
    def phase(self) -> str:
        return "NEURAL_SETTLE" if not self.armed else "ACTIVE"

    @property
    def armed(self) -> bool:
        return self._tick >= self.startup_settle_ticks

    def tick(self) -> int:
        return self._tick

    def step(self) -> int:
        """Advance one brain tick and return the new tick index."""
        self._tick += 1
        return self._tick

    # ---- output gating (uniform for ALL motor outputs) ----
    def apply(self, cmd: dict, stimulus_onset_tick: int | None = None) -> dict:
        """Gate a decoded motor command dict through the arming state.

        While NOT armed: outputs are suppressed (a NEUTRAL command is returned) and
        the raw decoded command is recorded as a settle-phase diagnostic.
        While armed: the command passes through unchanged.
        """
        if self.armed:
            return cmd
        self.settle_events.append({"tick": self._tick, "cmd": dict(cmd)})
        return {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False,
                "_suppressed": True}

    @staticmethod
    def loom_latency_ticks(stimulus_onset_tick: int, trigger_tick: int | None) -> int | None:
        """Latency from STIMULUS ONSET (not from the settled tick). Settle time is
        excluded from looming latency by construction: the caller passes the onset."""
        if trigger_tick is None:
            return None
        return int(trigger_tick - stimulus_onset_tick)
