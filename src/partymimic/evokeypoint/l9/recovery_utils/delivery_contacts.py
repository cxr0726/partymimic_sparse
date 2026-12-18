"""200 Hz delivery contact audit for both the live branch and its strict replay."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np

CONTACT_N = 0.05


@dataclass
class _Load:
    first_tick: float | None = None
    peak_N: float = 0.0
    impulse_Ns: float = 0.0
    seconds: float = 0.0
    longest_s: float = 0.0
    _run_s: float = 0.0

    def add(self, tick, normal, dt):
        if normal <= CONTACT_N:
            self._run_s = 0.0
            return
        if self.first_tick is None:
            self.first_tick = tick
        self.peak_N = max(self.peak_N, normal)
        self.impulse_Ns += normal * dt
        self.seconds += dt
        self._run_s += dt
        self.longest_s = max(self.longest_s, self._run_s)


class DeliveryContacts:
    """Observe from M4 until the last control tick, including the student's suffix.

    Only loads from the same MuJoCo substep constitute a held-fruit strike.
    A free fruit falling into the basket must not trigger another repair.
    """

    def __init__(self):
        self.event = None
        self._basket = None
        self.max_drift = self.max_rise = 0.0
        self.off_table_s = 0.0
        self.first_open = None
        self.loads = {
            k: _Load()
            for k in ("right_hand", "held_apple", "reclosed", "opening", "free")
        }

    def clone(self):
        result = copy(self)
        result.loads = {k: copy(v) for k, v in self.loads.items()}
        return result

    def observe(self, scene, step, t, right):
        dt = scene.model.opt.timestep
        c = scene.contacts()
        basket = scene.data.body("basket").xpos
        if self._basket is None:
            self._basket = basket.copy()
        delta = basket - self._basket
        self.max_drift = max(self.max_drift, float(np.hypot(*delta[:2])))
        self.max_rise = max(self.max_rise, float(delta[2]))
        if c["basket_table"] <= CONTACT_N:
            self.off_table_s += dt

        tick = t + step * dt * 50
        if right < 0.5 and self.first_open is None:
            self.first_open = t
        if c["apple_right"] <= CONTACT_N:
            phase = "free"
        elif self.first_open is None:
            phase = "held_apple"
        else:
            phase = "opening" if right < 0.5 else "reclosed"
        for key, load in self.loads.items():
            value = (
                c["basket_right"]
                if key == "right_hand"
                else (c["apple_basket"] if key == phase else 0.0)
            )
            load.add(tick, value, dt)
            if (
                self.event is None
                and key in ("right_hand", "held_apple", "reclosed")
                and value > CONTACT_N
            ):
                from .monitor import Event

                self.event = Event(t, "delivery", key + "_basket_contact")

    def summary(self):
        return {
            "ok": self.event is None,
            "event": None if self.event is None else vars(self.event),
            "first_open": self.first_open,
            "max_basket_drift_m": self.max_drift,
            "max_basket_rise_m": self.max_rise,
            "basket_unloaded_s": self.off_table_s,
            **{
                k: {f: v for f, v in vars(load).items() if not f.startswith("_")}
                for k, load in self.loads.items()
            },
        }
