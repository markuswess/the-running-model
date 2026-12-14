"""Shared model parameters and their sidebar metadata.

All tabs read the same :class:`~ngapp.observable.Observable` values, so a
parameter changed in one model is immediately used by the others.
"""

from __future__ import annotations

from dataclasses import dataclass

from ngapp.observable import Observable


@dataclass(frozen=True)
class ParamSpec:
    """A model parameter and the label shown in the sidebar."""

    key: str
    label: str
    default: float


PARAM_SPECS = (
    ParamSpec("h_start", "H_start (bpm)", 50.0),
    ParamSpec("h_rest", "H_rest (bpm)", 50.0),
    ParamSpec("pace", "pace (min/km)", 4.0),
    ParamSpec("t_end", "T_end (min)", 60.0),
    ParamSpec("tau", "tau (min)", 0.5),
    ParamSpec("beta", "beta (bpm/min)", 0.1),
    ParamSpec("tau_d", "tau_d (min)", 30.0),
    ParamSpec("b_slope", "b_slope (bpm/min per km/h)", 0.1),
    ParamSpec("v0", "v0 (km/h)", 10.0),
    ParamSpec("k_linear", "k_linear (bpm per km/h)", 6.0),
    ParamSpec("k_sat", "k_sat (per km/h)", 0.08),
    ParamSpec("h_max", "H_max (bpm)", 190.0),
    ParamSpec("h_inf", "H_inf (bpm)", 150.0),
)

PARAMS = {spec.key: spec for spec in PARAM_SPECS}


class Parameters:
    """One observable per model parameter, shared by every tab."""

    def __init__(self):
        self.by_key = {
            spec.key: Observable(spec.default, spec.key, converter=float)
            for spec in PARAM_SPECS
        }
        for key, observable in self.by_key.items():
            setattr(self, key, observable)

    def __getitem__(self, key):
        return self.by_key[key]

    def value(self, key):
        return self.by_key[key].value

    def values(self):
        return {key: obs.value for key, obs in self.by_key.items()}
