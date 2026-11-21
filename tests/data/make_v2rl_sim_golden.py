"""Generate tests/data/v2rl_sim_golden.npz BEFORE the engineering-hardening changes (2026-11-15).

Pins the simulator biology as seen through the RL environment: for training patients 0-2 x 4 ANC models x 3 fixed
dose schedules (clean observations), the 6-hourly TRUE ANC series, the true SLD at every scan, and the outcome.
Any change to PK, ANC or tumour equations (or to their integration) changes these arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.data import train_keys
from oncorl.v2rl.env import DosingEnv

SCHEDULES = {"fixed100": lambda k: 100.0, "fixed50": lambda k: 50.0,
             "alt80_hold": lambda k: 80.0 if k % 2 == 0 else 0.0}


def golden() -> dict[str, np.ndarray]:
    exp = load_experiment(Path(__file__).resolve().parents[2] / "configs" / "v2rl" / "pilot.yaml")
    out = {}
    for key in train_keys(exp, 0, 3, "clean"):
        for name, sched in SCHEDULES.items():
            env = DosingEnv(exp.env, exp.reward)
            env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
            done, k = False, 0
            while not done:
                _, _, done, _ = env.step(sched(k))
                k += 1
            o = env.outcome(exp.reward.kappa_days)
            tag = f"{key.draw.patient_id}/{key.anc_set}/{name}"
            out[f"{tag}/anc_true"] = np.asarray(env.anc_true_series, np.float64)
            out[f"{tag}/sld_true_scans"] = np.asarray([tr for _, tr, _ in env.scans], np.float64)
            out[f"{tag}/outcome"] = np.asarray([o["tumour_control"], o["dsn_days"], o["anc_nadir"], o["cum_dose"],
                                                o["n_doses"], o["forced_holds"], o["requested_holds"]], np.float64)
    return out


if __name__ == "__main__":
    path = Path(__file__).with_name("v2rl_sim_golden.npz")
    np.savez_compressed(path, **golden())
    print("wrote", path)
