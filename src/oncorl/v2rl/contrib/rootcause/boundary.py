"""Corrective experiments C1 and C2 (docs/root_cause_specification.md §2). Research only; simulated patients.

C1 ``BoundaryPolicy``: for a trained arm, request the largest dose on a 0.5 mg/m2 grid that the arm's own learned
feasibility test accepts (P-hat + max of the twin cost critics <= B); if none is feasible, the request with the lowest
predicted DSN (a hold included). The tumour critic and the actor are not used.

C2 ``BoundaryLearner`` + ``train``: LXn without actor and tumour critics. P-hat and twin cost critics are trained as in
LXn; the cost target uses the boundary action at the next state under the target critics; behaviour = boundary action
+ N(0, 0.15) in action units. The training loop mirrors the screening/lexmarl loop step for step (training sampler,
noise mixture, warm-up, replay, P-hat pre-fit, 2 updates per step, selection every 250 episodes on validation 0-24
with snapshots, patient-level selection rule).
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn

from oncorl.v2rl.config import load_experiment
from oncorl.v2rl.policies import Policy

BASE = "configs/v2rl/pilot.yaml"
OUT = Path("results/studies/root_cause/corrections")
DAYS_PER_WEEK = 7.0
GRID_ACT = torch.tensor(np.r_[-1.0, np.arange(5.0, 100.0 + 1e-9, 0.5) / 50.0 - 1.0], dtype=torch.float32)
GRID_TGT = torch.tensor(np.r_[-1.0, np.arange(10.0, 100.0 + 1e-9, 5.0) / 50.0 - 1.0], dtype=torch.float32)


def boundary_actions(o: torch.Tensor, dhat_fn, budget_w: float, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor,
                                                                                             torch.Tensor]:
    """(action, feasible flag, predicted weeks) per row: the largest grid action with dhat <= budget, else argmin."""
    n, g = o.shape[0], grid.shape[0]
    oo = o.repeat_interleave(g, 0)
    aa = grid.repeat(n).unsqueeze(-1)
    d = dhat_fn(oo, aa).view(n, g)
    ok = d <= budget_w
    any_ok = ok.any(1)
    idx_max = torch.where(ok, torch.arange(g).expand(n, g), torch.full((n, g), -1)).max(1).values
    idx_min = d.argmin(1)
    idx = torch.where(any_ok, idx_max, idx_min)
    return grid[idx], any_ok, d.gather(1, idx.view(-1, 1)).squeeze(1)


def dhat_fn_for(kind: str, lr):
    if kind == "anc_first":
        def f(o, a):
            x = torch.cat([o, a], -1)
            return lr.phat_weeks(o) + torch.max(lr.qx1(x), lr.qx2(x)).squeeze(-1)
        return f, lr.budget_w
    return (lambda o, a: lr.d_hat(o, a)), lr.budget_w


class BoundaryPolicy(Policy):
    status = "diagnostic (C1 boundary actor)"

    def __init__(self, dhat_fn, budget_w: float, name: str, max_dose: float = 100.0):
        self.dhat_fn, self.budget_w, self.name, self.max_dose = dhat_fn, budget_w, name, max_dose
        self.records: list[dict] = []

    def reset(self) -> None:
        self.records = []

    @torch.no_grad()
    def act(self, env):
        o = torch.as_tensor(env.observation("base"), dtype=torch.float32).unsqueeze(0)
        a, ok, d = boundary_actions(o, self.dhat_fn, self.budget_w, GRID_ACT)
        req = float(np.clip(50.0 * (float(a[0]) + 1.0), 0.0, self.max_dose))
        self.records.append({"bd_feasible": float(ok[0]), "bd_pred_dsn": DAYS_PER_WEEK * float(d[0])})
        return req, None, {}


# ------------------------------------------------------------------------------------------------ C1 evaluation
C1_ARMS = {"LXn": ("anc_first", "results/studies/lexmarl_k10/runs/lex_noise_k10", "lex_noise_k10",
                   "results/studies/lexmarl_k10/eval_parts/lex_noise"),
           "SAC": ("screening", "results/studies/sac_full_scale/runs/s1_lex_sac_stage3", "s1_lex_sac_stage3",
                   "results/studies/sac_full_scale/eval/s1_lex_sac_stage3"),
           "MASAC": ("screening", "results/studies/sac_full_scale/runs/s3_lex_masac_stage3", "s3_lex_masac_stage3",
                     "results/studies/sac_full_scale/eval/s3_lex_masac_stage3")}


def _c1_task(task):
    lab, seed, noise = task
    import oncorl.v2rl.contrib.screening  # noqa: F401
    from oncorl.v2rl.contrib.screening.evaluate import load_learner
    from oncorl.v2rl.env import DosingEnv
    from oncorl.v2rl.evaluation.plan import historical_patient_set
    from oncorl.v2rl.rollout import run_episode

    torch.set_num_threads(1)
    kind, runs, group, _ = C1_ARMS[lab]
    rd = f"{runs}/seed_{seed}"
    ck = f"ep_{json.load(open(rd + '/selection_choice.json'))['pls_episode']:04d}"
    lr = load_learner(kind, rd, ck)
    fn, bw = dhat_fn_for(kind, lr)
    pol = BoundaryPolicy(fn, bw, f"{group}~boundary/seed_{seed}")
    exp = load_experiment(BASE)
    env = DosingEnv(exp.env, exp.reward)
    rows = []
    for key in historical_patient_set("confirm", exp).keys(exp, noise):
        out, _ = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
        feas = float(np.mean([r["bd_feasible"] for r in pol.records]))
        out.update(policy=pol.name, group=f"{group}~boundary", source="confirm", seed=seed, ckpt=ck, kind="boundary",
                   share_feasible=feas)
        rows.append(out)
    return rows


def run_c1(workers=6, out: Path = OUT) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    f = out / "c1_boundary_episodes.csv"
    if f.exists():
        return pd.read_csv(f)
    tasks = [(lab, s, nz) for lab in C1_ARMS for s in range(5) for nz in ("medium", "clean")]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_c1_task, tasks, chunksize=1)
    df = pd.DataFrame([r for rs in res for r in rs])
    df.to_csv(f, index=False)
    return df


def _learned_rows(lab: str) -> pd.DataFrame:
    kind, runs, group, ev = C1_ARMS[lab]
    files = [Path(ev) / "episodes.csv"] if (Path(ev) / "episodes.csv").exists() else \
        sorted(Path(ev).glob("seed_*/episodes.csv"))
    e = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
    return e[(e.group == group) & (e.source == "confirm")]


def c1_stats(bd: pd.DataFrame) -> pd.DataFrame:
    import warnings

    from oncorl.v2rl.stats import Panel, StudyDesign, arm_table, bootstrap, contrast_table

    comp = pd.read_csv("results/v2rl/structured_critic/online/eval/episodes.csv")
    rules = comp[(comp.source == "confirm") & comp.group.str.startswith("tuned_titrate")]
    out = []
    for lab in C1_ARMS:
        learned = _learned_rows(lab)
        b = bd[bd.group == f"{C1_ARMS[lab][2]}~boundary"]
        for noise in ("medium", "clean"):
            x = pd.concat([learned[learned.noise == noise].assign(group="arm_L"),
                           b[b.noise == noise].assign(group="arm_B"), rules[rules.noise == noise]], ignore_index=True)
            x["viol"] = (x.dsn_days > 10).astype(float)
            de = StudyDesign(name="rootcause_c1", arms={"L": "arm_L", "B": "arm_B"}, families={"L": "F", "B": "F"},
                             contrasts=[("B", "L"), ("B", "D"), ("L", "D")])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = Panel(x, de)
                bt = bootstrap(p, 2000)
                ct = contrast_table(p, 2000, boot=bt)
                at = arm_table(p, 2000, boot=bt)
                xv = x.copy()
                xv["tumour_control"] = xv["viol"]
                cv = contrast_table(Panel(xv, de), 2000)
            ct = ct[ct.metric.isin(["adj", "tc", "dsn"])]
            cv = cv[cv.metric == "tc"].assign(metric="viol_share")
            t = pd.concat([ct, cv]).assign(arm=lab, noise=noise)
            for a in ("L", "B"):
                r = at[at.arm == a].iloc[0]
                t[f"{a}_tc"], t[f"{a}_dsn"], t[f"{a}_adj"] = r.tc, r.dsn, r.adj
            out.append(t)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------ C2 learner
class BoundaryLearner:
    """P-hat and twin cost critics (LXn architecture and hyper-parameters); the policy is the boundary rule."""

    multi = False
    on_policy = False

    def __init__(self, seed: int, obs_dim: int = 27, hidden=(256, 256), lr: float = 3e-4, tau: float = 0.005,
                 noise: float = 0.15, budget_days: float = 10.0, policy_delay: int = 2, grad_clip: float = 10.0):
        from oncorl.v2rl.contrib.anc_first.learner import _Critic, mlp

        self.seed, self.obs_dim, self.tau, self.noise = seed, obs_dim, tau, noise
        self.budget_w, self.policy_delay, self.grad_clip = budget_days / DAYS_PER_WEEK, policy_delay, grad_clip
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.qx1 = _Critic(obs_dim + 1, hidden)
            self.qx2 = _Critic(obs_dim + 1, hidden)
            self.phat = mlp(obs_dim, 1, (64, 64))
        self.qx1_t = copy.deepcopy(self.qx1).requires_grad_(False)
        self.qx2_t = copy.deepcopy(self.qx2).requires_grad_(False)
        self.o1 = torch.optim.Adam(self.qx1.parameters(), lr=lr)
        self.o2 = torch.optim.Adam(self.qx2.parameters(), lr=lr)
        self.op = torch.optim.Adam(self.phat.parameters(), lr=lr)
        self.np_rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(17,)))
        self.phat_rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(23,)))
        self.updates = 0
        self.actor_updates = 0

    def phat_weeks(self, o):
        return Fnn.softplus(self.phat(o)).squeeze(-1)

    def dhat(self, o, a, target=False):
        x = torch.cat([o, a], -1)
        q1, q2 = (self.qx1_t, self.qx2_t) if target else (self.qx1, self.qx2)
        return self.phat_weeks(o) + torch.max(q1(x), q2(x)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, explore: bool, ceiling_override=None) -> np.ndarray:
        o = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1))
        a, _, _ = boundary_actions(o, self.dhat, self.budget_w, GRID_ACT)
        u = float(a[0])
        if explore:
            u += float(self.np_rng.normal(0.0, self.noise))
        return np.array([np.clip(u, -1.0, 1.0)], dtype=np.float32)

    def random_action(self) -> np.ndarray:
        return self.np_rng.uniform(-1.0, 1.0, size=1).astype(np.float32)

    def request_mg(self, a) -> float:
        return float(np.clip(50.0 * (float(a[0]) + 1.0), 0.0, 100.0))

    def pretrain_phat(self, buffer, steps: int = 1000, batch: int = 256) -> dict:
        v = buffer.view()
        n = len(v["obs"])
        for _ in range(steps):
            idx = self.phat_rng.integers(0, n, size=min(batch, n))
            loss = Fnn.mse_loss(self.phat_weeks(torch.as_tensor(v["obs"][idx])), torch.as_tensor(v["past"][idx, 0]))
            self.op.zero_grad(set_to_none=True)
            loss.backward()
            self.op.step()
        return {}

    def update(self, batch: dict) -> dict:
        T = {k: torch.as_tensor(v) for k, v in batch.items()}
        cont = T["discount"] * (1.0 - T["done"])
        with torch.no_grad():
            na, _, _ = boundary_actions(T["next_obs"], lambda o, a: self.dhat(o, a, target=True), self.budget_w,
                                        GRID_TGT)
            xn = torch.cat([T["next_obs"], na.unsqueeze(-1)], -1)
            y = T["cost"] + cont * torch.max(self.qx1_t(xn), self.qx2_t(xn))
        x = torch.cat([T["obs"], T["a_exec"]], -1)
        info = {}
        for i, (c, o) in enumerate(((self.qx1, self.o1), (self.qx2, self.o2)), 1):
            loss = Fnn.mse_loss(c(x), y)
            o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(c.parameters(), self.grad_clip)
            o.step()
            info[f"qx{i}_loss"] = float(loss)
        p = self.phat_weeks(T["obs"])
        pl = Fnn.mse_loss(p, T["past"].squeeze(-1))
        self.op.zero_grad(set_to_none=True)
        pl.backward()
        self.op.step()
        info["phat_mae_days"] = float(DAYS_PER_WEEK * (p.detach() - T["past"].squeeze(-1)).abs().mean())
        self.updates += 1
        if self.updates % self.policy_delay == 0:
            for net, tgt in ((self.qx1, self.qx1_t), (self.qx2, self.qx2_t)):
                with torch.no_grad():
                    for pp, tp in zip(net.parameters(), tgt.parameters()):
                        tp.mul_(1 - self.tau).add_(self.tau * pp)
        return info

    def state_dict(self) -> dict:
        names = ("qx1", "qx2", "phat", "qx1_t", "qx2_t", "o1", "o2", "op")
        return {n: getattr(self, n).state_dict() for n in names} | {
            "seed": self.seed, "updates": self.updates, "np_rng": repr(self.np_rng.bit_generator.state),
            "phat_rng": repr(self.phat_rng.bit_generator.state)}

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path) -> BoundaryLearner:
        st = torch.load(path, map_location="cpu", weights_only=False)
        lr = cls(st["seed"])
        for n in ("qx1", "qx2", "phat", "qx1_t", "qx2_t", "o1", "o2", "op"):
            getattr(lr, n).load_state_dict(st[n])
        lr.updates = st["updates"]
        return lr


class BPIPolicy(Policy):
    status = "diagnostic (C2)"

    def __init__(self, lr: BoundaryLearner, name: str):
        self.lr, self.name = lr, name

    def reset(self) -> None:
        pass

    def act(self, env):
        return self.lr.request_mg(self.lr.act(env.observation("base"), explore=False)), None, {}


def train(seed: int, run_dir: str | Path, episodes: int = 1000, log=print) -> dict:
    """The screening/lexmarl loop with the boundary learner (warm-up 100, noise mixture, 2 updates per step,
    selection every 250 episodes on validation 0-24 under the mixture assignment, snapshots)."""
    from oncorl.seeding import configure_torch
    from oncorl.v2rl.contrib.anc_first.replay import Replay
    from oncorl.v2rl.contrib.anc_first.train import violation_increment
    from oncorl.v2rl.contrib.lexmarl.selection import selection_keys_for, selection_metrics, training_level, with_level
    from oncorl.v2rl.data import TrainSampler
    from oncorl.v2rl.env import CONFIG_INDEX, DosingEnv
    from oncorl.v2rl.rollout import run_episode

    run_dir = Path(run_dir)
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    exp = load_experiment(BASE)
    configure_torch(1, deterministic=True)
    levels = ("clean", "low", "medium", "high")
    lr = BoundaryLearner(seed)
    buffer = Replay(27, 200000, seed)
    sampler = TrainSampler(exp, seed)
    env = DosingEnv(exp.env, exp.reward, layout="base")
    t0 = time.time()
    rows, sel_rows = [], []
    phat_done = False
    for ep in range(episodes):
        learning = ep >= exp.train.warmup_episodes
        if learning and not phat_done:
            lr.pretrain_phat(buffer)
            phat_done = True
        key = with_level(sampler.sample(ep), training_level(seed, ep, levels))
        obs, _ = env.reset(key.draw, key.anc_set, key.noise(exp.noise.master_seed))
        done, past, steps, upd = False, 0.0, 0, []
        while not done:
            a = lr.act(obs, explore=True) if learning else lr.random_action()
            req = lr.request_mg(a)
            nxt, comps, done, info = env.step(req)
            a_exec = 2.0 * req / exp.env.max_dose - 1.0
            viol = violation_increment(past, comps["cost"], 10.0 / DAYS_PER_WEEK)
            buffer.add(obs, float(a[0]), a_exec, info["dose"], comps["tumour"], comps["cost"], viol, past,
                       comps["discount"], done, CONFIG_INDEX[key.anc_set], nxt)
            past += comps["cost"]
            obs = nxt
            steps += 1
            if learning and len(buffer) >= 256:
                for _ in range(exp.train.updates_per_step):
                    upd.append(lr.update(buffer.sample(256)))
        out = env.outcome(exp.reward.kappa_days)
        rows.append({"episode": ep, "noise_level": key.noise_level, "tumour_control": out["tumour_control"],
                     "dsn_days": out["dsn_days"], "cum_dose": out["cum_dose"], "env_steps": steps,
                     "critic_updates": lr.updates,
                     "phat_mae_days": float(np.mean([u["phat_mae_days"] for u in upd])) if upd else np.nan,
                     "elapsed_s": time.time() - t0})
        if (ep + 1) % exp.train.eval_every_episodes == 0 or ep + 1 == episodes:
            pol = BPIPolicy(lr, "selection")
            keys = selection_keys_for(exp, "mixture", levels)
            sr = pd.DataFrame([run_episode(env, pol, k, exp.noise.master_seed, exp.reward.kappa_days)[0] for k in keys])
            m = selection_metrics(sr, 10.0)
            m.update(episode=ep, sel_feasible=float(m["sel_dsn"] <= 10.0),
                     sel_score=m["sel_tumour_control"] if m["sel_dsn"] <= 10.0 else -1e3 - (m["sel_dsn"] - 10.0))
            sel_rows.append(m)
            lr.save(run_dir / "snapshots" / f"ep_{ep:04d}.pt")
            log(f"[BPI s{seed} ep {ep + 1}] sel TC {m['sel_tumour_control']:.3f} DSN {m['sel_dsn']:.2f} "
                f"viol {m['sel_viol_share']:.2f} holds {m['sel_req_hold_share']:.2f} ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(run_dir / "episodes.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(run_dir / "selection.csv", index=False)
    lr.save(run_dir / "last.pt")
    summ = {"seed": seed, "episodes": episodes, "transitions": int(sum(r["env_steps"] for r in rows)),
            "critic_updates": lr.updates, "wall_s": time.time() - t0}
    (run_dir / "train_summary.json").write_text(json.dumps(summ, indent=2))
    return summ


def select(run_dir: Path) -> dict:
    from oncorl.v2rl.contrib.lexmarl.selection import write_choice

    rule = json.loads(Path("results/studies/sac_full_scale/selection/rule_k10_selection_mixture.json").read_text())
    tab = pd.read_csv(Path(run_dir) / "selection.csv")
    return write_choice(run_dir, tab, rule["sel_cum_dose"], 10.0, {"train_noise": "mixture", "stage": "rootcause C2"})


def control_select(seed: int, out: Path) -> dict:
    """LXn seed restricted to its checkpoints at episodes 249-999 (same patient-level rule)."""
    from oncorl.v2rl.contrib.lexmarl.selection import pls_choice

    rule = json.loads(Path("results/studies/sac_full_scale/selection/rule_k10_selection_mixture.json").read_text())
    tab = pd.read_csv(f"results/studies/lexmarl_k10/runs/lex_noise_k10/seed_{seed}/selection.csv")
    tab = tab[tab.episode <= 999]
    ep, _, reason = pls_choice(tab, rule["sel_cum_dose"])
    rec = {"seed": seed, "pls_episode": ep, "reason": reason}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"control_lxn_seed_{seed}.json").write_text(json.dumps(rec, indent=2))
    return rec


def _c2_eval_task(task):
    arm, seed, noise, ck = task
    import oncorl.v2rl.contrib.screening  # noqa: F401
    from oncorl.v2rl.contrib.screening.evaluate import build_policy
    from oncorl.v2rl.env import DosingEnv
    from oncorl.v2rl.evaluation.plan import historical_patient_set
    from oncorl.v2rl.rollout import run_episode

    torch.set_num_threads(1)
    exp = load_experiment(BASE)
    if arm == "BPI":
        lr = BoundaryLearner.load(OUT / "c2" / f"seed_{seed}" / "snapshots" / f"{ck}.pt")
        pol = BPIPolicy(lr, f"BPI/seed_{seed}")
    else:
        pol = build_policy({"kind": "anc_first", "run": f"results/studies/lexmarl_k10/runs/lex_noise_k10/seed_{seed}",
                            "ckpt": ck, "name": f"LXn<=999/seed_{seed}", "group": "LXn<=999"})
        pol.record = False
    env = DosingEnv(exp.env, exp.reward)
    rows = []
    for key in historical_patient_set("confirm", exp).keys(exp, noise):
        out, _ = run_episode(env, pol, key, exp.noise.master_seed, exp.reward.kappa_days)
        out.update(policy=pol.name, group=arm if arm == "BPI" else "LXn<=999", source="confirm", seed=seed, ckpt=ck)
        rows.append(out)
    return rows


def _train_task(seed):
    torch.set_num_threads(1)
    rd = OUT / "c2" / f"seed_{seed}"
    if (rd / "train_summary.json").exists():
        return json.loads((rd / "train_summary.json").read_text())
    return train(seed, rd, 1000, log=lambda m: print(m, flush=True))


def run_c2(seeds=(0, 1, 2), workers=3) -> pd.DataFrame:
    with mp.get_context("spawn").Pool(min(workers, len(seeds))) as pool:
        pool.map(_train_task, list(seeds))
    tasks = []
    for s in seeds:
        ch = select(OUT / "c2" / f"seed_{s}")
        ctl = control_select(s, OUT / "c2")
        for nz in ("medium", "clean"):
            tasks.append(("BPI", s, nz, f"ep_{ch['pls_episode']:04d}"))
            tasks.append(("LXn", s, nz, f"ep_{ctl['pls_episode']:04d}"))
    with mp.get_context("spawn").Pool(6) as pool:
        res = pool.map(_c2_eval_task, tasks, chunksize=1)
    df = pd.DataFrame([r for rs in res for r in rs])
    df.to_csv(OUT / "c2_episodes.csv", index=False)
    return df


def c2_stats(ep: pd.DataFrame) -> pd.DataFrame:
    import warnings

    from oncorl.v2rl.stats import Panel, StudyDesign, arm_table, bootstrap, contrast_table

    comp = pd.read_csv("results/v2rl/structured_critic/online/eval/episodes.csv")
    rules = comp[(comp.source == "confirm") & comp.group.str.startswith("tuned_titrate")]
    out = []
    for noise in ("medium", "clean"):
        x = pd.concat([ep[(ep.noise == noise) & (ep.group == "BPI")].assign(group="arm_BPI"),
                       ep[(ep.noise == noise) & (ep.group == "LXn<=999")].assign(group="arm_LXn"),
                       rules[rules.noise == noise]], ignore_index=True)
        x["viol"] = (x.dsn_days > 10).astype(float)
        de = StudyDesign(name="rootcause_c2", arms={"BPI": "arm_BPI", "LXn": "arm_LXn"},
                         families={"BPI": "BPI", "LXn": "LXn"},
                         contrasts=[("BPI", "LXn"), ("BPI", "D"), ("LXn", "D")])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = Panel(x, de)
            bt = bootstrap(p, 2000)
            ct = contrast_table(p, 2000, boot=bt)
            at = arm_table(p, 2000, boot=bt)
            xv = x.copy()
            xv["tumour_control"] = xv["viol"]
            cv = contrast_table(Panel(xv, de), 2000)
        t = pd.concat([ct[ct.metric.isin(["adj", "tc", "dsn"])], cv[cv.metric == "tc"].assign(metric="viol_share")])
        t["noise"] = noise
        for a in ("BPI", "LXn"):
            r = at[at.arm == a].iloc[0]
            t[f"{a}_tc"], t[f"{a}_dsn"], t[f"{a}_adj"] = r.tc, r.dsn, r.adj
        out.append(t)
    return pd.concat(out, ignore_index=True)


def per_seed(ep: pd.DataFrame) -> pd.DataFrame:
    from oncorl.v2rl.stats.frontier import polyline

    comp = pd.read_csv("results/v2rl/structured_critic/online/eval/episodes.csv")
    rows = []
    for (g, nz, s), x in ep.groupby(["group", "noise", "seed"]):
        r = comp[(comp.source == "confirm") & (comp.noise == nz) & comp.group.str.startswith("tuned_titrate")]
        pts = [(float(v.tumour_control.mean()), float(v.dsn_days.mean())) for _, v in r.groupby("group")]
        tc, dsn = float(x.tumour_control.mean()), float(x.dsn_days.mean())
        rows.append({"group": g, "noise": nz, "seed": s, "tc": tc, "dsn": dsn, "adj": tc - polyline(dsn, pts)[0],
                     "viol_share": float((x.dsn_days > 10).mean()), "cum_dose": float(x.cum_dose.mean())})
    return pd.DataFrame(rows)


def mean_dose_tolerant(ep: pd.DataFrame) -> float:
    return math.nan if ep.empty else float(ep.cum_dose.mean())
