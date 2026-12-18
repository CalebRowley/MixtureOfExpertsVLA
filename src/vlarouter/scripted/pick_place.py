from dataclasses import dataclass

import numpy as np

OPEN, CLOSE = -1.0, 1.0


@dataclass
class PickPlaceParams:
    obj: str = "tomato_sauce_1"
    target: str = "basket_1"
    approach_height: float = 0.10
    grasp_offset: float = 0.02
    lift_height: float = 0.20
    release_height: float = 0.12
    gain: float = 10.0
    tol: float = 0.01
    grasp_steps: int = 15
    release_steps: int = 15
    noise: float = 0.01
    action_noise: float = 0.0
    perturb_prob: float = 0.0
    perturb_steps: int = 6
    perturb_scale: float = 0.7


class ScriptedPickPlace:
    def __init__(self, env, params: PickPlaceParams, rng: np.random.Generator):
        self.env = env
        self.p = params
        self.rng = rng
        self.route = "scripted"

    @property
    def _inner(self):
        return self.env.sim.env

    def _body_pos(self, name: str) -> np.ndarray:
        inner = self._inner
        return inner.sim.data.body_xpos[inner.obj_body_id[name]].copy()

    def _eef_pos(self) -> np.ndarray:
        inner = self._inner
        return inner.sim.data.site_xpos[inner.robots[0].eef_site_id].copy()

    def reset(self, instruction: str, first_obs: dict) -> None:
        p = self.p
        obj = self._body_pos(p.obj)
        tgt = self._body_pos(p.target)
        n = lambda: self.rng.normal(0, p.noise, 3) * np.array([1, 1, 0.5])
        grasp = obj + np.array([0, 0, p.grasp_offset]) + n() * 0.5
        above_obj = grasp + np.array([0, 0, p.approach_height]) + n()
        lifted = grasp + np.array([0, 0, p.lift_height]) + n()
        above_tgt = np.array([tgt[0], tgt[1], lifted[2]]) + n()
        release = np.array([tgt[0], tgt[1], tgt[2] + p.release_height]) + n()
        self.plan = [
            ("move", above_obj, OPEN),
            ("move", grasp, OPEN),
            ("hold", p.grasp_steps, CLOSE),
            ("move", lifted, CLOSE),
            ("move", above_tgt, CLOSE),
            ("move", release, CLOSE),
            ("hold", p.release_steps, OPEN),
            ("move", release + np.array([0, 0, 0.1]), OPEN),
        ]
        self.stage = 0
        self.counter = 0
        self.perturb_left = 0
        self.perturb_dir = np.zeros(3)

    def select_action(self, obs: dict) -> np.ndarray:
        action = np.zeros(7, dtype=np.float32)
        if self.stage >= len(self.plan):
            action[6] = OPEN
            return action
        kind, arg, grip = self.plan[self.stage]
        action[6] = grip
        if kind == "hold":
            self.counter += 1
            if self.counter >= arg:
                self.stage, self.counter = self.stage + 1, 0
            return action
        err = arg - self._eef_pos()
        action[:3] = np.clip(self.p.gain * err, -1, 1)
        self.counter += 1
        if np.linalg.norm(err) < self.p.tol or self.counter > 120:
            self.stage, self.counter = self.stage + 1, 0
        return action

    def perturb(self, action: np.ndarray) -> np.ndarray:
        p = self.p
        out = action.copy()
        out[:3] += self.rng.normal(0, p.action_noise, 3)
        moving = self.stage < len(self.plan) and self.plan[self.stage][0] == "move"
        if self.perturb_left == 0 and moving and self.rng.random() < p.perturb_prob:
            d = self.rng.normal(0, 1, 3)
            self.perturb_dir = p.perturb_scale * d / np.linalg.norm(d)
            self.perturb_left = p.perturb_steps
        if self.perturb_left > 0:
            out[:3] = self.perturb_dir
            self.perturb_left -= 1
        out[:3] = np.clip(out[:3], -1, 1)
        return out
