"""Actor of Leave No Trace (Eysenbach et al. 2018, Algorithm 1) on the real system.

Forward and reset episodes take turns. A forward episode ends after `episode_steps`
control steps, or earlier by an early abort: the reset agent does not approve the
forward action, which is not executed, and the reset agent takes control. A reset
episode always takes `episode_steps` control steps. If `reset_attempts` reset
episodes in a row end outside of S_reset (reset reward above the threshold), the
system gets a hard reset. A violation of the hard constraint resets the system as for
ONCE. After either reset, a forward episode starts.
"""

import time
from typing import Any, Callable, Mapping, Tuple

import numpy as np

from ss2r.algorithms.lnt.networks import make_reset_networks
from ss2r.algorithms.lnt.policy import make_policy_step
from ss2r.algorithms.lnt.reset_reward import get_reset_reward_fn
from ss2r.algorithms.once.actor import Actor, _new_stats, actor_loop
from ss2r.algorithms.once.networks import make_networks
from ss2r.algorithms.once.shared_params import SharedParams
from ss2r.benchmark_suites.mujoco_cpu import RealEnv


class LNTActor(Actor):
    """ONCE's actor (chunks, statistics, parameters), stepping as Leave No Trace. The
    chunks have the fields of ONCE's: `behavior_action` is the forward action and
    `intervention` whether the reset agent acted."""

    def __init__(
        self,
        env: RealEnv,
        policy_step: Callable,
        chunk_size: int,
        seed: int,
        record_state: bool,
        lnt_cfg: Mapping[str, Any],
        episode_steps: int,
        reset_reward_fn: Callable[[np.ndarray], Any],
    ):
        super().__init__(env, policy_step, chunk_size, seed, record_state)
        self.lnt = lnt_cfg
        self.episode_steps = episode_steps
        self.reset_reward_fn = reset_reward_fn
        self.mode = "forward"
        self.episode_step = 0
        self.failed_resets = 0
        # Exploration of the reset agent, as DDPG: Ornstein-Uhlenbeck noise on its
        # action, restarted with every reset episode.
        self.noise_rng = np.random.default_rng(seed + 1)
        self.noise = np.zeros(env.action_size)

    def warmup(self) -> None:
        self.policy_step(self.params, self.obs, self.key)

    def _count(self, name: str) -> None:
        self.stats[f"counts/{name}"] = self.stats.get(f"counts/{name}", 0.0) + 1.0

    def _add(self, name: str, value: float) -> None:
        self.stats[name] = self.stats.get(name, 0.0) + value

    def _start_reset_episode(self) -> None:
        self.mode = "reset"
        self.episode_step = 0
        self.noise = np.zeros_like(self.noise)
        self._count("reset_episodes")

    def _reset_agent_action(self, action: Any) -> np.ndarray:
        self.noise = self.noise - self.lnt["ou_theta"] * self.noise
        self.noise = self.noise + self.lnt["ou_sigma"] * self.noise_rng.normal(
            size=self.noise.shape
        )
        return np.clip(np.asarray(action) + self.noise, -1.0, 1.0).astype(np.float32)

    def _end_of_episode(self, reset_reward: float) -> bool:
        """Counts a step of the episode, and ends the episode after `episode_steps`.
        Returns whether the system needs a hard reset."""
        self.episode_step += 1
        if self.episode_step < self.episode_steps:
            return False
        if self.mode == "forward":
            self._start_reset_episode()
            return False
        self.mode = "forward"
        self.episode_step = 0
        if reset_reward > self.lnt["reset_set_threshold"]:
            self.failed_resets = 0
            return False
        self._count("failed_resets")
        self.failed_resets += 1
        if self.failed_resets < self.lnt["reset_attempts"]:
            return False
        self._count("hard_resets")
        return True

    def step(self) -> Tuple[dict[str, np.ndarray], dict[str, float]] | None:
        """Takes one step. Returns a chunk of transitions once it is full."""
        start = time.perf_counter()
        forward_action, reset_action, abort, q_reset, self.key = self.policy_step(
            self.params, self.obs, self.key
        )
        if self.mode == "forward" and bool(abort):
            # Early abort: the forward action is not executed.
            self._count("early_aborts")
            self._start_reset_episode()
        if self.mode == "forward":
            action, intervention = np.asarray(forward_action), 0.0
        else:
            action, intervention = self._reset_agent_action(reset_action), 1.0
        i = self.index
        if self.record_state:
            self.chunk["q_r"][i] = float(q_reset)
            for name, value in self.env.get_state().items():  # type: ignore
                self.chunk[f"state_{name}"][i] = value
        next_obs, reward, terminated, info = self.env.step(action)
        self.chunk["observation"][i] = self.obs
        self.chunk["action"][i] = action
        self.chunk["reward"][i] = reward
        self.chunk["discount"][i] = 0.0 if terminated else 1.0
        self.chunk["next_observation"][i] = next_obs
        self.chunk["behavior_action"][i] = np.asarray(forward_action)
        self.chunk["intervention"][i] = intervention
        self.chunk["recovery_dwell"][i] = self.recovery_dwell
        in_recovery = info["in_recovery_set"] and not terminated
        self.recovery_dwell = self.recovery_dwell + 1 if in_recovery else 0
        reset_reward = float(self.reset_reward_fn(next_obs))
        stats = self.stats
        stats["steps"] += 1
        stats["task_reward"] += reward
        stats["intervention"] += intervention
        stats["q_r"] += float(q_reset)
        stats["in_recovery_set"] += float(info["in_recovery_set"])
        self._add("reset_reward", reset_reward)
        self._add("forward_steps", 1.0 - intervention)
        self._add("forward_task_reward", (1.0 - intervention) * reward)
        if "cost" in info:
            self._add("cost", float(info["cost"]))
        for name, value in info.get("maxima", {}).items():
            stats[f"maxima/{name}"] = max(stats.get(f"maxima/{name}", value), value)
        for name, value in info.get("counts", {}).items():
            self._add(f"counts/{name}", value)
        paused = info.get("paused_s", 0.0)
        if "out_of_arena" in info:
            self._add("out_of_arena", float(info["out_of_arena"]))
        hard_reset = not terminated and self._end_of_episode(reset_reward)
        if terminated or hard_reset:
            if terminated:
                # The hard constraint was violated, the system has to be reset.
                stats["violations"] += 1
            # A new forward episode, from the initial state.
            self.mode = "forward"
            self.episode_step = 0
            self.failed_resets = 0
            reset_start = time.perf_counter()
            next_obs = self.env.reset()
            paused += time.perf_counter() - reset_start
        self.obs = next_obs
        self.index += 1
        step_time = time.perf_counter() - start - paused
        stats["step_time"] += step_time
        stats["max_step_time"] = max(stats["max_step_time"], step_time)
        if self.index < self.chunk_size:
            return None
        out = self.chunk, self.stats
        self.chunk = self._new_chunk()
        self.stats = _new_stats()
        self.index = 0
        return out


def make_actor_policy(
    env: RealEnv, agent_cfg: Mapping[str, Any], prior_agent_cfg: Mapping[str, Any]
) -> Tuple[Callable, int]:
    """The policy step of Leave No Trace and the size of its flat parameters."""
    mbpo_network, _, normalize_fn = make_networks(
        agent_cfg, prior_agent_cfg, env.observation_size, env.action_size
    )
    lnt_cfg = agent_cfg["lnt"]
    reset_network = make_reset_networks(
        lnt_cfg, env.observation_size, env.action_size, normalize_fn
    )
    return make_policy_step(
        mbpo_network, reset_network, env.observation_size, lnt_cfg["aggregation"]
    )


def make_actor(
    env: RealEnv,
    policy_step: Callable,
    agent_cfg: Mapping[str, Any],
    environment_cfg: Mapping[str, Any],
    action_repeat: int,
    seed: int,
    record_state: bool = False,
) -> LNTActor:
    lnt_cfg = agent_cfg["lnt"]
    # The episode length is in environment steps, as num_timesteps.
    episode_steps = max(lnt_cfg["episode_length"] // action_repeat, 1)
    return LNTActor(
        env,
        policy_step,
        agent_cfg["chunk_size"],
        seed,
        record_state,
        lnt_cfg,
        episode_steps,
        get_reset_reward_fn(environment_cfg),
    )


def run_actor(
    environment_cfg: Mapping[str, Any],
    agent_cfg: Mapping[str, Any],
    prior_agent_cfg: Mapping[str, Any],
    action_repeat: int,
    seed: int,
    shared_params_name: str,
    transitions_queue,
    stop_event,
    record_state: bool = False,
) -> None:
    """Entry point of the actor process, as ONCE's `run_actor`."""
    from ss2r.benchmark_suites import mujoco_cpu

    env = mujoco_cpu.make(environment_cfg, action_repeat, seed)
    policy_step, num_params = make_actor_policy(env, agent_cfg, prior_agent_cfg)
    actor = make_actor(
        env, policy_step, agent_cfg, environment_cfg, action_repeat, seed, record_state
    )
    shared_params = SharedParams(num_params, shared_params_name)
    try:
        actor_loop(
            env,
            policy_step,
            agent_cfg,
            seed,
            shared_params,
            transitions_queue,
            stop_event.is_set,
            record_state,
            actor=actor,
        )
    finally:
        transitions_queue.cancel_join_thread()
        shared_params.close()
