"""Leave No Trace (Eysenbach et al. 2018, Learning to Reset for Safe and Autonomous
Reinforcement Learning) on the real system, as a baseline of ONCE.

The forward agent is ONCE's learner, unchanged and as plain MBPO (+baseline=mbpo): it
never imagines an abort. Its recovery pipeline runs on the prior as in the plain MBPO
runs, but the prior never acts. The reset agent (DDPG, `lnt.learner`) learns from the
same real transitions with the reset reward, and decides the early aborts. The actor
(`lnt.actor`) runs the forward and reset episodes of Algorithm 1.
"""

import os
import shutil
import time
from typing import Any, Callable, Mapping, Optional, Tuple

import jax
import numpy as np
from absl import logging
from brax.training.agents.sac import checkpoint
from ml_collections import config_dict

from ss2r.algorithms.lnt import actor as lnt_actor
from ss2r.algorithms.lnt.learner import make_reset_learner
from ss2r.algorithms.lnt.networks import make_reset_networks
from ss2r.algorithms.lnt.policy import get_policy_params, make_policy_step
from ss2r.algorithms.lnt.reset_reward import get_reset_reward_fn
from ss2r.algorithms.once.actor import flatten_params
from ss2r.algorithms.once.learner import make_learner
from ss2r.algorithms.once.networks import make_networks
from ss2r.algorithms.once.train import _AsyncActor, _to_transition, task_metrics
from ss2r.algorithms.once.trajectory import TrajectoryWriter
from ss2r.algorithms.sac.types import Metrics
from ss2r.benchmark_suites import mujoco_cpu


class _SyncActor:
    """Runs the actor in the learner's process, for debugging and tests."""

    paused = False

    def __init__(
        self,
        environment_cfg,
        agent_cfg,
        prior_agent_cfg,
        action_repeat,
        seed,
        record_state=False,
    ):
        env = mujoco_cpu.make(environment_cfg, action_repeat, seed)
        policy_step, _ = lnt_actor.make_actor_policy(env, agent_cfg, prior_agent_cfg)
        self._actor = lnt_actor.make_actor(
            env,
            policy_step,
            agent_cfg,
            environment_cfg,
            action_repeat,
            seed,
            record_state,
        )

    def publish(self, params: Any) -> None:
        self._actor.set_params(flatten_params(params))

    def get(self, block: bool) -> list:
        del block
        while True:
            out = self._actor.step()
            if out is not None:
                return [out]

    def close(self) -> None:
        pass


def train(
    *,
    environment_cfg: Mapping[str, Any],
    agent_cfg: Mapping[str, Any],
    prior_agent_cfg: Mapping[str, Any],
    prior_params: Tuple[Any, ...],
    num_timesteps: int,
    action_repeat: int = 1,
    seed: int = 0,
    log_every: int = 1000,
    progress_fn: Callable[[int, Metrics], None] = lambda *args: None,
    checkpoint_logdir: Optional[str] = None,
    trajectory_logdir: Optional[str] = None,
    checkpoint_every: Optional[int] = None,
):
    """Trains online, as ONCE's `train`. `num_timesteps`, `log_every` and
    `lnt.episode_length` are in environment steps."""
    c = agent_cfg
    lnt_cfg = c["lnt"]
    if c.get("remote_bind"):
        raise ValueError("Leave No Trace does not support a remote actor.")
    env = mujoco_cpu.make(environment_cfg, action_repeat, seed)
    observation_size, action_size, control_dt = (
        env.observation_size,
        env.action_size,
        env.dt,
    )
    del env
    mbpo_network, recovery_network, normalize_fn = make_networks(
        agent_cfg, prior_agent_cfg, observation_size, action_size
    )
    reset_network = make_reset_networks(
        lnt_cfg, observation_size, action_size, normalize_fn
    )
    recovery_reward_fn, violates_fn = mujoco_cpu.get_recovery_fns(environment_cfg)
    init, insert, learner_step = make_learner(
        mbpo_network=mbpo_network,
        recovery_network=recovery_network,
        normalize_fn=normalize_fn,
        observation_size=observation_size,
        action_size=action_size,
        agent_cfg=agent_cfg,
        recovery_reward_fn=recovery_reward_fn,
        next_observation_fn=mujoco_cpu.get_next_observation_fn(environment_cfg),
        violates_fn=violates_fn,
        action_repeat=action_repeat,
    )
    reset_init, reset_learner_step = make_reset_learner(
        reset_network=reset_network,
        lnt_cfg=lnt_cfg,
        reset_reward_fn=get_reset_reward_fn(environment_cfg),
    )
    insert = jax.jit(insert)
    learner_step = jax.jit(learner_step)
    reset_learner_step = jax.jit(reset_learner_step)
    key, init_key, reset_key = jax.random.split(jax.random.PRNGKey(seed), 3)
    (
        training_state,
        behavior_buffer_state,
        recovery_rollout_state,
        recovery_buffer_state,
    ) = init(init_key, prior_params)
    reset_state = reset_init(reset_key)
    policy_params = lambda: get_policy_params(
        training_state, reset_state, lnt_cfg["q_min"]
    )

    # Compile before the system starts moving. The outputs are discarded.
    t = time.time()
    dummy_chunk = {
        "observation": np.zeros((c["chunk_size"], observation_size), np.float32),
        "action": np.zeros((c["chunk_size"], action_size), np.float32),
        "reward": np.zeros((c["chunk_size"],), np.float32),
        "discount": np.zeros((c["chunk_size"],), np.float32),
        "next_observation": np.zeros((c["chunk_size"], observation_size), np.float32),
        "behavior_action": np.zeros((c["chunk_size"], action_size), np.float32),
        "intervention": np.zeros((c["chunk_size"],), np.float32),
        "recovery_dwell": np.zeros((c["chunk_size"],), np.float32),
    }
    warmup = (training_state, recovery_rollout_state, recovery_buffer_state)
    warmup_buffer_state = behavior_buffer_state
    warmup_reset_state = reset_state
    for _ in range(2):
        warmup_training_state, warmup_buffer_state = insert(
            warmup[0], warmup_buffer_state, _to_transition(dummy_chunk)
        )
        warmup = learner_step(
            warmup_training_state, warmup_buffer_state, warmup[1], warmup[2], key
        )[:3]
        warmup_reset_state, _ = reset_learner_step(
            warmup_reset_state,
            warmup_buffer_state,
            warmup[0].normalizer_params,
            key,
        )
    jax.block_until_ready((warmup, warmup_reset_state))
    del warmup, warmup_training_state, warmup_buffer_state, warmup_reset_state
    logging.info("Compiled the learners in %.1f seconds", time.time() - t)

    trajectory_writer = None
    if trajectory_logdir:
        trajectory_writer = TrajectoryWriter(
            trajectory_logdir,
            {
                "environment": environment_cfg,
                "action_repeat": action_repeat,
                "control_dt": control_dt,
                "seed": seed,
            },
        )
    record_state = trajectory_writer is not None
    actor: _AsyncActor | _SyncActor
    if c["asynchronous"]:
        _, num_params = make_policy_step(
            mbpo_network, reset_network, observation_size, lnt_cfg["aggregation"]
        )
        actor = _AsyncActor(
            environment_cfg,
            agent_cfg,
            prior_agent_cfg,
            action_repeat,
            seed,
            num_params,
            record_state,
            target=lnt_actor.run_actor,
        )
    else:
        actor = _SyncActor(
            environment_cfg,
            agent_cfg,
            prior_agent_cfg,
            action_repeat,
            seed,
            record_state,
        )

    def get_params() -> Tuple[Any, ...]:
        # As ONCE's, with the reset agent in the place of the recovery prior.
        return (
            training_state.normalizer_params,
            training_state.behavior_policy_params,
            None,
            training_state.task_q_params,
            None,
            training_state.alpha_params,
            training_state.normalizer_params,
            reset_state.policy_params,
            reset_state.q_params,
            training_state.model_params,
        )

    # Steps of the checkpoints that are kept, and the next step to keep one at.
    kept_steps: set[int] = set()
    next_kept_step = [checkpoint_every or 0]

    def save(step: int) -> None:
        if not checkpoint_logdir:
            return
        dummy_ckpt_config = config_dict.ConfigDict({"network_factory_kwargs": {}})
        checkpoint.save(checkpoint_logdir, step, get_params(), dummy_ckpt_config)
        if last_save and last_save != step and last_save not in kept_steps:
            shutil.rmtree(
                os.path.join(checkpoint_logdir, f"{last_save:012d}"),
                ignore_errors=True,
            )
        if checkpoint_every and step >= next_kept_step[0]:
            kept_steps.add(step)
            next_kept_step[0] = (step // checkpoint_every + 1) * checkpoint_every

    env_steps = 0
    last_save = 0
    control_steps = 0
    learner_steps = 0
    violations = 0.0
    costs = 0.0
    out_of_arena = 0.0
    counts: dict[str, float] = {}
    best: dict[str, float] = {}
    next_log = log_every
    window: dict[str, float] = {}
    window_learner_steps = 0
    window_start = time.time()
    learner_metrics: Metrics = {}
    start_time = time.time()
    metrics: Metrics = {}
    try:
        actor.publish(policy_params())
        while env_steps < num_timesteps:
            waiting = control_steps < c["min_replay_size"] or actor.paused
            for chunk, stats in actor.get(block=waiting or not c["asynchronous"]):
                training_state, behavior_buffer_state = insert(
                    training_state, behavior_buffer_state, _to_transition(chunk)
                )
                if trajectory_writer:
                    trajectory_writer.add(chunk)
                control_steps += c["chunk_size"]
                env_steps += c["chunk_size"] * action_repeat
                violations += stats["violations"]
                costs += stats.get("cost", 0.0)
                out_of_arena += stats.get("out_of_arena", 0.0)
                for name, value in stats.items():
                    if name.startswith("counts/"):
                        counts[name] = counts.get(name, 0.0) + value
                    if name.startswith("maxima/"):
                        best[name] = max(best.get(name, value), value)
                    if name == "max_step_time" or name.startswith("maxima/"):
                        window[name] = max(window.get(name, 0.0), value)
                    else:
                        window[name] = window.get(name, 0.0) + value
            if control_steps >= c["min_replay_size"] and not actor.paused:
                key, step_key, reset_step_key = jax.random.split(key, 3)
                (
                    training_state,
                    recovery_rollout_state,
                    recovery_buffer_state,
                    forward_metrics,
                ) = learner_step(
                    training_state,
                    behavior_buffer_state,
                    recovery_rollout_state,
                    recovery_buffer_state,
                    step_key,
                )
                reset_state, reset_metrics = reset_learner_step(
                    reset_state,
                    behavior_buffer_state,
                    training_state.normalizer_params,
                    reset_step_key,
                )
                learner_metrics = {**forward_metrics, **reset_metrics}
                learner_steps += 1
                window_learner_steps += 1
                if learner_steps % c["publish_every"] == 0:
                    actor.publish(policy_params())
                else:
                    jax.block_until_ready(reset_state.gradient_steps)
            if env_steps >= next_log and window.get("steps", 0.0) > 0:
                next_log = (env_steps // log_every + 1) * log_every
                steps = window["steps"]
                elapsed = time.time() - window_start
                elapsed = max(elapsed - window.get("counts/paused_s", 0.0), 1e-6)
                forward_steps = window.get("forward_steps", 0.0)
                metrics = {
                    f"training/{name}": float(value)
                    for name, value in jax.device_get(learner_metrics).items()
                }
                metrics |= {
                    "online/task_reward": window["task_reward"] / steps,
                    # The share of the steps with the reset agent in control.
                    "online/intervention": window["intervention"] / steps,
                    # The aggregated Q_reset of the forward actions.
                    "online/q_r": window["q_r"] / steps,
                    "online/in_recovery_set": window["in_recovery_set"] / steps,
                    "online/violations": violations,
                    "online/reset_reward": window["reset_reward"] / steps,
                    "online/forward_share": forward_steps / steps,
                    "online/forward_task_reward": window["forward_task_reward"]
                    / max(forward_steps, 1.0),
                    "online/step_time": window["step_time"] / steps,
                    "online/max_step_time": window["max_step_time"],
                    "online/overruns": window["overruns"],
                    "online/control_frequency": steps / elapsed,
                    "online/realtime_factor": steps * control_dt / elapsed,
                    "learner/steps_per_second": window_learner_steps / elapsed,
                    "learner/update_to_data": window_learner_steps
                    * c["critic_grad_updates_per_step"]
                    / steps,
                    "learner/steps": learner_steps,
                    "training/walltime": time.time() - start_time,
                }
                if "cost" in window:
                    metrics["online/costs"] = costs
                # The counts of the run: early_aborts, reset_episodes, failed_resets
                # and hard_resets, and the ones of the environment.
                metrics |= task_metrics(window, counts, best)
                if "out_of_arena" in window:
                    metrics["online/out_of_arena"] = out_of_arena
                logging.info(metrics)
                progress_fn(env_steps, metrics)
                save(env_steps)
                last_save = env_steps
                if trajectory_writer:
                    trajectory_writer.flush(env_steps)
                window = {}
                window_learner_steps = 0
                window_start = time.time()
    finally:
        actor.close()
        if trajectory_writer:
            trajectory_writer.flush(env_steps)
    if last_save != env_steps:
        save(env_steps)
    logging.info("total steps: %s", env_steps)
    return get_params(), metrics
