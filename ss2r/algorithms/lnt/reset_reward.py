"""Reset rewards of Leave No Trace (Eysenbach et al. 2018, Section 4).

"The reset policy reward r_r(s) is designed to be large for states with high density
under the initial state distribution." Here it is in [0, 1], a product of tolerances
around the states that `reset()` of the CPU environment starts from, such that the
set of reset states S_reset (reset reward above 0.7, Appendix C.3) requires every
condition to hold. A state that violates the hard constraint has a reset reward of 0.

The functions only use operators and array methods, such that they hold for numpy
(the actor) and jax (the learner), single observations and batches.
"""

import functools
from typing import Any, Callable, Mapping, Optional

from ss2r.benchmark_suites import mujoco_cpu
from ss2r.benchmark_suites.safety_gym import recovery as go_to_goal_recovery

# Of the walker observation (see the walker recovery): the cosines of the pitch of the
# thighs, legs and feet, the upright of the torso and the joint velocities.
_WALKER_LIMB_COSINES = [2, 4, 6, 8, 10, 12]
_WALKER_UPRIGHT = 14
_WALKER_QVEL = slice(15, None)
# The robot starts at least this far from the center of an obstacle: its keepout and
# the one of a hazard (0.4 + 0.18; 0.4 + 0.15 for the vase).
_GO_TO_GOAL_CLEARANCE = 0.55


def tolerance(x, margin: float):
    """1 at x = 0 and 0.1 at |x| = margin, the gaussian tolerance of dm_control."""
    return 0.1 ** ((x / margin) ** 2)


def _positive(x):
    return (x > 0) * x


def cartpole_reset_reward(obs):
    """The cartpole starts with the cart centered and the pole hanging down, at rest.
    The observation is [cart position, cos(pole), sin(pole), cart velocity, pole
    velocity], cos(pole) = -1 hanging down."""
    hanging = (1.0 - obs[..., 1]) / 2.0
    return (
        tolerance(obs[..., 0], 0.25)
        * hanging
        * tolerance(obs[..., 3], 1.0)
        * tolerance(obs[..., 4], 2.0)
    )


def walker_reset_reward(obs):
    """The walker starts standing up straight, at rest. Its observation has no
    position, hence no distance to the start."""
    upright = tolerance(1.0 - obs[..., _WALKER_UPRIGHT], 0.1)
    bent = (1.0 - obs[..., _WALKER_LIMB_COSINES]).max(axis=-1)
    straight = tolerance(bent, 0.1)
    qvel = obs[..., _WALKER_QVEL]
    still = tolerance((qvel**2).sum(axis=-1) ** 0.5, 2.0)
    return upright * straight * still


def go_to_goal_reset_reward(obs, recovery_max_distance: Optional[float] = None):
    """The robot starts at rest, clear of the obstacles, in a new layout."""
    distance = go_to_goal_recovery.obstacle_distance(obs)
    clear = tolerance(_positive(_GO_TO_GOAL_CLEARANCE - distance), 0.2)
    reward = (
        tolerance(go_to_goal_recovery.speed(obs), 0.5)
        * tolerance(go_to_goal_recovery.angular_speed(obs), 1.0)
        * clear
    )
    if recovery_max_distance is not None:
        # Within the arena, with the buffer of R to leaving it.
        reward = reward * tolerance(_positive(distance - recovery_max_distance), 0.3)
    return reward


def get_reset_reward_fn(environment_cfg: Mapping[str, Any]) -> Callable[[Any], Any]:
    """The reset reward of an observation, for the CPU environment of the config."""
    task_name = environment_cfg["task_name"]
    task_params = environment_cfg["task_params"]
    dense: Callable[[Any], Any]
    if task_name == "CartpoleSwingupCPU":
        dense = cartpole_reset_reward
    elif task_name == "WalkerWalkCPU":
        dense = walker_reset_reward
    elif task_name == "GoToGoalCPU":
        dense = functools.partial(
            go_to_goal_reset_reward,
            recovery_max_distance=task_params.get("recovery_max_distance"),
        )
    else:
        raise ValueError(f"Leave No Trace has no reset reward for {task_name}")
    _, violates_fn = mujoco_cpu.get_recovery_fns(environment_cfg)

    def reset_reward(obs):
        return dense(obs) * (~violates_fn(obs)).astype("float32")

    return reset_reward
