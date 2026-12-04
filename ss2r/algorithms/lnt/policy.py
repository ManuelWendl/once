"""Policy step of Leave No Trace: the forward agent's action, the reset agent's action
and whether the reset agent approves the forward action (early abort)."""

from typing import Any, Callable, Tuple

import jax
import jax.numpy as jnp
from brax.training.acme import running_statistics, specs
from jax.flatten_util import ravel_pytree

from ss2r.algorithms.lnt.learner import ResetTrainingState
from ss2r.algorithms.lnt.networks import reset_action
from ss2r.algorithms.mbpo.networks import MBPONetworks
from ss2r.algorithms.once.types import OnceTrainingState
from ss2r.algorithms.sac.networks import SafeSACNetworks

_AGGREGATIONS = {"mean": jnp.mean, "min": jnp.min, "max": jnp.max}


def get_policy_params(
    training_state: OnceTrainingState, reset_state: ResetTrainingState, q_min: float
) -> Any:
    """The forward agent (ONCE's behavior), the reset agent and Q_min. Both agents
    normalize with the statistics of the forward agent."""
    return (
        training_state.normalizer_params,
        training_state.behavior_policy_params,
        reset_state.policy_params,
        reset_state.q_params,
        jnp.asarray(q_min, jnp.float32),
    )


def make_policy_step(
    mbpo_network: MBPONetworks,
    reset_network: SafeSACNetworks,
    observation_size: int,
    aggregation: str,
) -> Tuple[Callable, int]:
    """The policy step, which takes the parameters as one flat vector (as ONCE's), and
    the size of that vector.

    The forward action is approved if the ensemble's Q_reset(s, a), aggregated with
    `aggregation` (min: pessimistic, mean: realistic, max: optimistic, Section 4.4), is
    at least Q_min. The reset action is the deterministic one of DDPG; the actor adds
    the exploration noise.
    """
    aggregate = _AGGREGATIONS[aggregation]
    key = jax.random.PRNGKey(0)
    template = (
        running_statistics.init_state(
            specs.Array((observation_size,), jnp.dtype("float32"))
        ),
        mbpo_network.policy_network.init(key),
        reset_network.policy_network.init(key),
        reset_network.qr_network.init(key),
        jnp.zeros(()),
    )
    flat_template, unravel_fn = ravel_pytree(template)

    @jax.jit
    def policy_step(flat_params, obs, key):
        key, key_sample = jax.random.split(key)
        (
            normalizer_params,
            policy_params,
            reset_policy_params,
            reset_q_params,
            q_min,
        ) = unravel_fn(flat_params)
        logits = mbpo_network.policy_network.apply(
            normalizer_params, policy_params, obs
        )
        forward_action = mbpo_network.parametric_action_distribution.sample(
            logits, key_sample
        )
        reset = reset_action(reset_network, normalizer_params, reset_policy_params, obs)
        q_reset = reset_network.qr_network.apply(
            normalizer_params, reset_q_params, obs, forward_action
        )
        q_reset = aggregate(q_reset, axis=-1)
        abort = q_reset < q_min
        return forward_action, reset, abort, q_reset, key

    return policy_step, flat_template.size
