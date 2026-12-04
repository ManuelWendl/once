from typing import Any, Mapping

import jax
import jax.nn as jnn

from ss2r.algorithms.sac import networks as sac_networks


def make_reset_networks(
    lnt_cfg: Mapping[str, Any],
    observation_size: int,
    action_size: int,
    normalize_fn: Any,
) -> sac_networks.SafeSACNetworks:
    """The reset agent of Leave No Trace: the actor and critic of the paper (400 and
    300 units, tanh) and an ensemble of critics, each with its own initialization.

    The paper's critic adds the action after its first layer, this one takes it with
    the observation. The reset agent sees the whole observation, normalized as the
    forward agent's (`normalize_fn`, with its statistics).
    """
    return sac_networks.make_sac_networks(
        observation_size=observation_size,
        action_size=action_size,
        preprocess_observations_fn=normalize_fn,
        policy_hidden_layer_sizes=lnt_cfg["hidden_layer_sizes"],
        value_hidden_layer_sizes=lnt_cfg["hidden_layer_sizes"],
        activation=getattr(jnn, lnt_cfg["activation"]),
        use_bro=False,
        n_critics=lnt_cfg["ensemble_size"],
        n_heads=1,
        safe=False,
    )


def reset_action(
    reset_network: sac_networks.SafeSACNetworks,
    normalizer_params: Any,
    policy_params: Any,
    obs: jax.Array,
) -> jax.Array:
    """The deterministic action of the reset agent (DDPG): the tanh of the mean of the
    policy head."""
    logits = reset_network.policy_network.apply(normalizer_params, policy_params, obs)
    return reset_network.parametric_action_distribution.mode(logits)
