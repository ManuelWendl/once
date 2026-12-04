"""Reset agent of Leave No Trace (Eysenbach et al. 2018): DDPG (Lillicrap et al. 2015)
with an ensemble of critics, learned from the real transitions.

The paper trains its agents with DDPG and does not give its hyperparameters; they are
the ones of DDPG (agent.lnt in configs/baseline/lnt.yaml). The ensemble's critics
have their own initialization and each regresses on its own target, from the same
batches. The policy maximizes their mean.
"""

from typing import Any, Callable, Mapping, Tuple

import flax
import jax
import jax.numpy as jnp
import optax
from brax.training.types import Params, PRNGKey

from ss2r.algorithms.lnt.networks import reset_action
from ss2r.algorithms.once import buffer as ring_buffer
from ss2r.algorithms.once.types import RingBufferState
from ss2r.algorithms.sac.networks import SafeSACNetworks
from ss2r.algorithms.sac.types import Metrics, Transition


@flax.struct.dataclass
class ResetTrainingState:
    policy_params: Params
    policy_optimizer_state: optax.OptState
    target_policy_params: Params
    q_params: Params
    q_optimizer_state: optax.OptState
    target_q_params: Params
    gradient_steps: jnp.ndarray


def make_reset_learner(
    *,
    reset_network: SafeSACNetworks,
    lnt_cfg: Mapping[str, Any],
    reset_reward_fn: Callable[[jax.Array], jax.Array],
):
    """Creates the initialization and the learner step of the reset agent."""
    c = lnt_cfg
    policy_optimizer = optax.adam(c["actor_learning_rate"])
    # L2 weight decay on the weights of the critics, not on their biases, as DDPG.
    q_optimizer = optax.chain(
        optax.add_decayed_weights(
            c["critic_weight_decay"],
            mask=lambda params: jax.tree_util.tree_map(lambda x: x.ndim > 1, params),
        ),
        optax.adam(c["critic_learning_rate"]),
    )
    polyak = lambda target, new: jax.tree_util.tree_map(
        lambda x, y: x * (1 - c["tau"]) + y * c["tau"], target, new
    )
    q_network = reset_network.qr_network

    def init(key: PRNGKey) -> ResetTrainingState:
        key_policy, key_q = jax.random.split(key)
        policy_params = reset_network.policy_network.init(key_policy)
        q_params = q_network.init(key_q)
        return ResetTrainingState(  # type: ignore
            policy_params=policy_params,
            policy_optimizer_state=policy_optimizer.init(policy_params),
            target_policy_params=policy_params,
            q_params=q_params,
            q_optimizer_state=q_optimizer.init(q_params),
            target_q_params=q_params,
            gradient_steps=jnp.zeros(()),
        )

    def critic_loss(
        q_params: Params,
        state: ResetTrainingState,
        normalizer_params: Any,
        transitions: Transition,
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
        """The squared error of every critic to its own target, as for a single
        DDPG critic. The reset reward is the one of the next observation; a
        violation ends the episode (discount 0)."""
        reward = reset_reward_fn(transitions.next_observation)
        next_action = reset_action(
            reset_network,
            normalizer_params,
            state.target_policy_params,
            transitions.next_observation,
        )
        next_q = q_network.apply(
            normalizer_params,
            state.target_q_params,
            transitions.next_observation,
            next_action,
        )
        target = jax.lax.stop_gradient(
            reward[:, None] + c["discounting"] * transitions.discount[:, None] * next_q
        )
        q = q_network.apply(
            normalizer_params, q_params, transitions.observation, transitions.action
        )
        loss = jnp.mean(jnp.sum(jnp.square(q - target), axis=-1))
        return loss, (q.mean(), reward.mean())

    def actor_loss(
        policy_params: Params,
        state: ResetTrainingState,
        normalizer_params: Any,
        obs: jax.Array,
    ) -> jax.Array:
        action = reset_action(reset_network, normalizer_params, policy_params, obs)
        q = q_network.apply(normalizer_params, state.q_params, obs, action)
        return -q.mean()

    def sgd_step(
        state: ResetTrainingState, normalizer_params: Any, transitions: Transition
    ) -> Tuple[ResetTrainingState, Metrics]:
        (loss_q, (q_mean, reward_mean)), q_grads = jax.value_and_grad(
            critic_loss, has_aux=True
        )(state.q_params, state, normalizer_params, transitions)
        q_updates, q_optimizer_state = q_optimizer.update(
            q_grads, state.q_optimizer_state, state.q_params
        )
        q_params = optax.apply_updates(state.q_params, q_updates)
        state = state.replace(  # type: ignore
            q_params=q_params, q_optimizer_state=q_optimizer_state
        )
        loss_policy, policy_grads = jax.value_and_grad(actor_loss)(
            state.policy_params, state, normalizer_params, transitions.observation
        )
        policy_updates, policy_optimizer_state = policy_optimizer.update(
            policy_grads, state.policy_optimizer_state
        )
        policy_params = optax.apply_updates(state.policy_params, policy_updates)
        state = state.replace(  # type: ignore
            policy_params=policy_params,
            policy_optimizer_state=policy_optimizer_state,
            target_q_params=polyak(state.target_q_params, q_params),
            target_policy_params=polyak(state.target_policy_params, policy_params),
            gradient_steps=state.gradient_steps + 1,
        )
        metrics = {
            "reset_critic_loss": loss_q,
            "reset_actor_loss": loss_policy,
            "reset_q": q_mean,
            "reset_reward": reward_mean,
        }
        return state, metrics

    def learner_step(
        state: ResetTrainingState,
        behavior_buffer_state: RingBufferState,
        normalizer_params: Any,
        key: PRNGKey,
    ) -> Tuple[ResetTrainingState, Metrics]:
        """`grad_updates_per_step` updates, on batches of all the real transitions
        (off policy, the forward and reset episodes share their experience)."""
        num_updates = c["grad_updates_per_step"]
        transitions = ring_buffer.sample(
            behavior_buffer_state, key, c["batch_size"] * num_updates
        )
        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (num_updates, -1) + x.shape[1:]), transitions
        )
        state, metrics = jax.lax.scan(
            lambda state, batch: sgd_step(state, normalizer_params, batch),
            state,
            transitions,
        )
        return state, jax.tree_util.tree_map(jnp.mean, metrics)

    return init, learner_step
