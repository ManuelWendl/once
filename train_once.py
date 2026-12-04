import functools
import logging
import os
import shutil
import tempfile

import hydra
import jax
from brax.training.agents.sac import checkpoint
from omegaconf import OmegaConf, open_dict

from ss2r import benchmark_suites
from ss2r.algorithms import lnt, once, sac
from ss2r.common.logging import TrainingLogger
from ss2r.common.wandb import get_state_path, get_wandb_checkpoint

_LOG = logging.getLogger(__name__)


def report(logger, offset, prefix, num_steps, metrics):
    metrics = {f"{prefix}{k}": float(v) for k, v in metrics.items()}
    logger.log(metrics, offset + num_steps)


def get_prior_cfg(cfg):
    """The prior is configured as a regular train_brax experiment."""
    return hydra.compose(
        "train_brax",
        overrides=[
            f"+experiment={cfg.prior.experiment}",
            f"training.seed={cfg.training.seed}",
            *cfg.prior.overrides,
        ],
    )


def set_recovery_observation(cfg, prior_cfg):
    """Unless set, what the recovery prior sees, from its experiment: the values of
    the observation (all but the goal lidar for go to goal priors without it), and
    the horizon of a prior that sees the time spent of its episode."""
    agent = cfg.agent
    if (
        agent.get("recovery_observation_indices") is None
        and agent.get("recovery_observation_size") is None
    ):
        indices = benchmark_suites.get_observation_indices(prior_cfg)
        if indices is not None:
            with open_dict(cfg):
                cfg.agent.recovery_observation_indices = indices
    if agent.get("recovery_time_horizon") is None:
        horizon = benchmark_suites.get_time_horizon(prior_cfg)
        if horizon is not None:
            with open_dict(cfg):
                cfg.agent.recovery_time_horizon = horizon


def train_recovery_prior(prior_cfg, logger):
    """Trains the recovery prior in simulation, with domain randomization."""
    train_env_wrap_fn, eval_env_wrap_fn = benchmark_suites.get_wrap_env_fn(prior_cfg)
    train_env, eval_env = benchmark_suites.make(
        prior_cfg, train_env_wrap_fn, eval_env_wrap_fn
    )
    train_fn = sac.get_train_fn(
        prior_cfg,
        restore_checkpoint_path=None,
        checkpoint_path=f"{get_state_path()}/prior",
    )
    _, params, _ = train_fn(
        environment=train_env,
        eval_env=eval_env,
        progress_fn=functools.partial(report, logger, 0, "prior/"),
    )
    upload_prior(logger)
    return params


def merged_checkpoint(path):
    """A checkpoint that orbax can read.

    Orbax writes the arrays to a database of the saving process
    (`ocdbt.process_0`) and merges it into the one at the top level, which it
    reads. Checkpoints without the merged database are read from a copy, with
    the database of the process at the top level.
    """
    process = os.path.join(path, "ocdbt.process_0")
    if os.path.exists(os.path.join(path, "manifest.ocdbt")) or not os.path.isdir(
        process
    ):
        return path
    _LOG.info(f"Checkpoint {path} is not merged, reading a merged copy.")
    copy = os.path.join(tempfile.mkdtemp(), "checkpoint")
    shutil.copytree(path, copy)
    shutil.copy(os.path.join(process, "manifest.ocdbt"), copy)
    shutil.copytree(os.path.join(process, "d"), os.path.join(copy, "d"))
    return copy


def upload_prior(logger):
    """Uploads the last checkpoint of the prior, the one used online, as the
    wandb artifact `checkpoint:<run id>`, as train_brax.py does. Later runs load
    it with prior.wandb_id=<run id>."""
    prior_dir = f"{get_state_path()}/prior"
    steps = (
        [d for d in os.listdir(prior_dir) if d.isdigit()]
        if os.path.isdir(prior_dir)
        else []
    )
    if not steps:
        _LOG.warning("No checkpoint of the recovery prior to upload.")
        return
    # Merged, such that it can be read after the download.
    path = merged_checkpoint(os.path.join(prior_dir, max(steps, key=int)))
    logger.log_artifact(path, "model", "checkpoint")


def get_recovery_prior(cfg, prior_cfg, logger):
    if cfg.prior.checkpoint_path is not None:
        # Relative to the directory the run was started from, not to the
        # directory of the run.
        path = hydra.utils.to_absolute_path(cfg.prior.checkpoint_path)
        return checkpoint.load(merged_checkpoint(path)), 0
    if cfg.prior.wandb_id is not None:
        path = get_wandb_checkpoint(cfg.prior.wandb_id, cfg.wandb.entity)
        return checkpoint.load(merged_checkpoint(path)), 0
    params = train_recovery_prior(prior_cfg, logger)
    return params, prior_cfg.training.num_timesteps


@hydra.main(version_base=None, config_path="ss2r/configs", config_name="train_once")
def main(cfg):
    prior_cfg = get_prior_cfg(cfg)
    set_recovery_observation(cfg, prior_cfg)
    _LOG.info(
        f"Setting up experiment with the following configuration: "
        f"\n{OmegaConf.to_yaml(cfg)}"
    )
    logger = TrainingLogger(cfg)
    with jax.disable_jit(not cfg.jit):
        prior_params, prior_steps = get_recovery_prior(cfg, prior_cfg, logger)
        _LOG.info("Starting online training.")
        # Leave No Trace (+baseline=lnt) is configured as ONCE, with agent.lnt.
        algorithm = lnt if cfg.agent.get("lnt") is not None else once
        train_fn = algorithm.get_train_fn(
            cfg,
            prior_cfg,
            checkpoint_path=get_state_path() if cfg.training.store_checkpoint else None,
            trajectory_path=f"{os.getcwd()}/trajectory"
            if cfg.training.store_trajectory
            else None,
        )
        train_fn(
            prior_params=prior_params,
            progress_fn=functools.partial(report, logger, prior_steps, ""),
        )
    _LOG.info("Done training.")


if __name__ == "__main__":
    main()
