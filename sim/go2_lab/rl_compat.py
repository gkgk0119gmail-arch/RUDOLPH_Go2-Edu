"""RSL-RL runner creation across Isaac Lab versions (desktop Isaac Lab 3.0 / isaaclab_rl with create_rsl_rl_runner;
the lab 5090's older isaaclab_rl without it)."""


def make_runner(venv, agent, log_dir=None):
    try:
        from isaaclab_rl.rsl_rl import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
    except ImportError:
        import importlib.metadata

        from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
        from rsl_rl.runners import OnPolicyRunner

        agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
        return OnPolicyRunner(venv, agent.to_dict(), log_dir=log_dir, device=agent.device)
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    return create_rsl_rl_runner(venv, agent, log_dir=log_dir) if log_dir else create_rsl_rl_runner(venv, agent)
