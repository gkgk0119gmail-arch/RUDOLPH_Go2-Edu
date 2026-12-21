"""3DOG Isaac Lab tasks: Go2 gait, posture and crouch walking."""

import gymnasium as gym

_TASKS = {
    "Go2-Factory-Walk": ("Go2FactoryWalkEnvCfg", "Go2FactoryWalkPPORunnerCfg"),
    "Go2-Factory-Walk-Play": ("Go2FactoryWalkEnvCfg_PLAY", "Go2FactoryWalkPPORunnerCfg"),
    "Go2-Posture-Walk": ("posture:Go2PostureWalkEnvCfg", "posture:Go2PostureWalkPPORunnerCfg"),
    "Go2-Posture-Walk-Play": ("posture:Go2PostureWalkEnvCfg_PLAY", "posture:Go2PostureWalkPPORunnerCfg"),
    "Go2-Crouch-Walk": ("crouch:Go2CrouchWalkEnvCfg", "crouch:Go2CrouchWalkPPORunnerCfg"),
    "Go2-Crouch-Robust": ("crouch:Go2CrouchRobustEnvCfg", "crouch:Go2CrouchWalkPPORunnerCfg"),
    "Go2-Crouch-Delay": ("crouch:Go2CrouchDelayEnvCfg", "crouch:Go2CrouchWalkPPORunnerCfg"),
    "Go2-Crouch-Step": ("crouch:Go2CrouchStepEnvCfg", "crouch:Go2CrouchWalkPPORunnerCfg"),
    "Go2-Crouch-Gait": ("crouch:Go2CrouchGaitEnvCfg", "crouch:Go2CrouchWalkPPORunnerCfg"),
    "Go2-HiPAN-Low": ("hipan_low:HipanLowEnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-FT": ("hipan_low:HipanLowFTEnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-Gait": ("hipan_low:HipanLowGaitEnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V3": ("hipan_low:HipanLowV3EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V4": ("hipan_low:HipanLowV4EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V5": ("hipan_low:HipanLowV5EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V6": ("hipan_low:HipanLowV6EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V7": ("hipan_low:HipanLowV7EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V8": ("hipan_low:HipanLowV8EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V8b": ("hipan_low:HipanLowV8bEnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V8d": ("hipan_low:HipanLowV8dEnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V9": ("hipan_low:HipanLowV9EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V10": ("hipan_low:HipanLowV10EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V11": ("hipan_low:HipanLowV11EnvCfg", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Low-V12": ("hipan_low:HipanLowV11EnvCfg", "hipan_low:HipanLowSymPPORunnerCfg"),  # v11 + mirror loss
    "Go2-HiPAN-Low-V13": ("hipan_low:HipanLowV13EnvCfg", "hipan_low:HipanLowSymPPORunnerCfg"),
    "Go2-HiPAN-Low-V14": ("hipan_low:HipanLowV14EnvCfg", "hipan_low:HipanLowSymPPORunnerCfg"),  # stairs head-on
    "Go2-HiPAN-Low-V15": ("hipan_low:HipanLowV15EnvCfg", "hipan_low:HipanLowSymPPORunnerCfg"),  # v14 + turning back
    "Go2-HiPAN-Low-Play": ("hipan_low:HipanLowEnvCfg_PLAY", "hipan_low:HipanLowPPORunnerCfg"),
    "Go2-HiPAN-Nav": ("hipan_nav:HipanNavEnvCfg", "hipan_nav:HipanNavPPORunnerCfg"),
    "Go2-HiPAN-Nav-Depth": ("hipan_nav:HipanNavEnvCfg_DEPTH", "hipan_nav:HipanNavPPORunnerCfg"),
    "Go2-Crouch-Walk-Play": ("crouch:Go2CrouchWalkEnvCfg_PLAY", "crouch:Go2CrouchWalkPPORunnerCfg"),
}

for _task_id, (_env_cfg, _agent_cfg) in _TASKS.items():
    gym.register(
        id=_task_id,
        entry_point="go2_lab.hipan_low:HipanEnv" if _env_cfg.startswith("hipan_low") else "isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{_env_cfg}" if ":" in _env_cfg else f"{__name__}.locomotion:{_env_cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.{_agent_cfg}" if ":" in _agent_cfg else f"{__name__}.locomotion:{_agent_cfg}",
            "default_agent": "rsl_rl",
        },
    )
