"""PPO for Drone-Nav-Depth-v0: PLAN.md Phase 3's Option B, end-to-end PPO from depth with a privileged critic.

The actor is drone_nav.policies.actor_critic_depth.ActorCriticDepth's depth CNN + MLP (the feed-forward DAgger
student's network) on the "policy" observation: 18 goal/motion inputs and the 48 x 64 depth image. The critic is an
MLP on the env's "teacher" observation (lidar ring and nearest obstacles), which exists only in training. Option A,
DAgger distillation from the privileged teacher, is scripts/distill.py.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg

import drone_nav.policies.actor_critic_depth  # noqa: F401  (registers ActorCriticDepth with RSL-RL's runner)
from drone_nav.tasks.obstacles.agents.rsl_rl_ppo_cfg import DroneNavObstaclesPPORunnerCfg


@configclass
class DroneNavDepthPPORunnerCfg(DroneNavObstaclesPPORunnerCfg):
    experiment_name = "drone_nav_depth_ppo"
    max_iterations = 3000  # from pixels, so give it twice the teacher's 1500
    obs_groups = {"policy": ["policy"], "critic": ["teacher"]}
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCriticDepth",
        init_noise_std=1.0,
        actor_obs_normalization=True,  # the 18 goal/motion inputs only; the depth image is already in [0, 1]
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
    )
