"""PLAN.md Phase 3's Option B: end-to-end PPO from depth, with an asymmetric (privileged) critic.

RSL-RL 3.1.2's ActorCritic only builds MLPs. ActorCriticDepth keeps everything PPO uses (the Gaussian action
distribution, the critic, normalization, act/evaluate/act_inference) and swaps the actor for the Phase 3 depth
student's network (drone_nav.policies.depth_student.DepthStudent: a CNN on the 48 x 64 depth image, a running
normalizer on the 18 goal/motion inputs only, and an MLP). The same network as the feed-forward DAgger student, so
Option A and Option B compare the training method, not the architecture.

The critic reads the "critic" observation set, which the depth task's runner config maps to the env's "teacher"
group: the privileged lidar ring and nearest obstacles. The critic is only needed in training, so the deployed
policy still sees depth alone.

Importing this module registers the class where RSL-RL's OnPolicyRunner looks policy classes up by name (it calls
eval() on policy.class_name in its own module), so `class_name="ActorCriticDepth"` works in a runner config.
"""

from __future__ import annotations

from typing import Any

import torch
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

from drone_nav.policies.depth_student import DepthStudent


class ActorCriticDepth(ActorCritic):
    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = True,
        critic_obs_normalization: bool = True,
        actor_hidden_dims: tuple[int, ...] | list[int] = (256, 256, 128),
        critic_hidden_dims: tuple[int, ...] | list[int] = (256, 256, 128),
        proprio_dim: int = 18,
        image_hw: tuple[int, int] | list[int] = (48, 64),
        latent_dim: int = 64,
        channels: tuple[int, ...] | list[int] = (32, 64, 64, 128),
        **kwargs: dict[str, Any],
    ) -> None:
        # The parent builds the critic, its normalizer and the action noise. Its MLP actor and whole-observation
        # normalizer are replaced below: the normalizer would rescale every depth pixel by its own statistics.
        super().__init__(
            obs,
            obs_groups,
            num_actions,
            actor_obs_normalization=False,
            critic_obs_normalization=critic_obs_normalization,
            actor_hidden_dims=list(actor_hidden_dims),
            critic_hidden_dims=list(critic_hidden_dims),
            **kwargs,
        )
        if self.state_dependent_std:
            raise ValueError("ActorCriticDepth supports a state-independent action std only")
        self.actor = DepthStudent(
            proprio_dim=proprio_dim,
            image_hw=tuple(image_hw),
            latent_dim=latent_dim,
            hidden_dims=tuple(actor_hidden_dims),
            num_actions=num_actions,
            channels=tuple(channels),
        )
        num_actor_obs = self.get_actor_obs(obs).shape[-1]
        if num_actor_obs != self.actor.obs_dim:
            raise ValueError(f"the actor's observation has {num_actor_obs} inputs; the depth actor expects "
                             f"{self.actor.obs_dim} ({proprio_dim} + {image_hw[0]} x {image_hw[1]})")  # fmt: skip
        # DepthStudent normalizes its 18 goal/motion inputs itself (not the image); the parent's actor normalizer
        # stays an Identity.
        self.actor_obs_normalization = actor_obs_normalization
        print(f"Actor (depth CNN): {self.actor}")

    def update_normalization(self, obs: TensorDict) -> None:
        if self.actor_obs_normalization:
            self.actor.update_normalizer(self.get_actor_obs(obs))
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(self.get_critic_obs(obs))


def register_with_rsl_rl() -> None:
    """Make `class_name="ActorCriticDepth"` resolvable by RSL-RL's OnPolicyRunner (it eval()s the name there)."""
    import rsl_rl.runners.on_policy_runner as on_policy_runner

    on_policy_runner.ActorCriticDepth = ActorCriticDepth  # type: ignore[attr-defined]


register_with_rsl_rl()


__all__ = ["ActorCriticDepth", "register_with_rsl_rl"]

if __name__ == "__main__":  # a quick shape check on CPU
    td = TensorDict({"policy": torch.zeros(2, 18 + 48 * 64), "teacher": torch.zeros(2, 100)}, batch_size=[2])
    ac = ActorCriticDepth(td, {"policy": ["policy"], "critic": ["teacher"]}, 4, init_noise_std=1.0)
    print(ac.act(td).shape, ac.evaluate(td).shape, ac.act_inference(td).shape)
