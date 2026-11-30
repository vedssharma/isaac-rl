"""Option B's actor-critic (drone_nav.policies.actor_critic_depth) inside RSL-RL's real PPO, on CPU."""

import pytest
import torch

pytest.importorskip("rsl_rl")
from rsl_rl.algorithms import PPO  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from drone_nav.policies.actor_critic_depth import ActorCriticDepth  # noqa: E402

P, H, W, TEACHER = 18, 48, 64, 100
GROUPS = {"policy": ["policy"], "critic": ["teacher"]}


def fake_obs(n: int, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    policy = torch.cat([torch.randn(n, P, generator=g) * 3 + 1, torch.rand(n, H * W, generator=g)], dim=-1)
    return TensorDict({"policy": policy, "teacher": torch.randn(n, TEACHER, generator=g)}, batch_size=[n])


def make(n: int = 8) -> ActorCriticDepth:
    torch.manual_seed(0)
    return ActorCriticDepth(fake_obs(n), GROUPS, 4, init_noise_std=1.0, activation="elu")


def test_shapes_and_the_critic_reads_the_privileged_group():
    ac, obs = make(), fake_obs(8)
    assert ac.act(obs).shape == (8, 4)
    assert ac.act_inference(obs).shape == (8, 4)
    assert ac.evaluate(obs).shape == (8, 1)
    assert ac.critic[0].in_features == TEACHER  # the critic is an MLP on the teacher observation
    changed = obs.clone()
    changed["teacher"] = changed["teacher"] + 1.0
    assert torch.equal(ac.act_inference(obs), ac.act_inference(changed))  # the actor never sees it


def test_normalization_touches_the_motion_inputs_only():
    ac, obs = make(), fake_obs(64)
    ac.update_normalization(obs)
    assert ac.actor.normalizer.count.item() == 64
    assert torch.allclose(ac.actor.normalizer.mean, obs["policy"][:, :P].mean(0), atol=1e-5)
    assert ac.critic_obs_normalizer.count.item() == 64  # RSL-RL's EmpiricalNormalization on the critic input
    assert isinstance(ac.actor_obs_normalizer, torch.nn.Identity)  # pixels are not rescaled


def test_registered_where_the_runner_resolves_class_names():
    import rsl_rl.runners.on_policy_runner as on_policy_runner

    assert eval("ActorCriticDepth", vars(on_policy_runner)) is ActorCriticDepth


def test_wrong_observation_size_is_refused():
    obs = fake_obs(4)
    obs["policy"] = obs["policy"][:, :-1]
    with pytest.raises(ValueError, match="depth actor expects"):
        ActorCriticDepth(obs, GROUPS, 4, init_noise_std=1.0)


def test_ppo_updates_both_the_cnn_and_the_critic():
    n, steps = 16, 8
    ac = make(n)
    alg = PPO(ac, num_learning_epochs=2, num_mini_batches=2, learning_rate=1e-3, device="cpu")
    alg.init_storage("rl", n, steps, fake_obs(n), [4])
    cnn0 = ac.actor.cnn[0].weight.detach().clone()
    critic0 = ac.critic[0].weight.detach().clone()
    obs = fake_obs(n, 1)
    for t in range(steps):
        actions = alg.act(obs)
        assert actions.shape == (n, 4)
        obs = fake_obs(n, t + 2)
        rewards = -actions.pow(2).sum(-1)  # any reward that depends on the actions
        dones = torch.zeros(n, dtype=torch.long)
        alg.process_env_step(obs, rewards, dones, {})
    alg.compute_returns(obs)
    losses = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values() if v is not None)
    assert not torch.equal(cnn0, ac.actor.cnn[0].weight)
    assert not torch.equal(critic0, ac.critic[0].weight)
    # The checkpoint round-trips, normalizer statistics included.
    other = make(n)
    other.load_state_dict(ac.state_dict())
    assert torch.equal(other.act_inference(obs), ac.act_inference(obs))
