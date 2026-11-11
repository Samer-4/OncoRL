"""Actor and critic forward passes."""

from __future__ import annotations

import torch

from oncorl.agents.networks import Actor, Critic


def test_actor_output_shape_and_tanh_bounds():
    actor = Actor(obs_dim=3, act_dim=1, hidden_sizes=(64, 64))
    out = actor(torch.randn(128, 3) * 100.0)  # large inputs must still map into [-1, 1]
    assert out.shape == (128, 1)
    assert torch.all(out <= 1.0) and torch.all(out >= -1.0)
    assert out.requires_grad


def test_critic_output_shape():
    critic = Critic(obs_dim=3, act_dim=1, hidden_sizes=(64, 64))
    q = critic(torch.randn(32, 3), torch.rand(32, 1) * 2 - 1)
    assert q.shape == (32, 1)


def test_critics_are_independent_networks():
    torch.manual_seed(0)
    c1, c2 = Critic(3, 1, (16,)), Critic(3, 1, (16,))
    ids1 = {id(p) for p in c1.parameters()}
    assert ids1.isdisjoint({id(p) for p in c2.parameters()})
    assert not torch.equal(c1.net[0].weight, c2.net[0].weight)  # independently initialised


def test_hidden_layer_structure():
    actor = Actor(3, 1, (256, 256))
    linear = [m for m in actor.net if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linear] == [(3, 256), (256, 256), (256, 1)]
