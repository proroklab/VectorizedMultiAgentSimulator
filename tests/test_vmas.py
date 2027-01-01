#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import vmas
from vmas import make_env
from vmas.examples.use_vmas_env import use_vmas_env
from vmas.simulator.core import Agent, Box, World
from vmas.simulator.dynamics.forward import Forward
from vmas.simulator.dynamics.holonomic import Holonomic
from vmas.simulator.dynamics.holonomic_with_rot import HolonomicWithRotation
from vmas.simulator.joints import Joint
from vmas.simulator.scenario import BaseScenario


def scenario_names():
    scenarios = []
    scenarios_folder = Path(__file__).parent.parent / "vmas" / "scenarios"
    for path in scenarios_folder.glob("**/*.py"):
        if path.is_file() and not path.name.startswith("__"):
            scenarios.append(path.stem)
    return scenarios


def random_nvecs(count, l_min=2, l_max=6, n_min=2, n_max=6, seed=0):
    random.seed(seed)
    return [
        [random.randint(n_min, n_max) for _ in range(random.randint(l_min, l_max))]
        for _ in range(count)
    ]


def test_all_scenarios_included():
    from vmas import debug_scenarios, mpe_scenarios, scenarios

    assert sorted(scenario_names()) == sorted(
        scenarios + mpe_scenarios + debug_scenarios
    )


@pytest.mark.parametrize("scenario", scenario_names())
@pytest.mark.parametrize("continuous_actions", [True, False])
def test_use_vmas_env(
    scenario, continuous_actions, dict_spaces=True, num_envs=10, n_steps=10
):
    render = True
    if sys.platform.startswith("win32"):
        # Windows on github servers has issues with pyglet
        render = False
    use_vmas_env(
        render=render,
        save_render=False,
        visualize_render=False,
        random_action=True,
        device="cpu",
        scenario_name=scenario,
        continuous_actions=continuous_actions,
        num_envs=num_envs,
        n_steps=n_steps,
        dict_spaces=dict_spaces,
    )


@pytest.mark.parametrize("scenario", scenario_names())
def test_multi_discrete_actions(scenario, num_envs=10, n_steps=10):
    env = make_env(
        scenario=scenario,
        num_envs=num_envs,
        seed=0,
        multidiscrete_actions=True,
        continuous_actions=False,
    )
    for _ in range(n_steps):
        env.step(env.get_random_actions())


@pytest.mark.parametrize(
    "dynamics",
    [
        (Forward,),
        (Holonomic,),
        (HolonomicWithRotation,),
        (Forward, Holonomic, HolonomicWithRotation),
    ],
    ids=["forward", "holonomic", "rotation", "heterogeneous"],
)
@pytest.mark.parametrize("clamp_actions", [False, True])
def test_continuous_communication_actions(dynamics, clamp_actions):
    class Scenario(BaseScenario):
        def make_world(self, batch_dim, device, **kwargs):
            world = World(batch_dim, device, dim_c=2)
            for i, dynamics_type in enumerate(dynamics):
                world.add_agent(
                    Agent(
                        name=f"agent_{i}",
                        silent=False,
                        collide=False,
                        dynamics=dynamics_type(),
                    )
                )
            return world

        def reset_world_at(self, env_index=None):
            pass

        def observation(self, agent):
            return agent.state.c

        def reward(self, agent):
            return torch.zeros(self.world.batch_dim, device=self.world.device)

    env = make_env(Scenario(), num_envs=2, device="cpu", clamp_actions=clamp_actions)
    messages = torch.tensor([[0.25, 0.75], [0.75, 0.25]])
    actions = [
        torch.cat(
            (torch.full((2, agent.action_size), -0.5), messages.roll(i, dims=1)),
            dim=-1,
        )
        for i, agent in enumerate(env.agents)
    ]
    env.step(actions)
    for i, agent in enumerate(env.agents):
        assert torch.equal(agent.state.c, messages.roll(i, dims=1))
        assert torch.equal(agent.action.u, torch.full((2, agent.action_size), -0.5))


@pytest.mark.parametrize("scenario", scenario_names())
@pytest.mark.parametrize("multidiscrete_actions", [True, False])
def test_discrete_action_nvec(scenario, multidiscrete_actions, num_envs=10, n_steps=5):
    env = make_env(
        scenario=scenario,
        num_envs=num_envs,
        seed=0,
        multidiscrete_actions=multidiscrete_actions,
        continuous_actions=False,
    )
    if (
        type(env.scenario).process_action
        is not vmas.simulator.scenario.BaseScenario.process_action
    ):
        pytest.skip("Scenario uses a custom process_action method.")

    random.seed(0)
    for agent in env.world.agents:
        agent.discrete_action_nvec = [
            random.randint(2, 6) for _ in range(agent.action_size)
        ]
    env.action_space = env.get_action_space()

    def to_multidiscrete(action, nvec):
        action_multi = []
        for i in range(len(nvec)):
            n = math.prod(nvec[i + 1 :])
            action_multi.append(action // n)
            action = action % n
        return torch.stack(action_multi, dim=-1)

    def full_nvec(agent, world):
        return list(agent.discrete_action_nvec) + (
            [world.dim_c] if not agent.silent and world.dim_c != 0 else []
        )

    for _ in range(n_steps):
        actions = env.get_random_actions()

        # Check that generated actions are in the action space
        for a_batch, s in zip(actions, env.action_space.spaces):
            for a in a_batch:
                assert a.numpy() in s

        env.step(actions)

        if not multidiscrete_actions:
            actions = [
                to_multidiscrete(a.squeeze(-1), full_nvec(agent, env.world))
                for a, agent in zip(actions, env.world.policy_agents)
            ]

        # Check that discrete action to continuous control mapping is correct.
        for i_a, agent in enumerate(env.world.policy_agents):
            for i, n in enumerate(agent.discrete_action_nvec):
                a = actions[i_a][:, i]
                u = agent.action.u[:, i]
                U = agent.action.u_range_tensor[i]
                k = agent.action.u_multiplier_tensor[i]
                for aj, uj in zip(a, u):
                    assert aj in range(
                        n
                    ), f"discrete action {aj} not in [0,{n-1}] (n={n}, U={U}, k={k})"
                    if n % 2 != 0:
                        assert (
                            aj != 0 or uj == 0
                        ), f"discrete action {aj} maps to control {uj} (n={n}), U={U}, k={k})"
                        assert (aj < 1 or aj > n // 2) or torch.isclose(
                            uj / k, (2 * U * (aj - 1)) / (n - 1) - U
                        ), f"discrete action {aj} maps to control {uj} (n={n}, U={U}, k={k})"
                        assert (aj <= n // 2) or torch.isclose(
                            uj / k, 2 * U * (aj / (n - 1)) - U
                        ), f"discrete action {aj} maps to control {uj} (n={n}), U={U}, k={k})"
                    else:
                        assert torch.isclose(
                            uj / k, 2 * U * (aj / (n - 1)) - U
                        ), f"discrete action {aj} maps to control {uj} (n={n}), U={U}, k={k})"


@pytest.mark.parametrize(
    "nvecs", list(zip(random_nvecs(10, seed=0), random_nvecs(10, seed=42)))
)
def test_discrete_action_nvec_discrete_to_multi(
    nvecs, scenario="transport", num_envs=10, n_steps=5
):
    kwargs = {
        "scenario": scenario,
        "num_envs": num_envs,
        "seed": 0,
        "continuous_actions": False,
    }
    env = make_env(**kwargs, multidiscrete_actions=False)
    env_multi = make_env(**kwargs, multidiscrete_actions=True)
    if (
        type(env.scenario).process_action
        is not vmas.simulator.scenario.BaseScenario.process_action
    ):
        pytest.skip("Scenario uses a custom process_action method.")

    def set_nvec(agent, nvec):
        agent.action_size = len(nvec)
        agent.discrete_action_nvec = nvec
        agent.action.action_size = agent.action_size

    random.seed(0)
    for agent, agent_multi, nvec in zip(
        env.world.policy_agents, env_multi.world.policy_agents, nvecs
    ):
        set_nvec(agent, nvec)
        set_nvec(agent_multi, nvec)
    env.action_space = env.get_action_space()
    env_multi.action_space = env.get_action_space()

    def full_nvec(agent, world):
        return list(agent.discrete_action_nvec) + (
            [world.dim_c] if not agent.silent and world.dim_c != 0 else []
        )

    def full_action_size(agent, world):
        return len(full_nvec(agent, world))

    for _ in range(n_steps):
        actions_multi = env_multi.get_random_actions()
        prodss = [
            [
                math.prod(full_nvec(agent, env.world)[i + 1 :])
                for i in range(full_action_size(agent, env.world))
            ]
            for agent in env.world.policy_agents
        ]
        # Compute the expected mapping from multi-discrete to discrete
        actions = [
            (a_multi * torch.tensor(prods)).sum(dim=1)
            for a_multi, prods in zip(actions_multi, prodss)
        ]

        env_multi.step(actions_multi)
        env.step(actions)

        # Check that both discrete and multi-discrete actions result in the
        # same control value
        for agent, agent_multi, action, action_multi in zip(
            env.world.policy_agents,
            env_multi.world.policy_agents,
            actions,
            actions_multi,
        ):
            U = agent.action.u_range_tensor
            k = agent.action.u_multiplier_tensor
            for u, u_multi, a, a_multi in zip(
                agent.action.u, agent_multi.action.u, action, action_multi
            ):
                assert torch.allclose(
                    u, u_multi
                ), f"{u} != {u_multi} (nvec={agent.discrete_action_nvec}, a={a}, a_multi={a_multi}, U={U}, k={k})"


@pytest.mark.parametrize("scenario", scenario_names())
def test_non_dict_spaces_actions(scenario, num_envs=10, n_steps=10):
    env = make_env(
        scenario=scenario,
        num_envs=num_envs,
        seed=0,
        continuous_actions=True,
        dict_spaces=False,
    )
    for _ in range(n_steps):
        env.step(env.get_random_actions())


@pytest.mark.parametrize("scenario", scenario_names())
def test_partial_reset(scenario, num_envs=10, n_steps=10):
    env = make_env(
        scenario=scenario,
        num_envs=num_envs,
        seed=0,
    )
    env_index = 0
    for _ in range(n_steps):
        env.step(env.get_random_actions())
        env.reset_at(env_index)
        env_index += 1
        if env_index >= num_envs:
            env_index = 0


@pytest.mark.parametrize("scenario", scenario_names())
def test_global_reset(scenario, num_envs=10, n_steps=10):
    env = make_env(
        scenario=scenario,
        num_envs=num_envs,
        seed=0,
    )
    for step in range(n_steps):
        env.step(env.get_random_actions())
        if step == n_steps // 2:
            env.reset()


@pytest.mark.parametrize("scenario", vmas.scenarios + vmas.mpe_scenarios)
def test_vmas_differentiable(scenario, n_steps=10, n_envs=10):
    if (
        scenario == "football"
        or scenario == "simple_crypto"
        or scenario == "road_traffic"
    ):
        pytest.skip()
    env = make_env(
        scenario=scenario,
        num_envs=n_envs,
        continuous_actions=True,
        seed=0,
        grad_enabled=True,
    )

    for step in range(n_steps):
        actions = []
        for agent in env.agents:
            action = env.get_random_action(agent)
            action.requires_grad_(True)
            if step == 0:
                first_action = action
            actions.append(action)
        obs, rews, dones, info = env.step(actions)

    loss = obs[-1].mean() + rews[-1].mean()
    grad = torch.autograd.grad(loss, first_action)


def test_seeding():
    env = make_env(scenario="balance", num_envs=2, seed=0)
    env.seed(0)
    random_obs = env.reset()[0][0, 0]
    env.seed(0)
    assert random_obs == env.reset()[0][0, 0]
    env.seed(0)
    torch.manual_seed(1)
    assert random_obs == env.reset()[0][0, 0]

    torch.manual_seed(0)
    random_obs = torch.randn(1)
    torch.manual_seed(0)
    env.seed(1)
    env.reset()
    assert random_obs == torch.randn(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scenario", scenario_names())
def test_cuda(scenario, num_envs=3, n_steps=3):
    env = make_env(scenario=scenario, num_envs=num_envs, seed=0, device="cuda")
    for _ in range(n_steps):
        obs, rews, dones, infos = env.step(env.get_random_actions())
        env.reset_at(0)
    assert all(rew.device.type == "cuda" for rew in rews)
    assert dones.device.type == "cuda"


@pytest.mark.parametrize("scenario", scenario_names())
def test_reward_shape(scenario, num_envs=3):
    env = make_env(scenario=scenario, num_envs=num_envs, seed=0)
    _, rews, _, _ = env.step(env.get_random_actions())
    assert all(rew.shape == (num_envs,) for rew in rews)


def test_step_does_not_change_actions(num_envs=3):
    env = make_env(
        scenario="balance", num_envs=num_envs, seed=0, continuous_actions=False
    )
    actions = env.get_random_actions()
    actions_before = list(actions)
    env.step(actions)
    for action, action_before in zip(actions, actions_before):
        assert action is action_before
        assert action.shape == (num_envs,)


def test_seeding_after_error():
    """The random state outside of vmas is also restored when a step fails."""
    env = make_env(scenario="balance", num_envs=2, seed=0)
    torch.manual_seed(0)
    random_number = torch.randn(1)
    torch.manual_seed(0)
    with pytest.raises(AssertionError, match="out of its range"):
        env.step([torch.full((2, 2), 10.0) for _ in env.agents])
    assert random_number == torch.randn(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1"])
def test_seeding_cuda(device):
    if device == "cuda:1" and torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")

    def get_random_numbers():
        return [
            torch.randn(3, device=f"cuda:{i}").cpu()
            for i in range(torch.cuda.device_count())
        ]

    # vmas does not affect the outside
    torch.manual_seed(0)
    random_numbers = get_random_numbers()
    torch.manual_seed(0)
    env = make_env(scenario="balance", num_envs=2, seed=1, device=device)
    env.step(env.get_random_actions())
    env.reset(seed=2)
    for before, after in zip(random_numbers, get_random_numbers()):
        assert torch.equal(before, after)

    # The outside does not affect vmas
    random_obs = env.reset(seed=3)[0]
    env.seed(3)
    torch.manual_seed(1)
    assert torch.equal(random_obs, env.reset()[0])


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1"])
def test_seeding_only_uses_gpu_of_env(device, monkeypatch):
    """The random state of a GPU is only read and written by the envs that run on it."""
    gpu = {"cpu": None, "cuda": 0, "cuda:1": 1}[device]
    if gpu is not None and torch.cuda.device_count() <= gpu:
        pytest.skip(f"requires {gpu + 1} GPUs")
    used_gpus = set()
    get_rng_state, set_rng_state = torch.cuda.get_rng_state, torch.cuda.set_rng_state

    def mock_get_rng_state(device="cuda"):
        used_gpus.add(device)
        return get_rng_state(device)

    def mock_set_rng_state(new_state, device="cuda"):
        used_gpus.add(device)
        set_rng_state(new_state, device)

    for module in (torch.cuda, torch.cuda.random):
        monkeypatch.setattr(module, "get_rng_state", mock_get_rng_state)
        monkeypatch.setattr(module, "set_rng_state", mock_set_rng_state)
    env = make_env(scenario="balance", num_envs=2, seed=0, device=device)
    env.step(env.get_random_actions())
    assert used_gpus == (set() if gpu is None else {gpu})


def test_x_to_rgb_colormap():
    pytest.importorskip("matplotlib")
    from vmas.simulator.utils import x_to_rgb_colormap

    colors = x_to_rgb_colormap(
        np.array([0.0, 0.25, 1.0]), cmap_name="gray", cmap_res=2, alpha=0.6
    )

    np.testing.assert_allclose(
        colors, [[0, 0, 0, 0.6], [0.25, 0.25, 0.25, 0.6], [1, 1, 1, 0.6]]
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "ball_trajectory",
        "buzz_wire",
        "joint_passage",
        "joint_passage_size",
        "waterfall",
    ],
)
def test_partial_reset_does_not_move_other_joints(scenario, num_envs=3, n_steps=10):
    env = make_env(scenario=scenario, num_envs=num_envs, seed=0)
    for _ in range(n_steps):
        env.step(env.get_random_actions())
    joints = [landmark for landmark in env.world.landmarks if landmark.is_joint]
    before = [(joint.state.pos.clone(), joint.state.rot.clone()) for joint in joints]

    env.reset_at(0)

    assert len(joints)
    for joint, (pos, rot) in zip(joints, before):
        assert torch.equal(joint.state.pos[1:], pos[1:])
        assert torch.equal(joint.state.rot[1:], rot[1:])


def test_partial_reset_does_not_unlock_other_joints(n_steps=200):
    """A joint that cannot rotate has to keep its angle while another env resets."""
    world = World(batch_dim=2, device=torch.device("cpu"), substeps=5, joint_force=900)
    agents = [
        Agent(name=f"agent_{i}", shape=Box(0.3, 0.1), rotatable=True) for i in range(2)
    ]
    for agent in agents:
        world.add_agent(agent)
    world.add_joint(Joint(*agents, dist=0.5, rotate_a=False, rotate_b=False))

    def reset(env_index):
        for agent, x in zip(agents, [-0.25, 0.25]):
            agent.set_pos(torch.tensor([x, 0.0]), batch_index=env_index)
            agent.set_rot(torch.zeros(1), batch_index=env_index)

    reset(env_index=None)
    for _ in range(n_steps):
        agents[0].state.torque = torch.full((2, 1), 0.02)
        agents[1].state.torque = torch.full((2, 1), -0.02)
        world.step()
        reset(env_index=0)

    relative_angle = agents[0].state.rot[1] - agents[1].state.rot[1]
    assert relative_angle.abs() < 0.1
