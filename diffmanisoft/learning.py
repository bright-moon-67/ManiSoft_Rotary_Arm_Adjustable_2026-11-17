"""Section-shared policy, differentiable rollout and clipped PPO baseline."""
import torch
from torch import nn
from torch.distributions import Normal


class Policy(nn.Module):
    """Share weights across 2, 3 and 4 sections using normalized section position."""

    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(16, 48), nn.Tanh(), nn.Linear(48, 4))
        self.critic = nn.Sequential(nn.Linear(14, 48), nn.Tanh(), nn.Linear(48, 1))
        nn.init.constant_(self.actor[-1].bias, -1.5)

    def forward(self, obs):
        sections = (obs.shape[-1] - 10) // 4
        activation = obs[..., 10:].unflatten(-1, (sections, 4))
        position = torch.linspace(0, 1, sections, dtype=obs.dtype, device=obs.device)
        index = position.expand_as(activation[..., 0])
        context = obs[..., :10].unsqueeze(-2).expand(*activation.shape[:-1], 10)
        features = torch.cat((context, activation, index[..., None],
                              torch.full_like(index[..., None], sections / 4)), -1)
        return self.actor(features).flatten(-2)

    def value(self, obs):
        mean = obs[..., 10:].unflatten(-1, (-1, 4)).mean(-2)
        return self.critic(torch.cat((obs[..., :10], mean), -1)).squeeze(-1)


def update(loss, optimizer, policy):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def detach_nested(value):
    """Detach tensors inside namedtuples/tuples/dicts used by environment state."""
    if torch.is_tensor(value):
        return value.detach()
    if hasattr(value, "_asdict"):
        return type(value)(**{key: detach_nested(item) for key, item in value._asdict().items()})
    if isinstance(value, tuple):
        return type(value)(*(detach_nested(item) for item in value))
    if isinstance(value, list):
        return [detach_nested(item) for item in value]
    if isinstance(value, dict):
        return {key: detach_nested(item) for key, item in value.items()}
    return value


def differentiable_update(env, policy, optimizer, obs, gamma, segment=None):
    """Use full BPTT or short actor rollouts with a learned terminal value."""
    state = env.state
    total = 0.
    gradients = []
    while state.step < env.horizon:
        start = obs.detach()
        count = min(segment or env.horizon, env.horizon - state.step)
        objective = 0.
        for i in range(count):
            action = policy(obs).sigmoid()
            state, obs, reward = env.transition(state, action, env.parameters)
            objective = objective + gamma ** i * reward
            total += float(reward.detach().mean())
        if segment and state.step < env.horizon:
            # Preserve the terminal observation derivative, freeze the value weights.
            policy.critic.requires_grad_(False)
            try:
                objective = objective + gamma ** count * policy.value(obs)
            finally:
                policy.critic.requires_grad_(True)
        loss = -objective.mean()
        if segment:
            loss = loss + .5 * (policy.value(start) - objective.detach()).square().mean()
        gradients.append(update(loss, optimizer, policy))
        if state.step < env.horizon:
            state = detach_nested(state)
            obs = obs.detach()
    return total, max(gradients)


def ppo_update(env, policy, optimizer, obs, gamma, epochs=4):
    records = []
    with torch.no_grad():
        for _ in range(env.horizon):
            distribution = Normal(policy(obs), .35)
            latent = distribution.sample()
            next_obs, reward, _, _ = env.step(latent.sigmoid())
            records.append((obs, latent, distribution.log_prob(latent).sum(-1), reward))
            obs = next_obs
        observations, samples, old_logp, rewards = (torch.stack(x) for x in zip(*records))
        returns = torch.empty_like(rewards)
        future = 0.
        for i in reversed(range(env.horizon)):
            future = rewards[i] + gamma * future
            returns[i] = future
        advantage = returns - policy.value(observations)
        if advantage.numel() > 1:
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    gradients = []
    for _ in range(epochs):
        # The sigmoid change-of-variables cancels in the ratio for the same sample.
        logp = Normal(policy(observations), .35).log_prob(samples).sum(-1)
        ratio = (logp - old_logp).exp()
        surrogate = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
        value_loss = (policy.value(observations) - returns).square().mean()
        gradients.append(update(.5 * value_loss - surrogate.mean(), optimizer, policy))
    return float(rewards.sum(0).mean()), max(gradients)


@torch.no_grad()
def evaluate(env, policy, seed):
    obs = env.reset(seed=seed)
    actions, tips, errors = [], [], []
    for _ in range(env.horizon):
        action = policy(obs).sigmoid()
        obs, _, _, info = env.step(action)
        actions.append(action)
        tips.append(info["tip_m"])
        errors.append(info["error_mm"])
    error = torch.stack(errors)
    metrics = dict(rmse_mm=float(error.square().mean().sqrt()), final_mm=float(error[-1].mean()),
                   max_mm=float(error.max()))
    return metrics, dict(actions=torch.stack(actions), tips_m=torch.stack(tips),
                         targets_m=env.state.targets, error_mm=error)
