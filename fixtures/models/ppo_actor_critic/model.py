from torch import nn


class ActorNet(nn.Module):
    def __init__(self, observations=8, actions=4, width=16):
        super().__init__()
        self.policy = nn.Sequential(nn.Linear(observations, width), nn.Tanh(), nn.Linear(width, actions))

    def forward(self, observation):
        return self.policy(observation)


class CriticNet(nn.Module):
    def __init__(self, observations=8, width=16):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(observations, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, observation):
        return self.value(observation)


class Environment(nn.Module):
    def forward(self, observation):
        return observation
