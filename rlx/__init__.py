"""RLX algorithms, loaded on demand so orchestration needs no MLX runtime."""

from importlib import import_module

__all__ = [
    "DQN",
    "DQNConfig",
    "REINFORCE",
    "REINFORCEConfig",
    "A2C",
    "A2CConfig",
    "PPO",
    "PPOConfig",
    "SAC",
    "SACConfig",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("rlx.algorithms"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
