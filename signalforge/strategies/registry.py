from __future__ import annotations

from signalforge.strategies.base import BaseStrategy
from signalforge.strategies.cross_sectional_momentum import CrossSectionalMomentumStrategy


STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    CrossSectionalMomentumStrategy.name: CrossSectionalMomentumStrategy,
}


def get_strategy(name: str, **kwargs) -> BaseStrategy:
    """Instantiate a registered research strategy by name."""
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy {name!r}. Available: {sorted(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name](**kwargs)


def list_strategies() -> list[str]:
    """Return sorted list of registered strategy names."""
    return sorted(STRATEGY_REGISTRY)
