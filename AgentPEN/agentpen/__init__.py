"""Independent PyTorch reconstruction of AgentPEN (Li et al., JMLR, 2026)."""

from .model import AgentPEN, Config, objective

__all__ = ["AgentPEN", "Config", "objective"]
