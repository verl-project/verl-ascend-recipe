"""Preserve python -m memory_estimator.verl_adapter for resolved JSON jobs."""

from .adapters.verl.__main__ import main, run

__all__ = ["main", "run"]

if __name__ == "__main__":
    main()
