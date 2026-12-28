"""Validation helpers for resolved configurations and estimator inputs."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(**values):
    for key, value in values.items():
        require(type(value) is int and value > 0, f"{key} must be a positive integer")
