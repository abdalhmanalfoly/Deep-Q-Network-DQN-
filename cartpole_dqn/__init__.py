"""Installable package for the Curious CartPole DQN project.

The original implementation stays available as the top-level ``dqn_cartpole``
module. This package adds:

* the trained checkpoint bundled with the wheel (``models/cartpole_dqn.pth``),
* ``load_bundled_model()`` to load it from anywhere,
* a ``cartpole-dqn`` command-line entry point.
"""
from importlib.resources import as_file, files
from pathlib import Path

__version__ = "1.0.1"

BUNDLED_MODEL_RESOURCE = ("models", "cartpole_dqn.pth")


def bundled_model_path() -> Path:
    """Filesystem path to the bundled trained checkpoint (may be extracted from the wheel)."""
    resource = files("cartpole_dqn")
    for part in BUNDLED_MODEL_RESOURCE:
        resource = resource.joinpath(part)
    return Path(resource)


def load_bundled_model():
    """Load the bundled best-validation DQN checkpoint.

    Returns the same tuple as :func:`dqn_cartpole.load_model`:
    ``(network, training_rewards, validation_rewards)``.
    """
    from dqn_cartpole import load_model

    with as_file(files("cartpole_dqn").joinpath(*BUNDLED_MODEL_RESOURCE)) as path:
        return load_model(str(path))


__all__ = ["BUNDLED_MODEL_RESOURCE", "bundled_model_path", "load_bundled_model", "__version__"]
