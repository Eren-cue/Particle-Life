import importlib

import numpy as np


def test_package_importable() -> None:
    """Verify that the particle_life package can be imported."""
    module = importlib.import_module("particle_life")
    assert module is not None


def test_numpy_seed_reproducibility() -> None:
    """Verify reproducible array initialization with a fixed seed."""
    rng_a = np.random.default_rng(12345)
    rng_b = np.random.default_rng(12345)

    pos_a = rng_a.uniform(0.0, 1.0, size=(10, 2))
    pos_b = rng_b.uniform(0.0, 1.0, size=(10, 2))

    assert pos_a.shape == (10, 2)
    assert np.array_equal(pos_a, pos_b)