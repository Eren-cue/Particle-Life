"""Configuration models and validation for the Particle Life simulation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParticleType:
    """Visual and logical definition of a single particle type.

    Attributes:
        type_id: Unique integer identifier (0, 1, ..., n_types - 1).
        colour: Hex string or RGB/RGBA tuple used for rendering.
    """

    type_id: int
    colour: str | tuple[float, float, float] | tuple[float, float, float, float]


DEFAULT_COLOURS: tuple[str, ...] = (
    "#FF4B4B",  # Red
    "#4B8BFF",  # Blue
    "#4BFF7A",  # Green
    "#FFD93D",  # Yellow
    "#C74BFF",  # Purple
    "#FF9F43",  # Orange
)


def create_random_interaction_matrix(
    n_types: int,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a random asymmetric interaction matrix with values in [-1.0, 1.0].

    Args:
        n_types: Number of distinct particle types.
        seed: Optional random seed for reproducibility.

    Returns:
        A 2D NumPy float array of shape (n_types, n_types).

    Raises:
        ValueError: If n_types is less than 1.
    """
    if n_types < 1:
        raise ValueError("n_types must be at least 1.")

    rng = np.random.default_rng(seed)
    return rng.uniform(low=-1.0, high=1.0, size=(n_types, n_types))


@dataclass
class SimulationConfig:
    """Central configuration for a Particle Life simulation run.

    Attributes:
        n_particles: Total number of particles in the simulation.
        n_types: Number of distinct particle types (must be >= 4 per spec).
        interaction_matrix: Optional (n_types, n_types) matrix defining pairwise
            attraction (> 0) or repulsion (< 0). Generated from seed if None.
        max_radius: Maximum interaction distance between two particles.
        friction: Velocity damping factor in [0.0, 1.0] applied per step.
        dt: Discrete simulation time step.
        world_size: Side length of the square 2D world [0, world_size)^2.
        boundary_mode: Boundary handling strategy ("periodic" or "reflective").
        noise_strength: Standard deviation of optional random velocity noise.
        seed: Optional random seed for reproducible initialization and matrix.
        particle_types: Optional tuple of ParticleType definitions.
    """

    n_particles: int = 1000
    n_types: int = 4
    interaction_matrix: np.ndarray | None = None
    max_radius: float = 0.15
    friction: float = 0.85
    dt: float = 0.01
    world_size: float = 1.0
    boundary_mode: str = "periodic"
    noise_strength: float = 0.0
    seed: int | None = None
    particle_types: tuple[ParticleType, ...] | None = None

    def __post_init__(self) -> None:
        """Validate all configuration parameters and initialize defaults."""
        if self.n_particles < 1:
            raise ValueError("n_particles must be at least 1.")
        if self.n_types < 4:
            raise ValueError("n_types must be at least 4.")
        if self.max_radius <= 0.0:
            raise ValueError("max_radius must be strictly positive.")
        if not (0.0 <= self.friction <= 1.0):
            raise ValueError("friction must be between 0.0 and 1.0.")
        if self.dt <= 0.0:
            raise ValueError("dt must be strictly positive.")
        if self.world_size <= 0.0:
            raise ValueError("world_size must be strictly positive.")
        if self.boundary_mode not in {"periodic", "reflective"}:
            raise ValueError(
                "boundary_mode must be either 'periodic' or 'reflective'."
            )
        if self.noise_strength < 0.0:
            raise ValueError("noise_strength must be non-negative.")

        if self.interaction_matrix is None:
            self.interaction_matrix = create_random_interaction_matrix(
                n_types=self.n_types,
                seed=self.seed,
            )
        else:
            matrix = np.asarray(self.interaction_matrix, dtype=np.float64)
            expected_shape = (self.n_types, self.n_types)
            if matrix.shape != expected_shape:
                raise ValueError(
                    f"interaction_matrix must have shape {expected_shape}, "
                    f"got {matrix.shape}."
                )
            self.interaction_matrix = matrix

        if self.particle_types is None:
            self.particle_types = tuple(
                ParticleType(
                    type_id=i,
                    colour=DEFAULT_COLOURS[i % len(DEFAULT_COLOURS)],
                )
                for i in range(self.n_types)
            )
        elif len(self.particle_types) != self.n_types:
            raise ValueError(
                f"particle_types must contain exactly {self.n_types} entries."
            )