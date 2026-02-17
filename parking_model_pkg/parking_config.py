from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .probability import p_walk_exponential, p_walk_piecewise


@dataclass
class GraphBuildConfig:
    """
    Parameters to build a graph from the roads layer.

    - walking_speed_kmh: used if no time attribute exists on edges
    - time_field: if provided and exists, will be used as edge weight minutes
    - speed_field_kmh: optional speed field to compute time from length
    """

    walking_speed_kmh: float = 4.8
    time_field: Optional[str] = None
    speed_field_kmh: Optional[str] = None
    bidirectional: bool = True  # treat roads as undirected for walking by default


@dataclass
class ModelConfig:
    """
    Configuration for the iterative allocation model.

    Parameters
    ----------
    cutoff_min : float, default=10.0
        Maximum walking time (minutes) to consider for OD matrix
    tol : float, default=1e-9
        Convergence tolerance for iterative allocation
    max_iter : int, default=300
        Maximum number of iterations
    p_func : Callable[[np.ndarray], np.ndarray], optional
        Probability function that takes time array (minutes) and returns probability array (0-1).
        If None, uses p_walk_exponential with default parameters.
        You can provide a custom function, e.g.:
        
        ```python
        def my_probability(times):
            return np.exp(-times / 5.0)  # exponential decay
        
        model_cfg = ModelConfig(p_func=my_probability)
        ```
    log_every : int, default=1
        Log iteration info every N iterations
    verbose : bool, default=True
        Print iteration progress
    """

    cutoff_min: float = 10.0
    tol: float = 1e-9
    max_iter: int = 300
    p_func: Optional[Callable[[np.ndarray], np.ndarray]] = field(
        default_factory=lambda: p_walk_exponential
    )

    log_every: int = 1
    verbose: bool = True


__all__ = ["GraphBuildConfig", "ModelConfig"]


