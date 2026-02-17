from __future__ import annotations

from typing import Union

import numpy as np


def p_walk_piecewise(
    t_min: Union[np.ndarray, list, float],
    t0: float = 5.0,
    t1: float = 10.0,
    p_at_t1: float = 0.2,
) -> np.ndarray:
    """
    Piecewise walk probability curve (legacy, linear version):

    - p(t) = 1                      for t <= t0
    - linear drop 1 -> p_at_t1      for t0 < t <= t1
    - p(t) = 0                      for t > t1
    """
    t = np.asarray(t_min, dtype=float)
    p = np.zeros_like(t)
    p[t <= t0] = 1.0
    mask = (t > t0) & (t <= t1)
    if np.any(mask):
        p[mask] = 1.0 - (t[mask] - t0) * (1.0 - p_at_t1) / (t1 - t0)
    return np.clip(p, 0.0, 1.0)


def p_walk_exponential(
    t_min: Union[np.ndarray, list, float],
    t0: float = 5.0,
    t1: float = 10.0,
    p_at_t1: float = 0.2,
) -> np.ndarray:
    """
    Piecewise walk probability curve with exponential decay:

    - p(t) = 1                      for t <= t0
    - exponential decay from 1 to p_at_t1  for t0 < t <= t1
    - p(t) = 0                      for t > t1

    The exponential part is normalized at t0 (p(t0) = 1):
    p(t) = exp(-k * (t - t0))  for t0 < t <= t1
    where k = -ln(p_at_t1) / (t1 - t0)

    Parameters
    ----------
    t_min : array-like or float
        Time in minutes
    t0 : float, default=5.0
        Time threshold below which probability is 1.0
    t1 : float, default=10.0
        Time threshold above which probability is 0.0
    p_at_t1 : float, default=0.2
        Probability value at t1 (before dropping to 0)

    Returns
    -------
    np.ndarray
        Probability values (0-1)
    """
    t = np.asarray(t_min, dtype=float)
    p = np.zeros_like(t)
    
    # p(t) = 1 for t <= t0
    p[t <= t0] = 1.0
    
    # Exponential decay for t0 < t <= t1
    mask = (t > t0) & (t <= t1)
    if np.any(mask):
        # Calculate decay rate k such that p(t1) = p_at_t1
        # p(t) = exp(-k * (t - t0))
        # p(t1) = exp(-k * (t1 - t0)) = p_at_t1
        # k = -ln(p_at_t1) / (t1 - t0)
        if p_at_t1 > 0:
            k = -np.log(p_at_t1) / (t1 - t0)
            p[mask] = np.exp(-k * (t[mask] - t0))
        else:
            # If p_at_t1 is 0 or very small, use linear decay as fallback
            p[mask] = 1.0 - (t[mask] - t0) * (1.0 - p_at_t1) / (t1 - t0)
    
    return np.clip(p, 0.0, 1.0)


__all__ = ["p_walk_piecewise", "p_walk_exponential"]


