from __future__ import annotations

from typing import Iterable, Tuple

from shapely.geometry import LineString, MultiLineString, Point


def explode_lines(geom) -> Iterable[LineString]:
    """
    Yield LineStrings from LineString or MultiLineString, skip empty.
    """
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        yield geom
    elif isinstance(geom, MultiLineString):
        for g in geom.geoms:
            if not g.is_empty:
                yield g


def iter_segments(
    line: LineString,
) -> Iterable[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """
    Yield consecutive coordinate pairs (segments) from a LineString.
    """
    coords = list(line.coords)
    for a, b in zip(coords[:-1], coords[1:]):
        yield (a[0], a[1]), (b[0], b[1])


__all__ = ["explode_lines", "iter_segments", "Point", "LineString", "MultiLineString"]


