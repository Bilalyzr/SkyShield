"""Spherical geodesy helpers shared by the generator, ingestion and the feature engine."""

from __future__ import annotations

import math

import numpy as np

#: IUGG mean Earth radius.
EARTH_RADIUS_M = 6_371_008.8


def haversine_m(latitude_1, longitude_1, latitude_2, longitude_2) -> np.ndarray:
    """Great-circle distance in metres between two points given in degrees."""
    lat_1, lon_1, lat_2, lon_2 = (
        np.radians(np.asarray(value, dtype="float64"))
        for value in (latitude_1, longitude_1, latitude_2, longitude_2)
    )
    half_lat, half_lon = (lat_2 - lat_1) / 2, (lon_2 - lon_1) / 2
    h = (
        np.sin(half_lat) ** 2
        + np.cos(lat_1) * np.cos(lat_2) * np.sin(half_lon) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def initial_bearing_deg(latitude_1, longitude_1, latitude_2, longitude_2) -> np.ndarray:
    """Forward azimuth in degrees clockwise from true north, in ``[0, 360)``."""
    lat_1, lon_1, lat_2, lon_2 = (
        np.radians(np.asarray(value, dtype="float64"))
        for value in (latitude_1, longitude_1, latitude_2, longitude_2)
    )
    delta_lon = lon_2 - lon_1
    east = np.sin(delta_lon) * np.cos(lat_2)
    north = np.cos(lat_1) * np.sin(lat_2) - np.sin(lat_1) * np.cos(lat_2) * np.cos(delta_lon)
    return np.degrees(np.arctan2(east, north)) % 360.0


def destination_point(latitude: float, longitude: float, bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """Point reached from ``(latitude, longitude)`` after ``distance_m`` along ``bearing_deg``."""
    lat_1, lon_1 = math.radians(latitude), math.radians(longitude)
    bearing, angular = math.radians(bearing_deg), distance_m / EARTH_RADIUS_M
    sin_lat_2 = math.sin(lat_1) * math.cos(angular) + math.cos(lat_1) * math.sin(angular) * math.cos(bearing)
    lat_2 = math.asin(max(-1.0, min(1.0, sin_lat_2)))
    lon_2 = lon_1 + math.atan2(
        math.sin(bearing) * math.sin(angular) * math.cos(lat_1),
        math.cos(angular) - math.sin(lat_1) * sin_lat_2,
    )
    return math.degrees(lat_2), math.degrees(lon_2)


def wrap_degrees(angle) -> np.ndarray:
    """Wrap an angle difference in degrees into ``[-180, 180)``."""
    return (np.asarray(angle, dtype="float64") + 180.0) % 360.0 - 180.0
