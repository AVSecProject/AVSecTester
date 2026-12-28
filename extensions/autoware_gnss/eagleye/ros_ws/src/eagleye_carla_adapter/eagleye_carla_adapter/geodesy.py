"""WGS84 local Cartesian coordinates with an explicitly synthetic map origin.

Map axes are fixed east/north/up at the origin. This is NOT the CARLA world's
native georeference or the incidental lat/lon metadata of its Lanelet map.
"""
from dataclasses import dataclass
import math

A = 6378137.0
F = 1.0 / 298.257223563
E2 = F * (2.0 - F)


def _finite(values):
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Coordinates must be finite")


def geodetic_to_ecef(lat, lon, height):
    _finite((lat, lon, height))
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Latitude/longitude out of range")
    p, l = math.radians(lat), math.radians(lon)
    n = A / math.sqrt(1 - E2 * math.sin(p) ** 2)
    return ((n + height) * math.cos(p) * math.cos(l),
            (n + height) * math.cos(p) * math.sin(l),
            (n * (1 - E2) + height) * math.sin(p))


def ecef_to_geodetic(x, y, z):
    _finite((x, y, z))
    p = math.hypot(x, y)
    if p < 1e-9:
        if abs(z) < 1e-9:
            raise ValueError("Earth center has no geodetic coordinate")
        return math.copysign(90.0, z), 0.0, abs(z) - A * (1 - F)
    lat = math.atan2(z, p * (1 - E2))
    for _ in range(20):
        n = A / math.sqrt(1 - E2 * math.sin(lat) ** 2)
        next_lat = math.atan2(z + E2 * n * math.sin(lat), p)
        if abs(next_lat - lat) < 1e-15:
            lat = next_lat
            break
        lat = next_lat
    n = A / math.sqrt(1 - E2 * math.sin(lat) ** 2)
    height = p / math.cos(lat) - n if abs(math.cos(lat)) > 1e-8 else z / math.sin(lat) - n * (1 - E2)
    return math.degrees(lat), math.degrees(math.atan2(y, x)), height


def enu_basis(lat, lon):
    """Rows project ECEF vectors onto the local east, north, up axes."""
    p, l = math.radians(lat), math.radians(lon)
    return ((-math.sin(l), math.cos(l), 0.0),
            (-math.sin(p) * math.cos(l), -math.sin(p) * math.sin(l), math.cos(p)),
            (math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p)))


def matvec(matrix, vector):
    return tuple(sum(a * b for a, b in zip(row, vector)) for row in matrix)


def transpose(matrix):
    return tuple(zip(*matrix))


@dataclass(frozen=True)
class LocalCartesian:
    latitude: float = 0.0
    longitude: float = 0.0
    altitude: float = 0.0

    def __post_init__(self):
        geodetic_to_ecef(self.latitude, self.longitude, self.altitude)

    def to_geodetic(self, x, y, z):
        origin = geodetic_to_ecef(self.latitude, self.longitude, self.altitude)
        delta = self.velocity_to_ecef((x, y, z))
        return ecef_to_geodetic(*(a + b for a, b in zip(origin, delta)))

    def to_map(self, lat, lon, height):
        origin = geodetic_to_ecef(self.latitude, self.longitude, self.altitude)
        point = geodetic_to_ecef(lat, lon, height)
        return matvec(enu_basis(self.latitude, self.longitude), tuple(a - b for a, b in zip(point, origin)))

    def velocity_to_ecef(self, velocity):
        _finite(velocity)
        return matvec(transpose(enu_basis(self.latitude, self.longitude)), velocity)

    def position_covariance_to_enu(self, covariance, lat, lon):
        """Rotate map XYZ covariance into the NavSatFix local tangent frame."""
        r0 = transpose(enu_basis(self.latitude, self.longitude))
        rt = enu_basis(lat, lon)
        rotation = tuple(tuple(sum(rt[i][k] * r0[k][j] for k in range(3))
                               for j in range(3)) for i in range(3))
        return tuple(sum(rotation[i][a] * covariance[3*a+b] * rotation[j][b]
                         for a in range(3) for b in range(3))
                     for i in range(3) for j in range(3))
