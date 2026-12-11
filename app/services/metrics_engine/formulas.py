import math
from dataclasses import dataclass, field

@dataclass
class ParsedPoint:
    time: float
    lat: float | None = None
    lng: float | None = None
    altitude: float | None = None
    distance: float | None = None
    heart_rate: float | None = None
    cadence: float | None = None
    power: float | None = None
    speed: float | None = None


@dataclass
class ParsedActivity:
    name: str = "Imported Activity"
    activity_type: str = "run"
    start_date: str = ""
    device_name: str = ""
    points: list[ParsedPoint] = field(default_factory=list)
    laps: list[dict] = field(default_factory=list)
    
def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))    

def compute_distances(points: list[ParsedPoint]) -> None:
    total = 0.0
    for i, p in enumerate(points):
        if i == 0:
            p.distance = 0.0
            continue
        prev = points[i - 1]
        if p.lat is not None and p.lng is not None and prev.lat is not None and prev.lng is not None:
            total += haversine(prev.lat, prev.lng, p.lat, p.lng)
        p.distance = total

def power_curve(power_values: list[float], sample_rate: float = 1.0) -> list[dict]:
    durations = [1, 5, 10, 30, 60, 120, 300, 600, 1200, 3600]
    result = []
    for d in durations:
        window = max(1, int(d * sample_rate))
        best = 0.0
        for i in range(len(power_values) - window + 1):
            avg = sum(power_values[i : i + window]) / window
            best = max(best, avg)
        result.append({"time_interval_seconds": d, "power_value_watts": best})
    return result