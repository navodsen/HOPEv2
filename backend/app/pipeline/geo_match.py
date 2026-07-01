"""
geo_match.py

Stage 2 of the kidney matching pipeline: geocode addresses, compute
driving distance/time between recipient and donor, and convert that into
a soft ranking penalty (closer = better, nothing is hard-excluded).

----------------------------------------------------------------------------
IMPORTANT: Nominatim usage policy (read before running this at scale)
----------------------------------------------------------------------------
This module defaults to geopy's Nominatim geocoder, which is free but
strictly rate-limited (OpenStreetMap Foundation policy, see
https://operations.osmfoundation.org/policies/nominatim/):
  - Absolute maximum 1 request/second.
  - Scripts running >1 day or at regular intervals: max 4 requests/minute.
  - Results MUST be cached client-side -- do not re-geocode the same
    address repeatedly.
  - A descriptive, non-default User-Agent is required.
  - Bulk/systematic geocoding of large datasets is explicitly discouraged;
    for production use at scale, use a paid provider (Google, Mapbox,
    OpenMapQuest, PickPoint) instead.

This module geocodes through geopy's RateLimiter (enforcing >=1s between
calls) AND caches every result to a local CSV, so re-running your
notebook never re-geocodes an address it has already resolved. For a
~5,000-10,000 row synthetic dataset, geocode UNIQUE addresses/cities only
(not every row) to keep this remotely practical -- see
`geocode_unique_locations` below.

----------------------------------------------------------------------------
Driving distance/time
----------------------------------------------------------------------------
True driving distance/time requires a routing API (e.g. OSRM, Google
Directions, Mapbox Directions) -- straight-line distance is NOT what you
asked for. This module supports a pluggable backend:
  - 'osrm_demo': OSRM's free public demo server (no API key, but also
    rate-limited and NOT for production use -- see the usage note in
    `driving_distance_osrm`).
  - 'haversine_fallback': straight-line distance with a fixed multiplier
    to approximate road distance, used automatically if no routing API
    is available/configured. Clearly marked as an approximation in the
    output -- do not present this as real driving time without flagging it.
"""

from __future__ import annotations

import os
import time
import math
from typing import Optional, Tuple, Dict

import pandas as pd


# ---------------------------------------------------------------------------
# Geocoding (address/city -> lat/lon), with mandatory caching
# ---------------------------------------------------------------------------

DEFAULT_CACHE_PATH = "geocode_cache.csv"


def _load_cache(cache_path: str) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    if not os.path.exists(cache_path):
        return {}
    cache_df = pd.read_csv(cache_path, dtype=str)
    cache: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    for _, row in cache_df.iterrows():
        lat = float(row["latitude"]) if pd.notna(row["latitude"]) and row["latitude"] != "" else None
        lon = float(row["longitude"]) if pd.notna(row["longitude"]) and row["longitude"] != "" else None
        cache[row["address"]] = (lat, lon)
    return cache


def _save_cache(cache: Dict[str, Tuple[Optional[float], Optional[float]]], cache_path: str) -> None:
    rows = [{"address": addr, "latitude": lat, "longitude": lon} for addr, (lat, lon) in cache.items()]
    pd.DataFrame(rows).to_csv(cache_path, index=False)


def geocode_unique_locations(
    addresses,
    user_agent: str,
    cache_path: str = DEFAULT_CACHE_PATH,
    min_delay_seconds: float = 1.0,
) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """
    Geocode a list of addresses/city names to (latitude, longitude),
    using geopy's Nominatim geocoder with a mandatory rate limiter and a
    persistent on-disk cache.

    IMPORTANT: pass only UNIQUE addresses (e.g. `df['address'].unique()`),
    not one call per row -- this is both far faster and required by
    Nominatim's usage policy against repeated/systematic queries.

    `user_agent` is REQUIRED and must identify your application (Nominatim
    rejects/blocks default or generic user agents) -- e.g.
    "kidney-matching-research-project-v1". Do not reuse a generic or
    another project's user agent string.

    Returns a dict: {address: (lat, lon)}. Addresses that fail to geocode
    map to (None, None) -- check for these and handle them explicitly
    (e.g. drop the row, or manually correct the address) rather than
    silently propagating None into distance calculations.
    """
    try:
        from geopy.geocoders import Nominatim
        from geopy.extra.rate_limiter import RateLimiter
    except ImportError as e:
        raise ImportError(
            "geopy is required for geocoding. Install with: pip install geopy"
        ) from e

    cache = _load_cache(cache_path)
    unique_addresses = sorted(set(a for a in addresses if a and str(a).strip()))
    to_geocode = [a for a in unique_addresses if a not in cache]

    if not to_geocode:
        print(f"All {len(unique_addresses)} unique addresses already cached. No API calls needed.")
        return {a: cache[a] for a in unique_addresses}

    print(
        f"{len(to_geocode)} new addresses to geocode (of {len(unique_addresses)} unique total). "
        f"At {min_delay_seconds}s/request this will take "
        f"~{len(to_geocode) * min_delay_seconds / 60:.1f} minutes. "
        f"Per Nominatim's usage policy (https://operations.osmfoundation.org/policies/nominatim/), "
        f"do not reduce min_delay_seconds below 1.0 and do not parallelize this."
    )

    geolocator = Nominatim(user_agent=user_agent)
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=min_delay_seconds)

    for i, addr in enumerate(to_geocode):
        try:
            location = geocode(addr)
            if location:
                cache[addr] = (location.latitude, location.longitude)
            else:
                cache[addr] = (None, None)
                print(f"  [WARN] Could not geocode: {addr!r}")
        except Exception as e:
            cache[addr] = (None, None)
            print(f"  [ERROR] Geocoding failed for {addr!r}: {e}")

        if (i + 1) % 25 == 0:
            _save_cache(cache, cache_path)  # periodic save in case of interruption
            print(f"  ...{i + 1}/{len(to_geocode)} geocoded, cache saved")

    _save_cache(cache, cache_path)
    print(f"Done. Cache saved to {cache_path!r} ({len(cache)} total addresses cached).")
    return {a: cache[a] for a in unique_addresses}


# ---------------------------------------------------------------------------
# Distance calculation
# ---------------------------------------------------------------------------

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line ('as the crow flies') distance between two points, in km."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


# Rough multiplier to approximate road distance from straight-line distance
# when no routing API is available. Real road networks are rarely straight;
# 1.3x is a commonly cited rule-of-thumb average, but this varies hugely by
# region/terrain -- treat this as a clearly-labeled APPROXIMATION only.
HAVERSINE_ROAD_MULTIPLIER = 1.3
AVERAGE_DRIVING_SPEED_KMH = 70.0  # rough mixed highway/urban average


def driving_distance_haversine_fallback(lat1, lon1, lat2, lon2) -> Tuple[float, float]:
    """
    Approximate driving distance (km) and time (hours) from straight-line
    distance. THIS IS AN APPROXIMATION, not a real routing result -- use
    `driving_distance_osrm` for actual road-network distances when
    accuracy matters (e.g. final reported figures).
    """
    straight_km = haversine_km(lat1, lon1, lat2, lon2)
    approx_road_km = straight_km * HAVERSINE_ROAD_MULTIPLIER
    approx_hours = approx_road_km / AVERAGE_DRIVING_SPEED_KMH
    return approx_road_km, approx_hours


def driving_distance_osrm(
    lat1: float, lon1: float, lat2: float, lon2: float,
    osrm_base_url: str = "https://router.project-osrm.org",
) -> Optional[Tuple[float, float]]:
    """
    Real driving distance/time via OSRM's public demo server.

    IMPORTANT: router.project-osrm.org is OSRM's free DEMO server -- it is
    explicitly NOT intended for production use or heavy/bulk querying (no
    published SLA, no usage guarantee, can rate-limit or block without
    notice). For a research project doing occasional/moderate lookups
    this is usually fine, but for anything at real production scale, self
    -host OSRM or use a paid routing API (Google Directions, Mapbox).

    Returns (distance_km, duration_hours), or None if the request fails.
    """
    try:
        import requests
    except ImportError as e:
        raise ImportError("requests is required for OSRM routing. Install with: pip install requests") from e

    url = f"{osrm_base_url}/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
    params = {"overview": "false"}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "Ok" or not data.get("routes"):
            return None
        route = data["routes"][0]
        distance_km = route["distance"] / 1000.0
        duration_hours = route["duration"] / 3600.0
        return distance_km, duration_hours
    except Exception as e:
        print(f"  [WARN] OSRM routing failed ({e}); falling back to haversine approximation.")
        return None


def compute_distance(
    lat1: float, lon1: float, lat2: float, lon2: float,
    method: str = "haversine_fallback",
) -> Dict[str, float]:
    """
    Unified distance interface. method='osrm' tries real driving distance
    via OSRM first, falling back to the haversine approximation if the
    API call fails. method='haversine_fallback' skips the API call
    entirely and always uses the approximation (faster, no network
    dependency, useful for testing/offline work).

    Returns dict with keys: distance_km, duration_hours, is_approximation
    """
    if method == "osrm":
        result = driving_distance_osrm(lat1, lon1, lat2, lon2)
        if result is not None:
            distance_km, duration_hours = result
            return {"distance_km": distance_km, "duration_hours": duration_hours, "is_approximation": False}
        # fall through to approximation below

    distance_km, duration_hours = driving_distance_haversine_fallback(lat1, lon1, lat2, lon2)
    return {"distance_km": distance_km, "duration_hours": duration_hours, "is_approximation": True}


# ---------------------------------------------------------------------------
# Soft distance-penalty scoring
# ---------------------------------------------------------------------------

def distance_score(duration_hours: float, half_life_hours: float = 6.0) -> float:
    """
    Convert driving duration into a soft 0-1 ranking score using
    exponential decay: score = 0.5 ** (duration_hours / half_life_hours).

    At duration=0, score=1.0 (best possible). At duration=half_life_hours,
    score=0.5. Score approaches but never reaches 0, consistent with
    "soft penalty, nothing excluded outright" -- every donor remains
    rankable regardless of distance, just increasingly disfavored.

    half_life_hours=6.0 by default: chosen as a rough mid-point given
    cold ischemia time becomes a much more serious concern beyond ~12h
    and critical beyond ~24-36h (see generate_synthetic_data.py's
    citations) -- at 6h driving (i.e. roughly comparable order of
    magnitude to meaningful CIT), the score is already half-strength,
    appropriately penalizing long transport without zeroing it out.
    Tune this to your actual logistics assumptions.
    """
    if duration_hours < 0:
        raise ValueError(f"duration_hours must be non-negative, got {duration_hours}")
    return 0.5 ** (duration_hours / half_life_hours)


def rank_donors_by_distance(
    recipient_lat: float, recipient_lon: float,
    donor_pool: pd.DataFrame,
    donor_lat_col: str = "latitude",
    donor_lon_col: str = "longitude",
    method: str = "haversine_fallback",
    half_life_hours: float = 6.0,
    osrm_bulk_override: bool = False,
) -> pd.DataFrame:
    """
    Compute distance, driving duration, and a 0-1 distance_score for every
    donor in donor_pool relative to one recipient location. Returns a
    copy of donor_pool with these columns added, sorted by distance_score
    descending (closest/best first) -- but NOTHING is filtered out, per
    the soft-penalty design.

    osrm_bulk_override : set True to suppress the bulk-pool safety error
        when method='osrm' and donor_pool has more than 50 rows. Only do
        this if you are self-hosting OSRM or using a paid routing API --
        never with the public demo server at scale.

    Recommended two-pass pattern for large pools:
        # Pass 1: cheap haversine rank on full pool
        ranked = rank_donors_by_distance(..., method='haversine_fallback')
        # Pass 2: accurate OSRM on top candidates only (few calls, not thousands)
        top20 = ranked.head(20).copy()
        top20_osrm = rank_donors_by_distance(..., donor_pool=top20, method='osrm')
    """
    if method == "osrm" and len(donor_pool) > 50 and not osrm_bulk_override:
        raise ValueError(
            f"method='osrm' with {len(donor_pool)} donors would fire {len(donor_pool)} "
            f"individual API calls to the OSRM demo server, which rate-limits and blocks "
            f"bulk requests. Either:\n"
            f"  1. Pre-filter donor_pool to a shortlist (<= 50) before calling this, or\n"
            f"  2. Use method='haversine_fallback' for the full pool and switch to 'osrm' "
            f"     only for your final top-N candidates (see docstring for the two-pass pattern).\n"
            f"Pass osrm_bulk_override=True to suppress this error if you are self-hosting "
            f"OSRM or using a paid routing API."
        )

    results = []
    for _, row in donor_pool.iterrows():
        d = compute_distance(
            recipient_lat, recipient_lon,
            row[donor_lat_col], row[donor_lon_col],
            method=method,
        )
        results.append(d)

    out = donor_pool.copy()
    out["distance_km"] = [r["distance_km"] for r in results]
    out["driving_duration_hours"] = [r["duration_hours"] for r in results]
    out["distance_is_approximation"] = [r["is_approximation"] for r in results]
    out["distance_score"] = [distance_score(r["duration_hours"], half_life_hours) for r in results]

    return out.sort_values("distance_score", ascending=False).reset_index(drop=True)
