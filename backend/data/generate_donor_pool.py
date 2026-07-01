"""
generate_donor_pool.py

Generates a synthetic donor pool CSV for local development / demoing the
API before you've connected a real donor database. Column schema matches
exactly what find_ranked_candidates() expects by default:

    Donor_ID, Donor_BloodType, Donor_Age, Organ_HealthScore,
    latitude, longitude, city,
    Donor_A1, Donor_A2, Donor_B1, Donor_B2, Donor_DR1, Donor_DR2

Run from backend/data/:
    python generate_donor_pool.py
"""
import numpy as np
import pandas as pd

N_DONORS = 250
SEED = 123

HUB_CITIES = {
    "Colombo": (6.9389, 79.8542),
    "Kandy": (7.2931, 80.6350),
    "Galle": (6.0328, 80.2150),
    "Jaffna": (9.6615, 80.0255),
    "Kurunegala": (7.4863, 80.3623),
}

LOCUS_POOLS = {
    "A": [f"{i:02d}:01" for i in range(1, 10)],
    "B": [f"{i:02d}:01" for i in range(7, 16)],
    "DR": [f"{i:02d}:01" for i in range(1, 10)],
}


def zipf_probs(k: int) -> np.ndarray:
    raw = 1.0 / np.arange(1, k + 1)
    return raw / raw.sum()


def generate(n_donors: int = N_DONORS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    donor_age = rng.normal(42, 15, n_donors).clip(18, 75).round().astype(int)
    organ_health = rng.normal(0.80, 0.12, n_donors).clip(0.4, 0.99).round(3)

    types = np.array(["O", "A", "B", "AB"])
    probs = np.array([0.44, 0.42, 0.10, 0.04])
    blood_type = rng.choice(types, size=n_donors, p=probs)

    hub_names = list(HUB_CITIES.keys())
    chosen_hubs = rng.choice(hub_names, size=n_donors)
    lats, lons = [], []
    for hub in chosen_hubs:
        base_lat, base_lon = HUB_CITIES[hub]
        lats.append(round(base_lat + rng.normal(0, 0.05), 4))
        lons.append(round(base_lon + rng.normal(0, 0.05), 4))

    alleles = {}
    for locus, pool in LOCUS_POOLS.items():
        p = zipf_probs(len(pool))
        alleles[f"{locus}1"] = rng.choice(pool, size=n_donors, p=p)
        alleles[f"{locus}2"] = rng.choice(pool, size=n_donors, p=p)

    df = pd.DataFrame({
        "Donor_ID": [f"D{2000+i}" for i in range(n_donors)],
        "Donor_BloodType": blood_type,
        "Donor_Age": donor_age,
        "Organ_HealthScore": organ_health,
        "city": chosen_hubs,
        "latitude": lats,
        "longitude": lons,
        "Donor_A1": alleles["A1"], "Donor_A2": alleles["A2"],
        "Donor_B1": alleles["B1"], "Donor_B2": alleles["B2"],
        "Donor_DR1": alleles["DR1"], "Donor_DR2": alleles["DR2"],
    })
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("donor_pool.csv", index=False)
    print(f"Wrote donor_pool.csv with {len(df)} donors")
