import numpy as np


def to_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def from_xyz(xyz):
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return np.degrees(np.arcsin(xyz[:, 2])), np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def geoscore(d):
    return (5000 * np.exp(-d / 1492.7)).mean()


def summarize(d, country_acc=np.nan):
    return {"mean_km": d.mean(), "median_km": np.median(d),
            "within_25km_%": 100 * (d < 25).mean(), "within_200km_%": 100 * (d < 200).mean(),
            "within_750km_%": 100 * (d < 750).mean(), "within_2500km_%": 100 * (d < 2500).mean(),
            "geoscore": geoscore(d), "country_acc_%": 100 * country_acc}


def predict_points(probs, cell_lat, cell_lon, k=5, radius_km=500):
    top = np.argsort(-probs, axis=1)[:, :k]
    best = top[:, 0]
    dist = haversine(cell_lat[best][:, None], cell_lon[best][:, None],
                     cell_lat[top], cell_lon[top])
    w = np.take_along_axis(probs, top, axis=1) * (dist < radius_km)
    lat, lon = from_xyz((to_xyz(cell_lat, cell_lon)[top] * w[..., None]).sum(1))
    return best, lat, lon
