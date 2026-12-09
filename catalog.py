"""
Builds the track catalog from the Spotify audio features CSV.

The dataset has no genre column and no skip labels, so:
  - "genre" is made by clustering tracks on their audio features
  - skip behavior comes from the simulator, not the data
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "valence", "acousticness", "danceability", "energy",
    "instrumentalness", "liveness", "loudness", "speechiness", "tempo",
]


def build_catalog(csv_path, n_tracks=400, min_popularity=20, n_clusters=8, seed=0):
    df = pd.read_csv(csv_path)
    # drop very unpopular tracks, then take a random sample
    df = df[df["popularity"] >= min_popularity]
    df = df.sample(n=min(n_tracks, len(df)), random_state=seed).reset_index(drop=True)

    # put all features on the same scale (tempo and loudness are way bigger)
    z_cols = [f"{c}_z" for c in FEATURE_COLS]
    df[z_cols] = StandardScaler().fit_transform(df[FEATURE_COLS])

    # cluster into pseudo-genres
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    df["pseudo_genre"] = km.fit_predict(df[z_cols])
    return df
