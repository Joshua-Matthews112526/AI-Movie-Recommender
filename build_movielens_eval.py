"""
Build a MovieLens evaluation set restricted to movies in our TMDB 5000 dataset.

Setup:
  1. Download ml-latest-small.zip from https://grouplens.org/datasets/movielens/latest/
  2. Unzip it into data/movielens/  (so you have data/movielens/ml-latest-small/ratings.csv)
  3. Run from the repo root:  python build_movielens_eval.py

Output:
  data/movielens_eval_ratings.csv  with columns userId, tmdbId, rating
"""
from pathlib import Path

import pandas as pd

DATA = Path("data")
ML_DIR = DATA / "movielens" / "ml-latest-small"
OUT = DATA / "movielens_eval_ratings.csv"
MIN_RATINGS = 40  # drop users with too few overlapping ratings to evaluate fairly


def main():
    # movie_feature_index.csv lists exactly the movies that have feature vectors
    tmdb = pd.read_csv(DATA / "movie_feature_index.csv")
    links = pd.read_csv(ML_DIR / "links.csv").dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)
    ratings = pd.read_csv(ML_DIR / "ratings.csv")

    # MovieLens movieId -> TMDB id, keep only movies that have feature vectors
    r = ratings.merge(links[["movieId", "tmdbId"]], on="movieId")
    r = r[r["tmdbId"].isin(tmdb["id"])]

    counts = r.groupby("userId").size()
    keep = counts[counts >= MIN_RATINGS].index
    r = r[r["userId"].isin(keep)][["userId", "tmdbId", "rating"]]

    r.to_csv(OUT, index=False)
    print(f"Users kept:      {r['userId'].nunique()}")
    print(f"Movies covered:  {r['tmdbId'].nunique()} of {len(tmdb)}")
    print(f"Ratings kept:    {len(r)}")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
