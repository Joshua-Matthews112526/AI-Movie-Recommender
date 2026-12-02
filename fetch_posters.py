import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from recommender import load_movies


DATA_DIR = Path(__file__).parent / "data"

POSTER_CACHE_PATH = (
    DATA_DIR / "movie_posters.csv"
)

TMDB_MOVIE_URL = (
    "https://api.themoviedb.org/3/movie"
)


def save_cache(cache):
    rows = [
        {
            "id": movie_id,
            "poster_path": poster_path
        }
        for movie_id, poster_path
        in cache.items()
    ]

    pd.DataFrame(rows).sort_values(
        "id"
    ).to_csv(
        POSTER_CACHE_PATH,
        index=False
    )


def fetch_posters():
    load_dotenv()

    token = os.getenv(
        "TMDB_READ_TOKEN"
    )

    if not token:
        raise RuntimeError(
            "TMDB_READ_TOKEN is missing from .env"
        )

    movies = load_movies()

    cache = {}

    if POSTER_CACHE_PATH.exists():
        existing = pd.read_csv(
            POSTER_CACHE_PATH,
            keep_default_na=False
        )

        cache = {
            int(row["id"]):
                row["poster_path"]
            for _, row
            in existing.iterrows()
        }

    headers = {
        "Authorization":
            f"Bearer {token}",

        "accept":
            "application/json"
    }

    session = requests.Session()

    session.headers.update(
        headers
    )

    movie_ids = (
        movies["id"]
        .astype(int)
        .tolist()
    )

    total = len(movie_ids)

    for index, movie_id in enumerate(
        movie_ids,
        start=1
    ):

        if movie_id in cache:
            continue

        try:
            response = session.get(
                f"{TMDB_MOVIE_URL}/{movie_id}",
                params={
                    "language": "en-US"
                },
                timeout=15
            )

            if response.status_code == 404:
                cache[movie_id] = ""

            else:
                response.raise_for_status()

                data = response.json()

                cache[movie_id] = (
                    data.get(
                        "poster_path"
                    )
                    or ""
                )

        except requests.RequestException as error:
            print(
                f"Failed on {movie_id}: "
                f"{error}"
            )

            continue

        if index % 50 == 0:
            save_cache(cache)

            print(
                f"Processed "
                f"{index}/{total}"
            )

        # Be polite to the API.
        time.sleep(0.05)

    save_cache(cache)

    print(
        "Poster cache complete."
    )

    print(
        f"Saved to: "
        f"{POSTER_CACHE_PATH}"
    )


if __name__ == "__main__":
    fetch_posters()