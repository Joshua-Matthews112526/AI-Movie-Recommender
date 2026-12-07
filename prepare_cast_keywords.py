"""
Build cast and keyword feature blocks for every movie in the feature index.

Cast block:     top-5 billed actors + director(s)
Keyword block:  TMDB plot keywords (e.g. "time travel", "heist", "dystopia")

Each is first a yes/no table (movie x person, movie x keyword), keeping
only names that appear in enough movies to be learnable. TF-IDF then
down-weights very common names, and TruncatedSVD compresses each table
to a few dozen numbers per movie, so movies with overlapping casts or
themes end up close together even when they share no exact name.

Output: data/movie_cast_keywords.npz with arrays "cast" and "keywords",
in the same row order as data/movie_feature_index.csv.

Run from the repo root:  python prepare_cast_keywords.py
"""
import ast
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

DATA_DIR = Path(__file__).parent / "data"
FEATURE_INDEX_PATH = DATA_DIR / "movie_feature_index.csv"
OUTPUT_PATH = DATA_DIR / "movie_cast_keywords.npz"

TOP_BILLED = 5           # actors per movie to use
MIN_PERSON_MOVIES = 5    # keep actors/directors in at least this many movies
MIN_KEYWORD_MOVIES = 10  # keep keywords used by at least this many movies
DIMS = 32                # numbers per movie in each block
SEED = 42


def parse(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError):
        return []


def load_credits():
    """Read tmdb_5000_credits.csv from data/ or from inside data/archive.zip."""
    path = DATA_DIR / "tmdb_5000_credits.csv"
    if path.exists():
        return pd.read_csv(path)
    with zipfile.ZipFile(DATA_DIR / "archive.zip") as archive:
        with archive.open("tmdb_5000_credits.csv") as f:
            return pd.read_csv(f)


def build_block(names_per_movie, min_movies, label):
    """Yes/no table -> TF-IDF -> SVD with DIMS components."""
    counts = Counter(name for names in names_per_movie for name in set(names))
    vocab = sorted(name for name, c in counts.items() if c >= min_movies)
    column = {name: i for i, name in enumerate(vocab)}

    rows, cols = [], []
    for r, names in enumerate(names_per_movie):
        for name in set(names):
            if name in column:
                rows.append(r)
                cols.append(column[name])

    table = csr_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=(len(names_per_movie), len(vocab)),
    )

    weighted = TfidfTransformer().fit_transform(table)
    svd = TruncatedSVD(n_components=DIMS, random_state=SEED)
    block = svd.fit_transform(weighted)

    covered = (table.sum(axis=1) > 0).sum()
    print(f"{label}: {len(vocab)} names kept, "
          f"{covered}/{len(names_per_movie)} movies have at least one, "
          f"{svd.explained_variance_ratio_.sum():.0%} of variance in {DIMS} dims")
    return block.astype(np.float32)


def main():
    index = pd.read_csv(FEATURE_INDEX_PATH)
    ids = index["id"].astype(int).tolist()

    credits = load_credits().set_index("movie_id")
    movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv").set_index("id")

    cast_names = []
    keyword_names = []
    for movie_id in ids:
        people = []
        if movie_id in credits.index:
            cast = parse(credits.at[movie_id, "cast"])
            people += [p["name"] for p in cast if p.get("order", 99) < TOP_BILLED]
            crew = parse(credits.at[movie_id, "crew"])
            people += ["director: " + p["name"] for p in crew if p.get("job") == "Director"]
        cast_names.append(people)

        words = []
        if movie_id in movies.index:
            words = [k["name"] for k in parse(movies.at[movie_id, "keywords"])]
        keyword_names.append(words)

    cast = build_block(cast_names, MIN_PERSON_MOVIES, "Cast")
    keywords = build_block(keyword_names, MIN_KEYWORD_MOVIES, "Keywords")

    np.savez(OUTPUT_PATH, cast=cast, keywords=keywords, ids=np.array(ids))
    print(f"Saved {OUTPUT_PATH}  (cast {cast.shape}, keywords {keywords.shape})")


if __name__ == "__main__":
    main()