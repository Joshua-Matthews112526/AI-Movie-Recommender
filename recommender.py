from pathlib import Path
import ast

import pandas as pd

import numpy as np


DATA_PATH = (
    Path(__file__).parent
    / "data"
    / "tmdb_5000_movies.csv"
)

EMBEDDING_PATH = (
    Path(__file__).parent
    / "data"
    / "movie_embeddings.npy"
)

INDEX_PATH = (
    Path(__file__).parent
    / "data"
    / "movie_embedding_index.csv"
)

FEATURE_PATH = (
    Path(__file__).parent
    / "data"
    / "movie_features.npy"
)

FEATURE_INDEX_PATH = (
    Path(__file__).parent
    / "data"
    / "movie_feature_index.csv"
)

POSTER_CACHE_PATH = (
    Path(__file__).parent
    / "data"
    / "movie_posters.csv"
)

TMDB_IMAGE_BASE = (
    "https://image.tmdb.org/t/p/w500"
)


def parse_names(value):
    """
    Convert TMDB JSON-style columns into a simple list of names.

    Example:
    [{"id": 28, "name": "Action"},
     {"id": 12, "name": "Adventure"}]

    becomes:

    ["Action", "Adventure"]
    """

    try:
        items = ast.literal_eval(value)

        return [
            item["name"]
            for item in items
            if "name" in item
        ]

    except (ValueError, SyntaxError, TypeError):
        return []


def load_movies():
    """
    Load and clean the TMDB movie dataset.
    """

    movies = pd.read_csv(DATA_PATH)

    # Keep only the columns useful to our project.
    movies = movies[
        [
            "id",
            "title",
            "genres",
            "runtime",
            "release_date",
            "vote_average",
            "vote_count",
            "popularity",
            "overview",
        ]
    ].copy()

    # Convert genres from TMDB JSON text into Python lists.
    movies["genres"] = movies["genres"].apply(parse_names)

    # Convert release date into a year.
    movies["release_date"] = pd.to_datetime(
        movies["release_date"],
        errors="coerce"
    )

    movies["year"] = movies[
        "release_date"
    ].dt.year

    # Remove movies that are missing important information.
    movies = movies.dropna(
        subset=[
            "title",
            "runtime",
            "overview",
        ]
    )

    # Remove movies with invalid runtimes.
    movies = movies[
        movies["runtime"] > 0
    ]

    # Make runtime an integer.
    movies["runtime"] = movies[
        "runtime"
    ].astype(int)

    # ----------------------------
    # Poster metadata
    # ----------------------------

    movies["poster_url"] = None

    if POSTER_CACHE_PATH.exists():

        posters = pd.read_csv(
            POSTER_CACHE_PATH,
            keep_default_na=False
        )

        posters["id"] = (
            posters["id"]
            .astype(int)
        )

        movies["id"] = (
            movies["id"]
            .astype(int)
        )

        movies = movies.merge(
            posters[
                [
                    "id",
                    "poster_path"
                ]
            ],
            on="id",
            how="left"
        )

        movies["poster_url"] = (
            movies["poster_path"]
            .apply(
                lambda path:
                    (
                        TMDB_IMAGE_BASE
                        + path
                    )
                    if isinstance(
                        path,
                        str
                    )
                    and path
                    else None
            )
        )

    return movies


def filter_movies(
    movies,
    max_runtime=None,
    genre=None
):
    """
    Apply hard user constraints before ML ranking.
    """

    filtered = movies.copy()

    if max_runtime is not None:
        filtered = filtered[
            filtered["runtime"] <= max_runtime
        ]

    if genre:
        filtered = filtered[
            filtered["genres"].apply(
                lambda genres:
                genre.lower()
                in [
                    g.lower()
                    for g in genres
                ]
            )
        ]

    # Temporary ranking.
    # This will eventually be replaced with ML scoring.
    filtered = filtered.sort_values(
        by="vote_average",
        ascending=False
    )

    return filtered

def load_embeddings():
    """
    Load the saved movie embeddings and their index.
    """

    embeddings = np.load(EMBEDDING_PATH)

    embedding_index = pd.read_csv(INDEX_PATH)

    return embeddings, embedding_index


def find_similar_movies(
    movie_title,
    movies,
    embeddings,
    embedding_index,
    num_results=5
):
    """
    Find movies with plot embeddings most similar
    to the selected movie.
    """

    matches = embedding_index[
        embedding_index["title"].str.lower()
        == movie_title.lower()
    ]

    if matches.empty:
        return []

    movie_index = matches.index[0]

    selected_embedding = embeddings[movie_index]

    # Embeddings were normalized when generated,
    # so the dot product acts as cosine similarity.
    similarities = embeddings @ selected_embedding

    # Sort from highest similarity to lowest.
    ranked_indices = np.argsort(
        similarities
    )[::-1]

    results = []

    for index in ranked_indices:

        # Skip the movie itself.
        if index == movie_index:
            continue

        movie_id = embedding_index.iloc[index]["id"]

        movie_match = movies[
            movies["id"] == movie_id
        ]

        if movie_match.empty:
            continue

        movie = movie_match.iloc[0].to_dict()

        movie["similarity"] = float(
            similarities[index]
        )

        results.append(movie)

        if len(results) >= num_results:
            break

    return results

# ----------------------------------------------------------------------
# Block weighting
# ----------------------------------------------------------------------
#
# The feature matrix built by prepare_features.py is three blocks glued
# together, in this order:
#
#   [ plot embedding (384) | genre flags (~20) | runtime, year, rating (3) ]
#
# Left raw, the blocks are on very different scales, so the genre and
# numeric blocks dominate the model's similarity math and the plot
# embedding barely counts. Block weighting fixes that in two steps:
#
#   1. Equalize: rescale each block so its total variance is 1. Every
#      block then starts with the same overall influence.
#   2. Weight: multiply each block by a tunable knob (BLOCK_WEIGHTS).
#
# This runs at load time, so the saved .npy file never changes and new
# weights can be tried without regenerating anything.

PLOT_DIMS = 384      # all-MiniLM-L6-v2 embedding size
NUMERIC_DIMS = 3     # runtime, year, vote_average (last 3 columns)

# Starting point: equal influence. evaluate.py is used to tune these.
BLOCK_WEIGHTS = {
    "plot": 1.0,
    "genre": 1.0,
    "numeric": 1.0,
}

# Cap extreme values at this many standard deviations, so a few outlier
# movies can't dominate every user's results (e.g. LOTR's 3-4 SD runtime,
# or The Dark Knight's 3.8 SD quality score). None = no cap.
NUMERIC_CLIP = None

def block_slices(num_columns):
    """
    Column ranges of each block in the feature matrix.
    """

    genre_dims = num_columns - PLOT_DIMS - NUMERIC_DIMS

    if genre_dims <= 0:
        raise ValueError(
            f"Feature matrix has {num_columns} columns; expected "
            f"{PLOT_DIMS} plot + genres + {NUMERIC_DIMS} numeric."
        )

    return {
        "plot": slice(0, PLOT_DIMS),
        "genre": slice(PLOT_DIMS, PLOT_DIMS + genre_dims),
        "numeric": slice(PLOT_DIMS + genre_dims, num_columns),
    }


def apply_block_weights(features, weights=None, equalize=True, clip=NUMERIC_CLIP):
    """
    Return a rescaled copy of the feature matrix.

    equalize: divide each block by its total standard deviation, so
              every block has total variance 1 before weighting.
    weights:  dict of block name -> multiplier (defaults to BLOCK_WEIGHTS).
    """

    if weights is None:
        weights = BLOCK_WEIGHTS

    weighted = features.astype(float).copy()

    for name, cols in block_slices(features.shape[1]).items():

        block = weighted[:, cols]
        
        # Cap outliers in runtime / year / rating before rescaling.
        if name == "numeric" and clip is not None:
            block = np.clip(block, -clip, clip)

        if equalize:
            # Total variance = sum of the variances of the block's columns.
            total_std = np.sqrt(block.var(axis=0).sum())

            if total_std > 0:
                block = block / total_std

        weighted[:, cols] = block * weights.get(name, 1.0)

    return weighted

# Optional extra blocks built by prepare_cast_keywords.py.
# 0 = off. They are appended after the main blocks, so the
# plot | genre | numeric layout above is unchanged.
CAST_KEYWORDS_PATH = (
    Path(__file__).parent
    / "data"
    / "movie_cast_keywords.npz"
)

EXTRA_WEIGHTS = {
    "cast": 0.0,
    "keywords": 0.0,
}


def append_extra_blocks(features, feature_index, extra_weights):
    """
    Add the cast and keyword blocks to the feature matrix, each
    equalized to total variance 1 and then multiplied by its weight.
    Blocks with weight 0 are left out entirely.
    """

    active = {
        name: weight
        for name, weight in extra_weights.items()
        if weight
    }

    if not active:
        return features

    extra = np.load(CAST_KEYWORDS_PATH)

    # Safety check: rows must line up with the feature index.
    if not np.array_equal(
        extra["ids"],
        feature_index["id"].astype(int).to_numpy()
    ):
        raise ValueError(
            "movie_cast_keywords.npz is out of date: "
            "re-run prepare_cast_keywords.py"
        )

    blocks = [features]

    for name, weight in active.items():

        block = extra[name].astype(float)

        total_std = np.sqrt(block.var(axis=0).sum())

        if total_std > 0:
            block = block / total_std

        blocks.append(block * weight)

    return np.hstack(blocks)

def load_features(weights=None, equalize=True, clip=NUMERIC_CLIP, extra_weights=None):
    """
    Load the combined ML feature matrix with block weighting applied.

    load_features(equalize=False, weights={"plot": 1, "genre": 1, "numeric": 1})
    reproduces the original, unweighted features.
    """

    features = np.load(
        FEATURE_PATH
    )

    features = apply_block_weights(
        features,
        weights=weights,
        equalize=equalize,
        clip=clip
    )

    feature_index = pd.read_csv(
        FEATURE_INDEX_PATH
    )

    features = append_extra_blocks(
        features,
        feature_index,
        EXTRA_WEIGHTS if extra_weights is None else extra_weights
    )

    return features, feature_index

def compute_quality(movies, min_votes_quantile=0.5, clip=NUMERIC_CLIP):
    """
    General movie quality: a Bayesian-average rating (the "weighted
    rating" IMDb uses), standardized to mean 0 and std 1.

    Movies with few votes are pulled toward the overall average, so a
    9.5 from 3 votes doesn't outrank an 8.5 from 10,000 votes.

    Returns {tmdb_id: quality score}.
    """

    votes = movies["vote_count"].astype(float)
    rating = movies["vote_average"].astype(float)

    overall_mean = rating.mean()
    min_votes = votes.quantile(min_votes_quantile)

    weighted = (
        votes / (votes + min_votes) * rating
        + min_votes / (votes + min_votes) * overall_mean
    )

    quality = (weighted - weighted.mean()) / weighted.std()

    # Cap the quality boost so a few top-rated classics can't take
    # every top-5 spot before the user has answered much.
    if clip is not None:
        quality = quality.clip(-clip, clip)

    return dict(zip(movies["id"].astype(int), quality))