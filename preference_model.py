import numpy as np
from sklearn.linear_model import LogisticRegression



# ----------------------------------------------------------------------
# Quality prior
# ----------------------------------------------------------------------
# score = PRIOR_WEIGHT * quality + learned personal adjustment
#
# Every user starts from general movie quality (the same for everyone),
# and the logistic regression learns how this user differs from it.
# PRIOR_WEIGHT = 0 turns the prior off (the original behavior).

QUALITY = {}
PRIOR_WEIGHT = 0.0


def set_quality_prior(quality_by_id, weight):
    """
    Set the quality score per movie and how strongly it counts.
    """

    global QUALITY, PRIOR_WEIGHT

    QUALITY = quality_by_id
    PRIOR_WEIGHT = weight

def create_id_to_index(embedding_index):
    """
    Maps each TMDB movie ID to its row
    in the embedding matrix.
    """
    return {
        int(movie_id): index
        for index, movie_id
        in enumerate(embedding_index["id"])
    }


def train_preference_model(
    history,
    embeddings,
    embedding_index
):
    """
    Train a pairwise preference model.

    history should look like:

    [
        {
            "winner_id": 123,
            "loser_id": 456
        },
        ...
    ]
    """

    if not history:
        return None

    id_to_index = create_id_to_index(
        embedding_index
    )

    training_data = []
    labels = []

    for comparison in history:
        winner_id = comparison["winner_id"]
        loser_id = comparison["loser_id"]

        if (
            winner_id not in id_to_index
            or loser_id not in id_to_index
        ):
            continue

        winner_embedding = embeddings[
            id_to_index[winner_id]
        ]

        loser_embedding = embeddings[
            id_to_index[loser_id]
        ]

        # Difference between the movie the user preferred
        # and the movie they rejected.
        difference = (
            winner_embedding
            - loser_embedding
        )

        # Winner > Loser
        training_data.append(difference)
        labels.append(1)

        # Add the reverse example as well.
        # Loser < Winner
        training_data.append(-difference)
        labels.append(0)

    if len(training_data) < 2:
        return None

    X = np.array(training_data)
    y = np.array(labels)

    model = LogisticRegression(
        max_iter=1000
    )

    model.fit(X, y)

    return model


def score_movies(
    movie_ids,
    model,
    embeddings,
    embedding_index
):
    """
    Give movies a preference score based on
    what the model has learned.
    """

    id_to_index = create_id_to_index(
        embedding_index
    )

    results = []

    for movie_id in movie_ids:

        movie_id = int(movie_id)

        if movie_id not in id_to_index:
            continue

        embedding = embeddings[
            id_to_index[movie_id]
        ]

        # The learned logistic-regression weights
        # act as the user's current preference vector.
        score = np.dot(
            embedding,
            model.coef_[0]
        )
        score += PRIOR_WEIGHT * QUALITY.get(movie_id, 0.0)

        results.append(
            {
                "id": movie_id,
                "score": float(score)
            }
        )

    return sorted(
        results,
        key=lambda movie: movie["score"],
        reverse=True
    )

import random


def select_pair(
    movie_ids,
    history,
    shown_movies,
    model,
    features,
    feature_index
):
    """
    Select two movies for the user to compare.

    Before a model exists:
        Pick a random unseen pair.

    After training:
        Favor movies that:
        1. Score relatively well.
        2. Have similar predicted preference scores.
        3. Are not too similar to each other.

    This gives the user comparisons that are both
    relevant and informative.
    """

    shown_movies = {
        
        int(movie_id)
        for movie_id in shown_movies
    }

    unseen_movie_ids = {
        movie_id
        for movie_id in movie_ids
        if movie_id not in shown_movies
    }

    if len(unseen_movie_ids) >= 2:
        selection_pool = unseen_movie_ids
    else:
        selection_pool = movie_ids

    selection_pool = [
        int(movie_id)
        for movie_id in selection_pool
    ]

    if len(selection_pool) < 2:
        return None

    id_to_index = create_id_to_index(
        feature_index
    )

    compared_pairs = {
        frozenset(
            [
                int(item["winner_id"]),
                int(item["loser_id"])
            ]
        )
        for item in history
    }

    # ---------------------------------
    # No trained model yet
    # ---------------------------------

    if model is None:

        for _ in range(100):

            movie_a, movie_b = random.sample(
                selection_pool,
                2
            )

            pair = frozenset(
                [movie_a, movie_b]
            )

            if pair not in compared_pairs:
                return movie_a, movie_b

        return None

    # ---------------------------------
    # Score candidates
    # ---------------------------------

    ranked = score_movies(
        selection_pool,
        model,
        features,
        feature_index
    )

    # Only consider reasonably strong candidates.
    top_movies = ranked[:40]

    best_pair = None
    best_pair_score = float("-inf")

    for i in range(len(top_movies)):

        for j in range(i + 1, len(top_movies)):

            movie_a = top_movies[i]
            movie_b = top_movies[j]

            movie_a_id = movie_a["id"]
            movie_b_id = movie_b["id"]

            pair = frozenset(
                [
                    movie_a_id,
                    movie_b_id
                ]
            )

            if pair in compared_pairs:
                continue

            if (
                movie_a_id not in id_to_index
                or movie_b_id not in id_to_index
            ):
                continue

            # ---------------------------------
            # 1. Model uncertainty
            # ---------------------------------

            score_difference = abs(
                movie_a["score"]
                - movie_b["score"]
            )

            uncertainty = 1 / (
                1 + score_difference
            )

            # ---------------------------------
            # 2. Movie difference
            # ---------------------------------

            feature_a = features[
                id_to_index[movie_a_id]
            ]

            feature_b = features[
                id_to_index[movie_b_id]
            ]

            norm_a = np.linalg.norm(
                feature_a
            )

            norm_b = np.linalg.norm(
                feature_b
            )

            if norm_a == 0 or norm_b == 0:
                continue

            similarity = np.dot(
                feature_a,
                feature_b
            ) / (
                norm_a * norm_b
            )

            diversity = 1 - similarity

            # ---------------------------------
            # 3. Recommendation quality
            # ---------------------------------

            average_preference = (
                movie_a["score"]
                + movie_b["score"]
            ) / 2

            # ---------------------------------
            # Combined pair score
            # ---------------------------------

            pair_score = (
                0.50 * uncertainty
                + 0.30 * diversity
                + 0.20 * average_preference
            )

            if pair_score > best_pair_score:

                best_pair_score = pair_score

                best_pair = (
                    movie_a_id,
                    movie_b_id
                )

    return best_pair