import numpy as np
from sklearn.linear_model import LogisticRegression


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
    sample_weights = []

    for comparison in history:
        winner_id = comparison["winner_id"]
        loser_id = comparison["loser_id"]

        decision_time_ms = comparison.get(
            "decision_time_ms",
            10000
        )

        choice_weight = response_time_weight(
            decision_time_ms
        )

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
        sample_weights.append(choice_weight)

        # Add the reverse example as well.
        # Loser < Winner
        training_data.append(-difference)
        labels.append(0)
        sample_weights.append(choice_weight)

    if len(training_data) < 2:
        return None

    X = np.array(training_data)
    y = np.array(labels)

    weights = np.array(sample_weights)

    model = LogisticRegression(
        max_iter=1000
    )

    model.fit(X, y, sample_weight=weights)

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

def should_stop_comparing(
    movie_ids,
    history,
    model,
    features,
    feature_index,
    min_comparisons=5,
    max_comparisons=12,
    confidence_threshold=0.70
):
    """
    Decide whether the model has enough information
    to make a recommendation.

    Stop when:
    - The maximum number of comparisons is reached, OR
    - At least the minimum number of comparisons have
      been completed and the model is confident that
      its #1 movie is preferred over its #2 movie.
    """

    comparison_count = len(history)

    # Not enough information yet.
    if comparison_count < min_comparisons:
        return False, None, "minimum_not_reached"

    # Force a recommendation eventually.
    if comparison_count >= max_comparisons:
        return True, None, "maximum_reached"

    if model is None:
        return False, None, "no_model"

    ranked = score_movies(
        movie_ids,
        model,
        features,
        feature_index
    )

    if len(ranked) < 2:
        return True, None, "not_enough_candidates"

    top_movie_id = ranked[0]["id"]
    second_movie_id = ranked[1]["id"]

    id_to_index = create_id_to_index(
        feature_index
    )

    if (
        top_movie_id not in id_to_index
        or second_movie_id not in id_to_index
    ):
        return False, None, "missing_features"

    top_features = features[
        id_to_index[top_movie_id]
    ]

    second_features = features[
        id_to_index[second_movie_id]
    ]

    # Ask the pairwise model:
    # "How likely is movie #1 to be preferred
    # over movie #2?"
    difference = (
        top_features
        - second_features
    ).reshape(1, -1)

    confidence = model.predict_proba(
        difference
    )[0][1]

    if confidence >= confidence_threshold:
        return (
            True,
            float(confidence),
            "confidence_reached"
        )

    return (
        False,
        float(confidence),
        "keep_comparing"
    )

def response_time_weight(
    decision_time_ms
):
    """
    Convert decision time into a training weight.

    Faster decisions are treated as stronger
    preference signals.

    Extremely fast decisions are not boosted
    because they may be accidental clicks.
    """

    seconds = decision_time_ms / 1000

    if seconds < 1:
        return 1.0

    if seconds <= 4:
        return 1.5

    if seconds <= 8:
        return 1.3

    if seconds <= 15:
        return 1.0

    if seconds <= 30:
        return 0.8

    return 0.6