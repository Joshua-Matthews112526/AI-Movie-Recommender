import random

import numpy as np

from sklearn.linear_model import (
    LogisticRegression
)


# --------------------------------------------------
# Quality prior
# --------------------------------------------------

QUALITY = {}
PRIOR_WEIGHT = 0.0

# Regularization strength for the logistic regression.
# Smaller C = weights pulled harder toward zero (trust the
# prior more, fit the user's answers less). sklearn default: 1.0.
REG_C = 1.0

def set_quality_prior(
    quality_by_id,
    weight
):
    """
    Set the general quality score
    for each movie.
    """

    global QUALITY
    global PRIOR_WEIGHT

    QUALITY = quality_by_id
    PRIOR_WEIGHT = weight


def create_id_to_index(
    feature_index
):
    """
    Map TMDB movie IDs to rows in
    the feature matrix.
    """

    return {
        int(movie_id): index
        for index, movie_id
        in enumerate(
            feature_index["id"]
        )
    }


def response_time_weight(
    decision_time_ms
):
    """
    Faster decisions receive more weight
    because they may indicate a stronger
    preference.

    Extremely fast clicks are not boosted
    because they could be accidental.
    """

    seconds = (
        decision_time_ms
        / 1000
    )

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


def train_preference_model(
    history,
    features,
    feature_index
):
    """
    Train the pairwise preference model.
    """

    if not history:
        return None

    id_to_index = (
        create_id_to_index(
            feature_index
        )
    )

    training_data = []
    labels = []
    sample_weights = []

    for comparison in history:

        winner_id = int(
            comparison[
                "winner_id"
            ]
        )

        loser_id = int(
            comparison[
                "loser_id"
            ]
        )

        if (
            winner_id
            not in id_to_index
            or loser_id
            not in id_to_index
        ):
            continue

        decision_time_ms = (
            comparison.get(
                "decision_time_ms",
                10000
            )
        )

        choice_weight = (
            response_time_weight(
                decision_time_ms
            )
        )

        winner_features = features[
            id_to_index[
                winner_id
            ]
        ]

        loser_features = features[
            id_to_index[
                loser_id
            ]
        ]

        difference = (
            winner_features
            - loser_features
        )

        # Winner > loser
        training_data.append(
            difference
        )

        labels.append(1)

        sample_weights.append(
            choice_weight
        )

        # Reverse example
        training_data.append(
            -difference
        )

        labels.append(0)

        sample_weights.append(
            choice_weight
        )

    if len(training_data) < 2:
        return None

    X = np.array(
        training_data
    )

    y = np.array(
        labels
    )

    weights = np.array(
        sample_weights
    )

    model = LogisticRegression(
        C=REG_C,
        max_iter=1000
    )

    model.fit(
        X,
        y,
        sample_weight=weights
    )

    return model

def train_from_ratings(
    ratings,
    features,
    feature_index,
    weighting="gap"
):
    """
    Train the preference model from 1-5 interest ratings.

    ratings: {movie_id: rating} for every movie the user has rated.

    Because every rating is on the same scale, ANY two rated movies
    can be compared, not just the two shown together. Ten questions
    (20 rated movies) give up to 190 training pairs instead of 10.

    weighting:
        "gap"   - a 5 vs 1 counts more than a 4 vs 3
        "equal" - every pair counts the same
    Pairs with equal ratings carry no preference and are skipped.
    """

    id_to_index = create_id_to_index(
        feature_index
    )

    rated = [
        (int(movie_id), float(rating))
        for movie_id, rating in ratings.items()
        if int(movie_id) in id_to_index
    ]

    training_data = []
    labels = []
    sample_weights = []

    for i in range(len(rated)):

        for j in range(i + 1, len(rated)):

            id_i, rating_i = rated[i]
            id_j, rating_j = rated[j]

            gap = rating_i - rating_j

            if gap == 0:
                continue

            # Orient as (preferred - less preferred).
            if gap > 0:
                difference = (
                    features[id_to_index[id_i]]
                    - features[id_to_index[id_j]]
                )
            else:
                difference = (
                    features[id_to_index[id_j]]
                    - features[id_to_index[id_i]]
                )

            weight = (
                abs(gap)
                if weighting == "gap"
                else 1.0
            )

            training_data.append(difference)
            labels.append(1)
            sample_weights.append(weight)

            training_data.append(-difference)
            labels.append(0)
            sample_weights.append(weight)

    if len(training_data) < 2:
        return None

    model = LogisticRegression(
        max_iter=1000
    )

    model.fit(
        np.array(training_data),
        np.array(labels),
        sample_weight=np.array(sample_weights)
    )

    return model   

def score_movies(
    movie_ids,
    model,
    features,
    feature_index
):
    """
    Score movies using the learned personal
    preference plus the general quality prior.
    """

    id_to_index = (
        create_id_to_index(
            feature_index
        )
    )

    results = []

    for movie_id in movie_ids:

        movie_id = int(
            movie_id
        )

        if (
            movie_id
            not in id_to_index
        ):
            continue

        movie_features = features[
            id_to_index[
                movie_id
            ]
        ]

        personal_score = np.dot(
            movie_features,
            model.coef_[0]
        )

        quality_score = (
            PRIOR_WEIGHT
            * QUALITY.get(
                movie_id,
                0.0
            )
        )

        score = (
            personal_score
            + quality_score
        )

        results.append(
            {
                "id": movie_id,
                "score": float(
                    score
                )
            }
        )

    return sorted(
        results,
        key=lambda movie:
            movie["score"],
        reverse=True
    )


def select_pair(
    movie_ids,
    history,
    shown_movies,
    model,
    features,
    feature_index
):
    """
    Choose an informative pair.

    Priorities:
    1. Avoid repeated movies.
    2. Prefer uncertain comparisons.
    3. Prefer meaningfully different movies.
    4. Prefer reasonably strong candidates.
    """

    movie_ids = [
        int(movie_id)
        for movie_id
        in movie_ids
    ]

    shown_movies = {
        int(movie_id)
        for movie_id
        in shown_movies
    }

    unseen_movie_ids = [
        movie_id
        for movie_id
        in movie_ids
        if movie_id
        not in shown_movies
    ]

    if len(
        unseen_movie_ids
    ) >= 2:

        selection_pool = (
            unseen_movie_ids
        )

    else:

        selection_pool = (
            movie_ids
        )

    if len(selection_pool) < 2:
        return None

    id_to_index = (
        create_id_to_index(
            feature_index
        )
    )

    compared_pairs = {
        frozenset(
            [
                int(
                    item[
                        "winner_id"
                    ]
                ),
                int(
                    item[
                        "loser_id"
                    ]
                )
            ]
        )
        for item
        in history
    }

    # No trained model yet.
    if model is None:

        for _ in range(100):

            movie_a, movie_b = (
                random.sample(
                    selection_pool,
                    2
                )
            )

            pair = frozenset(
                [
                    movie_a,
                    movie_b
                ]
            )

            if (
                pair
                not in compared_pairs
            ):

                return (
                    movie_a,
                    movie_b
                )

        return None

    ranked = score_movies(
        selection_pool,
        model,
        features,
        feature_index
    )

    # Only search among reasonably
    # strong candidates.
    top_movies = ranked[:40]

    best_pair = None

    best_pair_score = (
        float("-inf")
    )

    for i in range(
        len(top_movies)
    ):

        for j in range(
            i + 1,
            len(top_movies)
        ):

            movie_a = (
                top_movies[i]
            )

            movie_b = (
                top_movies[j]
            )

            movie_a_id = (
                movie_a["id"]
            )

            movie_b_id = (
                movie_b["id"]
            )

            pair = frozenset(
                [
                    movie_a_id,
                    movie_b_id
                ]
            )

            if (
                pair
                in compared_pairs
            ):
                continue

            if (
                movie_a_id
                not in id_to_index
                or movie_b_id
                not in id_to_index
            ):
                continue

            # -------------------------
            # Model uncertainty
            # -------------------------

            score_difference = abs(
                movie_a["score"]
                - movie_b["score"]
            )

            uncertainty = (
                1
                / (
                    1
                    + score_difference
                )
            )

            # -------------------------
            # Movie diversity
            # -------------------------

            feature_a = features[
                id_to_index[
                    movie_a_id
                ]
            ]

            feature_b = features[
                id_to_index[
                    movie_b_id
                ]
            ]

            norm_a = np.linalg.norm(
                feature_a
            )

            norm_b = np.linalg.norm(
                feature_b
            )

            if (
                norm_a == 0
                or norm_b == 0
            ):
                continue

            similarity = np.dot(
                feature_a,
                feature_b
            ) / (
                norm_a
                * norm_b
            )

            diversity = (
                1
                - similarity
            )

            # -------------------------
            # Candidate quality
            # -------------------------

            average_preference = (
                movie_a["score"]
                + movie_b["score"]
            ) / 2

            pair_score = (
                0.50
                * uncertainty
                + 0.30
                * diversity
                + 0.20
                * average_preference
            )

            if (
                pair_score
                > best_pair_score
            ):

                best_pair_score = (
                    pair_score
                )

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
    Decide whether enough information has
    been collected to make a recommendation.
    """

    comparison_count = len(
        history
    )

    if (
        comparison_count
        < min_comparisons
    ):

        return (
            False,
            None,
            "minimum_not_reached"
        )

    if (
        comparison_count
        >= max_comparisons
    ):

        return (
            True,
            None,
            "maximum_reached"
        )

    if model is None:

        return (
            False,
            None,
            "no_model"
        )

    ranked = score_movies(
        movie_ids,
        model,
        features,
        feature_index
    )

    if len(ranked) < 2:

        return (
            True,
            None,
            "not_enough_candidates"
        )

    top_movie_id = (
        ranked[0]["id"]
    )

    second_movie_id = (
        ranked[1]["id"]
    )

    id_to_index = (
        create_id_to_index(
            feature_index
        )
    )

    if (
        top_movie_id
        not in id_to_index
        or second_movie_id
        not in id_to_index
    ):

        return (
            False,
            None,
            "missing_features"
        )

    top_features = features[
        id_to_index[
            top_movie_id
        ]
    ]

    second_features = features[
        id_to_index[
            second_movie_id
        ]
    ]

    feature_difference = (
        top_features
        - second_features
    )

    # Personal preference margin.
    personal_margin = float(
        np.dot(
            feature_difference,
            model.coef_[0]
        )
    )

    # Include partner's quality prior so
    # confidence uses the same scoring system
    # as the final ranking.
    quality_margin = (
        PRIOR_WEIGHT
        * (
            QUALITY.get(
                top_movie_id,
                0.0
            )
            - QUALITY.get(
                second_movie_id,
                0.0
            )
        )
    )

    combined_margin = (
        personal_margin
        + quality_margin
    )

    # Convert margin to a probability-like
    # confidence score.
    confidence = (
        1
        / (
            1
            + np.exp(
                -combined_margin
            )
        )
    )

    if (
        confidence
        >= confidence_threshold
    ):

        return (
            True,
            float(
                confidence
            ),
            "confidence_reached"
        )

    return (
        False,
        float(
            confidence
        ),
        "keep_comparing"
    )