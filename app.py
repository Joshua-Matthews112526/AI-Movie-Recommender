import os

from flask import (
    Flask,
    redirect,
    render_template,
    request,
    session,
    url_for
)

from recommender import (
    compute_quality,
    filter_movies,
    load_features,
    load_movies
)

from preference_model import (
    score_movies,
    select_pair,
    set_quality_prior,
    should_stop_comparing,
    train_preference_model
)


app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "development-secret-key"
)


movies = load_movies()

features, feature_index = load_features()


# General-quality prior added by your partner.
set_quality_prior(
    compute_quality(movies),
    weight=1.0
)


@app.route("/")
def home():
    genres = sorted(
        {
            genre
            for genre_list
            in movies["genres"]
            for genre
            in genre_list
        }
    )

    return render_template(
        "index.html",
        genres=genres
    )


@app.route("/compare")
def compare():
    """
    Show two movies and ask the user which one
    they would rather watch.
    """

    # New recommendation session.
    if (
        "max_runtime" in request.args
        or "genre" in request.args
    ):

        max_runtime = request.args.get(
            "max_runtime",
            type=int
        )

        genre = request.args.get(
            "genre",
            default=""
        ).strip()

        session["filters"] = {
            "max_runtime": max_runtime,
            "genre": genre
        }

        session["history"] = []
        session["shown_movies"] = []
        session["seen"] = []

        # Prevent state from an old session
        # carrying into a new one.
        session.pop(
            "recommendation_confidence",
            None
        )

        session.pop(
            "stop_reason",
            None
        )

        session.pop(
            "skip_stop_once",
            None
        )

    filters = session.get(
        "filters",
        {}
    )

    candidates = filter_movies(
        movies,
        max_runtime=filters.get(
            "max_runtime"
        ),
        genre=filters.get(
            "genre",
            ""
        )
    )

    if len(candidates) < 2:

        return render_template(
            "compare.html",
            error=(
                "Not enough movies matched "
                "those filters."
            )
        )

    history = session.get(
        "history",
        []
    )

    model = train_preference_model(
        history,
        features,
        feature_index
    )

    # If the user clicked "Keep Comparing",
    # allow one extra comparison before checking
    # the stopping rule again.
    skip_stop_once = session.pop(
        "skip_stop_once",
        False
    )

    if not skip_stop_once:

        should_stop, confidence, stop_reason = (
            should_stop_comparing(
                candidates["id"].tolist(),
                history,
                model,
                features,
                feature_index
            )
        )

        if should_stop:

            session[
                "recommendation_confidence"
            ] = confidence

            session[
                "stop_reason"
            ] = stop_reason

            return redirect(
                url_for("recommendation")
            )

    shown_movies = session.get(
        "shown_movies",
        []
    )

    pair = select_pair(
        candidates["id"].tolist(),
        history,
        shown_movies,
        model,
        features,
        feature_index
    )

    if pair is None:

        return redirect(
            url_for("recommendation")
        )

    movie_a_id, movie_b_id = pair

    for movie_id in [
        movie_a_id,
        movie_b_id
    ]:

        if movie_id not in shown_movies:
            shown_movies.append(
                movie_id
            )

    session[
        "shown_movies"
    ] = shown_movies

    movie_a = candidates[
        candidates["id"]
        == movie_a_id
    ].iloc[0].to_dict()

    movie_b = candidates[
        candidates["id"]
        == movie_b_id
    ].iloc[0].to_dict()

    return render_template(
        "compare.html",
        movie_a=movie_a,
        movie_b=movie_b,
        comparison_count=len(history)
    )


@app.route(
    "/choose",
    methods=["POST"]
)
def choose():
    """
    Record one pairwise preference.
    """

    # Your response-time feature.
    decision_time_ms = request.form.get(
        "decision_time_ms",
        type=int,
        default=0
    )

    # Partner's single-form comparison design.
    movie_a_id = int(
        request.form["movie_a_id"]
    )

    movie_b_id = int(
        request.form["movie_b_id"]
    )

    winner_id = int(
        request.form["winner_id"]
    )

    loser_id = (
        movie_b_id
        if winner_id == movie_a_id
        else movie_a_id
    )

    history = session.get(
        "history",
        []
    )

    history.append(
        {
            "winner_id": winner_id,
            "loser_id": loser_id,
            "decision_time_ms":
                decision_time_ms
        }
    )

    session["history"] = history

    # Partner's seen/unseen tracking.
    seen = session.get(
        "seen",
        []
    )

    for movie_id in request.form.getlist(
        "seen"
    ):

        movie_id = int(movie_id)

        if movie_id not in seen:
            seen.append(movie_id)

    session["seen"] = seen

    return redirect(
        url_for("compare")
    )


@app.route("/recommendation")
def recommendation():
    """
    Rank the remaining candidate movies.
    """

    confidence = session.get(
        "recommendation_confidence"
    )

    stop_reason = session.get(
        "stop_reason"
    )

    history = session.get(
        "history",
        []
    )

    if not history:

        return redirect(
            url_for("home")
        )

    filters = session.get(
        "filters",
        {}
    )

    candidates = filter_movies(
        movies,
        max_runtime=filters.get(
            "max_runtime"
        ),
        genre=filters.get(
            "genre",
            ""
        )
    )

    model = train_preference_model(
        history,
        features,
        feature_index
    )

    if model is None:

        return redirect(
            url_for("compare")
        )

    scores = score_movies(
        candidates["id"].tolist(),
        model,
        features,
        feature_index
    )

    if not scores:

        return redirect(
            url_for("home")
        )

    shown_movies = set(
        session.get(
            "shown_movies",
            []
        )
    )

    seen = set(
        session.get(
            "seen",
            []
        )
    )

    picked_ids = {
        item["winner_id"]
        for item in history
    }

    # Recommendations should preferably be
    # movies the user has not already seen
    # during comparison.
    new_scores = [
        result
        for result in scores
        if result["id"]
        not in shown_movies
    ]

    # Movies the user selected during
    # pairwise comparisons.
    your_picks = []

    for result in scores:

        if (
            result["id"]
            not in picked_ids
        ):
            continue

        movie_match = candidates[
            candidates["id"]
            == result["id"]
        ]

        if movie_match.empty:
            continue

        movie = (
            movie_match
            .iloc[0]
            .to_dict()
        )

        movie[
            "preference_score"
        ] = result["score"]

        movie["seen"] = (
            result["id"]
            in seen
        )

        your_picks.append(
            movie
        )

    top_results = []

    for result in new_scores[:5]:

        movie_match = candidates[
            candidates["id"]
            == result["id"]
        ]

        if movie_match.empty:
            continue

        movie = (
            movie_match
            .iloc[0]
            .to_dict()
        )

        movie[
            "preference_score"
        ] = result["score"]

        top_results.append(
            movie
        )

    return render_template(
        "recommendation.html",
        movies=top_results,
        your_picks=your_picks,
        comparisons=len(history),
        confidence=confidence,
        stop_reason=stop_reason
    )


@app.route("/continue")
def continue_comparing():
    """
    Allow the user to continue even after
    the automatic stopping rule triggers.
    """

    session[
        "skip_stop_once"
    ] = True

    session.pop(
        "recommendation_confidence",
        None
    )

    session.pop(
        "stop_reason",
        None
    )

    return redirect(
        url_for("compare")
    )


@app.route("/restart")
def restart():
    session.clear()

    return redirect(
        url_for("home")
    )


if __name__ == "__main__":
    app.run(debug=True)