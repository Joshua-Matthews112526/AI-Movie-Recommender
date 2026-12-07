"""
Offline evaluation of the pairwise movie recommender using real MovieLens users.

For each user:
  1. Split the movies they rated into a TRAIN pool (70%) and a TEST pool (30%).
  2. Simulate the app: pairs are drawn only from the train pool, and the
     simulated user "picks" whichever movie they actually rated higher
     (pairs with equal ratings are skipped, since they carry no preference).
  3. After 3, 5, 10 and 20 questions, rank the unseen TEST movies with the
     learned model and compare that ranking to the user's real ratings.

Metrics (averaged over users):
  NDCG@5    quality of the top 5 vs. the user's true ratings (1.0 = perfect)
  PairAcc   fraction of test pairs ordered correctly (0.5 = coin flip)

Compared against:
  random       random ranking
  popularity   TMDB popularity
  rating       TMDB vote_average
  smart pairs  the app's select_pair()  vs.  random pairs  (ablation)

Run from the repo root (after build_movielens_eval.py):
  python evaluate.py --name 02_block_equal                  # block weighting, equal weights
  python evaluate.py --raw --name 01_baseline_check         # original unweighted features
  python evaluate.py --w-plot 2 --name 03_plot_x2           # try other block weights
  python evaluate.py --users 50 --name quick_test           # quick run
Results are printed and saved to results/<name>.csv
"""
import argparse
import random
import time
from pathlib import Path
import preference_model

import numpy as np
import pandas as pd

from preference_model import score_movies, select_pair, set_quality_prior, train_from_ratings, train_preference_model
from recommender import BLOCK_WEIGHTS, NUMERIC_CLIP, compute_quality, load_features, load_movies

RATINGS_PATH = Path("data") / "movielens_eval_ratings.csv"
RESULTS_DIR = Path("results")
CHECKPOINTS = [3, 5, 10, 20]   # number of questions asked
TRAIN_FRACTION = 0.7
K = 5


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def ndcg_at_k(ranked_ids, true_ratings, k=K):
    """NDCG@k with the user's star rating as the gain."""
    gains = [true_ratings[m] for m in ranked_ids[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(true_ratings.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def pairwise_accuracy(scores, true_ratings):
    """Fraction of test pairs (with different ratings) ordered correctly."""
    ids = list(true_ratings)
    s = np.array([scores[m] for m in ids])
    r = np.array([true_ratings[m] for m in ids])
    ds = s[:, None] - s[None, :]
    dr = r[:, None] - r[None, :]
    mask = dr > 0                      # every unordered pair once, ties excluded
    if not mask.any():
        return np.nan
    correct = (ds[mask] > 0).sum() + 0.5 * (ds[mask] == 0).sum()
    return correct / mask.sum()


def evaluate_scores(scores, test_ratings):
    ranked = sorted(test_ratings, key=lambda m: scores[m], reverse=True)
    return ndcg_at_k(ranked, test_ratings), pairwise_accuracy(scores, test_ratings)


# ----------------------------------------------------------------------
# Pair selection strategies
# ----------------------------------------------------------------------

def random_pair(pool, history, shown):
    """Ablation: ignore the model and pick a random unseen pair."""
    shown = set(shown)
    unseen = [m for m in pool if m not in shown]
    candidates = unseen if len(unseen) >= 2 else pool
    if len(candidates) < 2:
        return None
    return tuple(random.sample(candidates, 2))


def smart_pair(pool, history, shown, model, features, feature_index):
    """The app's own pair selection."""
    return select_pair(pool, history, shown, model, features, feature_index)


# ----------------------------------------------------------------------
# Simulating one user
# ----------------------------------------------------------------------
def to_interest_scale(rating):
    """MovieLens 0.5-5 stars -> the app's whole-number 1-5 scale."""
    return min(5, max(1, int(rating + 0.5)))

def simulate_user(train_ratings, test_ratings, strategy, features, feature_index, feedback="binary", weighting="gap"):
    """Return {checkpoint: (ndcg, pair_acc)} for one user and one strategy.
    
    feedback="binary":  the user picks A or B (the original app).
    feedback="ratings": the user rates both movies 1-5."""

    pool = list(train_ratings)
    history, shown = [], []
    interest = {}
    model = None
    results = {}
    questions = 0

    while questions < max(CHECKPOINTS):
        if strategy == "smart":
            pair = smart_pair(pool, history, shown, model, features, feature_index)
        else:
            pair = random_pair(pool, history, shown)
        if pair is None:
            break

        a, b = int(pair[0]), int(pair[1])
        for m in (a, b):
            if m not in shown:
                shown.append(m)

        questions += 1

        if feedback == "ratings":
            # Simulated user rates both movies on the 1-5 scale.
            interest[a] = to_interest_scale(train_ratings[a])
            interest[b] = to_interest_scale(train_ratings[b])
            winner, loser = (a, b) if interest[a] >= interest[b] else (b, a)
            history.append({"winner_id": winner, "loser_id": loser})
            model = train_from_ratings(interest, features, feature_index, weighting)


        # Simulated user answers from their real ratings; ties give no signal.
        elif train_ratings[a] != train_ratings[b]:
            winner, loser = (a, b) if train_ratings[a] > train_ratings[b] else (b, a)
            history.append({"winner_id": winner, "loser_id": loser})
            model = train_preference_model(history, features, feature_index)

        if questions in CHECKPOINTS:
            if model is None:
                scores = {m: random.random() for m in test_ratings}
            else:
                scored = score_movies(list(test_ratings), model, features, feature_index)
                scores = {r["id"]: r["score"] for r in scored}
            results[questions] = evaluate_scores(scores, test_ratings)

    return results


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=None, help="limit number of users")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="evaluation_results",
                        help="output file name in results/ (no extension)")
    parser.add_argument("--raw", action="store_true",
                        help="original unweighted features (reproduces the baseline)")
    parser.add_argument("--w-plot", type=float, default=BLOCK_WEIGHTS["plot"])
    parser.add_argument("--w-genre", type=float, default=BLOCK_WEIGHTS["genre"])
    parser.add_argument("--w-numeric", type=float, default=BLOCK_WEIGHTS["numeric"])
    parser.add_argument("--C", type=float, default=1.0,
                        help="logistic regression regularization strength (smaller = stronger)")
    parser.add_argument("--w-cast", type=float, default=0.0,
                        help="cast block weight (0 = off)")
    parser.add_argument("--w-keywords", type=float, default=0.0,
                        help="keyword block weight (0 = off)")
    parser.add_argument("--feedback", choices=["binary", "ratings"], default="binary",
                        help="binary = pick A or B; ratings = rate both movies 1-5")
    parser.add_argument("--rating-weight", choices=["gap", "equal"], default="gap",
                        help="ratings mode: weight pairs by rating gap or equally")
    parser.add_argument("--prior", type=float, default=0.0,
                    help="quality prior weight (0 = off)")
    parser.add_argument("--clip", type=float, default=NUMERIC_CLIP,
                    help="cap extreme values at this many SDs (0 = no cap)")
    args = parser.parse_args()
    clip = args.clip if args.clip > 0 else None

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.raw:
        weights = {"plot": 1.0, "genre": 1.0, "numeric": 1.0}
        features, feature_index = load_features(weights=weights, equalize=False, clip=None)
        print("Features: raw (no block weighting)")
    else:
        weights = {"plot": args.w_plot, "genre": args.w_genre, "numeric": args.w_numeric}
        extra_weights = {"cast": args.w_cast, "keywords": args.w_keywords}
        features, feature_index = load_features(weights=weights, equalize=True, clip=clip,
                                                extra_weights=extra_weights)
        print(f"Features: block weighting, weights = {weights}")
        print(f"Extra blocks: {extra_weights}   feature columns: {features.shape[1]}")

    quality = compute_quality(load_movies(), clip=clip)
    set_quality_prior(quality, args.prior)
    preference_model.REG_C = args.C
    print(f"Regularization C: {args.C}")
    print(f"Quality prior weight: {args.prior}   feedback: {args.feedback}")
    movies = load_movies().set_index("id")
    ratings = pd.read_csv(RATINGS_PATH)

    available = set(feature_index["id"].astype(int))
    ratings = ratings[ratings["tmdbId"].isin(available)]

    user_ids = sorted(ratings["userId"].unique())
    if args.users:
        user_ids = user_ids[: args.users]

    rows = []
    start = time.time()

    for n, user_id in enumerate(user_ids, 1):
        user = ratings[ratings["userId"] == user_id]
        # MovieLens can contain duplicate links; keep each movie once.
        rated = user.groupby("tmdbId")["rating"].mean().to_dict()
        rated = {int(m): float(r) for m, r in rated.items()}

        ids = list(rated)
        # Each user gets their own fixed random seed, so every run uses
        # exactly the same train/test split, whatever happened for the
        # users before them. This makes runs directly comparable.
        random.seed(f"{args.seed}-{user_id}")
        random.shuffle(ids)
        cut = int(len(ids) * TRAIN_FRACTION)
        train = {m: rated[m] for m in ids[:cut]}
        test = {m: rated[m] for m in ids[cut:]}
        if len(test) < K or len(set(test.values())) < 2:
            continue

        # Baselines (do not depend on number of questions)
        baselines = {
            "random": {m: random.random() for m in test},
            "popularity": {m: movies.at[m, "popularity"] for m in test},
            "rating": {m: movies.at[m, "vote_average"] for m in test},
            "quality": {m: quality[m] for m in test},
        }
        for name, scores in baselines.items():
            ndcg, acc = evaluate_scores(scores, test)
            for q in CHECKPOINTS:
                rows.append((user_id, name, q, ndcg, acc))

        # The model, with both pair-selection strategies
        for strategy in ("smart", "random_pairs"):
            random.seed(f"{args.seed}-{user_id}-{strategy}")
            res = simulate_user(train, test, strategy, features, feature_index,
                                args.feedback, args.rating_weight)
            for q, (ndcg, acc) in res.items():
                rows.append((user_id, f"model ({strategy})", q, ndcg, acc))

        if n % 25 == 0:
            print(f"  {n}/{len(user_ids)} users  ({time.time() - start:.0f}s)")

    df = pd.DataFrame(rows, columns=["user", "method", "questions", "ndcg@5", "pair_acc"])

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.name}.csv"
    df.to_csv(out_path, index=False)

    summary = df.groupby(["method", "questions"])[["ndcg@5", "pair_acc"]].mean()
    ndcg_table = summary["ndcg@5"].unstack("questions")
    acc_table = summary["pair_acc"].unstack("questions")

    order = ["random", "popularity", "rating", "quality", "model (random_pairs)", "model (smart)"]
    order = [m for m in order if m in ndcg_table.index]

    print(f"\nUsers evaluated: {df['user'].nunique()}")
    print("\nNDCG@5 by number of questions asked (higher is better)")
    print(ndcg_table.loc[order].round(3).to_string())
    print("\nPairwise accuracy (0.5 = coin flip)")
    print(acc_table.loc[order].round(3).to_string())
    print(f"\nSaved per-user results to {out_path}")


if __name__ == "__main__":
    main()