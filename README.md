# AI Movie Recommender

A Flask-based movie recommendation system that learns user preferences through pairwise movie comparisons.

## Features

- Filter movies by genre and runtime
- Compare two movies and choose which you prefer
- Learns preferences using pairwise logistic regression
- Uses plot embeddings, genre, numeric features, and a quality prior
- Weights faster decisions slightly higher as a confidence signal
- Stops early when recommendation confidence is high enough
- Displays ranked movie recommendations with posters
- Tracks seen movies to avoid repeating them as new recommendations

## Technologies

- Python
- Flask
- Pandas / NumPy
- scikit-learn
- Sentence Transformers
- TMDB 5000 Movie Dataset
- MovieLens evaluation data

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python app.py
```

Open the local Flask address shown in the terminal.

## Main Files

- app.py — Flask routes and application flow
- recommender.py — movie loading, filtering, and feature handling
- preference_model.py — preference learning, scoring, and pair selection
- prepare_embeddings.py — generates plot embeddings
- prepare_features.py — builds movie feature vectors
- evaluate.py — evaluates the recommender against baseline methods

## Note

This project uses the TMDB API for movie poster information but is not endorsed or certified by TMDB.
