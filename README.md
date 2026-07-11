# Netflix Movie Recommender

Production-ready Streamlit app for Netflix-style content recommendations built from the cleaned Kaggle catalog and pre-trained TF-IDF + SVD artifacts.

## Features

- Search titles by keyword or exact match
- Recommend by title using the saved cosine similarity matrix
- Recommend by profile using the notebook-compatible TF-IDF + SVD pipeline
- Filter by type, release year, rating, and duration
- Track recent searches and likes with local SQLite storage
- Netflix-inspired UI with a custom dark theme

## Project Structure

```text
movie-recommendation-system/
├── app.py
├── assets/
│   └── style.css
├── data/
│   └── netflix_catalog_clean.csv
├── model/
│   └── netflix_recommender_artifacts.pkl
├── notebook/
│   └── movie-recommendation-system.ipynb
├── .streamlit/
│   └── config.toml
└── requirements.txt
```

## Local Run

1. Install Python dependencies:

```bash
pip install -r requirements.txt
```

2. Start the app:

```bash
streamlit run app.py
```

## Streamlit Cloud Deployment

1. Push this repository to GitHub.
2. Create a new app in Streamlit Community Cloud and connect it to the GitHub repo.
3. Use `app.py` as the main file.
4. Streamlit Cloud will install dependencies from `requirements.txt` automatically.

### Important GitHub / Cloud Note

The recommender artifact at `model/netflix_recommender_artifacts.pkl` is approximately 606 MB. That is too large for a normal GitHub commit because GitHub has a 100 MB file limit per file.

For a proper GitHub publication, use one of these options before pushing:

- Store the artifact outside the repo and download it at startup from object storage or a release asset.
- Rebuild the deployment artifact so it does not include the full similarity matrix.
- Use Git LFS only if your deployment workflow explicitly supports fetching large binary files.

If you want the simplest Streamlit Cloud setup, the recommended path is to keep the source code in GitHub and host the large pickle externally.

### Streamlit Cloud Artifact Setup

This app looks for the model artifact in `model/netflix_recommender_artifacts.pkl` first. If it is missing, it downloads the file from the URL stored in `NETFLIX_RECOMMENDER_ARTIFACT_URL`.

Set that value in Streamlit Cloud secrets or as an environment variable, for example:

```toml
NETFLIX_RECOMMENDER_ARTIFACT_URL = "https://your-host.example.com/netflix_recommender_artifacts.pkl"
```

## SQLite Storage

The app creates `recommender.db` next to `app.py` at runtime. This file stores only search history and likes for the current environment and should not be committed.

## Data Notes

- The app uses the cleaned Kaggle Netflix catalog in `data/netflix_catalog_clean.csv`.
- Duration is interpreted as minutes for movies and seasons for TV shows.
- The profile recommender reproduces the notebook text preprocessing with NLTK stemmer and stopword filtering.

## Environment

- Python 3.10 or newer recommended
- Streamlit 1.59+
- scikit-learn 1.6+ compatible runtime

## Troubleshooting

- If the app fails to load NLTK stopwords on first run, allow it to download once.
- If you see scikit-learn version warnings when unpickling the artifact, the app can still run, but matching the training version is preferred.
- If you plan to publish on GitHub, make sure generated files such as `recommender.db` are not committed.