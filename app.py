from __future__ import annotations

import html
import json
import os
import pickle
import re
import sqlite3
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sklearn.exceptions import InconsistentVersionWarning
except Exception:  # pragma: no cover - fallback for older/newer sklearn builds
    InconsistentVersionWarning = Warning  # type: ignore[assignment]

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "netflix_recommender_artifacts.pkl"
DB_PATH = APP_DIR / "recommender.db"
CSS_PATH = APP_DIR / "assets" / "style.css"
MODEL_URL_ENV = "NETFLIX_RECOMMENDER_ARTIFACT_URL"


def ensure_stopwords() -> set[str]:
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))


STEMMER = SnowballStemmer("english")
STOP_WORDS = ensure_stopwords()


def _to_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def clean_text(text: Any) -> str:
    raw_text = _to_text(text).lower()
    raw_text = re.sub(r"[^a-z0-9\s]", " ", raw_text)
    tokens = []
    for token in raw_text.split():
        if token and token not in STOP_WORDS:
            tokens.append(STEMMER.stem(token))
    return " ".join(tokens)


def clean_list_field(text: Any, sep: str = ",") -> str:
    raw_text = _to_text(text)
    if not raw_text:
        return ""
    values = []
    for item in raw_text.split(sep):
        normalized = item.strip().lower().replace(" ", "")
        if normalized:
            values.append(normalized)
    return " ".join(values)


def split_terms(value: Any) -> list[str]:
    raw_text = _to_text(value)
    if not raw_text:
        return []
    return [part.strip() for part in re.split(r"[,/|;]+", raw_text) if part.strip()]


def parse_duration(duration_str: Any) -> tuple[int | None, str | None]:
    raw_text = _to_text(duration_str).strip()
    if not raw_text:
        return None, None
    match = re.match(r"^(\d+)\s*(min|mins|minute|minutes|season|seasons)$", raw_text, re.I)
    if not match:
        return None, None
    value = int(match.group(1))
    unit = match.group(2).lower()
    if unit.startswith("min") or unit.startswith("minute"):
        return value, "min"
    return value, "season"


def format_duration(value: int | None, unit: str | None) -> str:
    if value is None or not unit:
        return "Unknown"
    if unit == "min":
        return f"{value} min"
    return f"{value} Season{'s' if value != 1 else ''}"


def load_css() -> str:
    if CSS_PATH.exists():
        return CSS_PATH.read_text(encoding="utf-8")
    return ""


def resolve_model_path() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH

    model_url = st.secrets.get("NETFLIX_RECOMMENDER_ARTIFACT_URL", None) if hasattr(st, "secrets") else None
    if not model_url:
        model_url = st.secrets.get("artifact_url", None) if hasattr(st, "secrets") else None
    if not model_url:
        model_url = os.environ.get(MODEL_URL_ENV)

    if not model_url:
        raise FileNotFoundError(
            "Missing model artifact. Place netflix_recommender_artifacts.pkl in model/ or set NETFLIX_RECOMMENDER_ARTIFACT_URL."
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(model_url, MODEL_PATH)
    return MODEL_PATH


@st.cache_resource(show_spinner=False)
def load_artifacts(model_path_str: str | None = None) -> dict[str, Any]:
    warnings.simplefilter("ignore", InconsistentVersionWarning)
    if model_path_str is None:
        model_path_str = str(resolve_model_path())
    with open(model_path_str, "rb") as handle:
        artifacts = pickle.load(handle)

    dataframe = artifacts["dataframe"].copy()
    dataframe["title"] = dataframe["title"].fillna("").astype(str)
    dataframe["type"] = dataframe["type"].fillna("").astype(str)
    dataframe["rating"] = dataframe["rating"].fillna("").astype(str)
    dataframe["listed_in"] = dataframe["listed_in"].fillna("").astype(str)
    dataframe["description"] = dataframe["description"].fillna("").astype(str)
    dataframe["director"] = dataframe["director"].fillna("").astype(str)
    dataframe["cast"] = dataframe["cast"].fillna("").astype(str)
    dataframe["country"] = dataframe["country"].fillna("").astype(str)
    dataframe["release_year"] = pd.to_numeric(dataframe["release_year"], errors="coerce").fillna(0).astype(int)

    soup_parts = []
    for _, row in dataframe.iterrows():
        parts = [
            clean_list_field(row["listed_in"]),
            clean_list_field(row["listed_in"]),
            clean_text(row["description"]),
            clean_list_field(row["cast"]),
            clean_list_field(row["cast"]),
            clean_list_field(row["director"]),
            clean_list_field(row["country"]),
        ]
        soup_parts.append(" ".join(part for part in parts if part))

    dataframe["soup"] = soup_parts
    dataframe[["duration_value", "duration_unit"]] = dataframe["duration"].apply(
        lambda value: pd.Series(parse_duration(value))
    )
    dataframe["duration_value"] = pd.to_numeric(dataframe["duration_value"], errors="coerce")
    dataframe["duration_unit"] = dataframe["duration_unit"].fillna("")

    tfidf_vectorizer = artifacts["tfidf_vectorizer"]
    svd_transformer = artifacts["svd_transformer"]
    tfidf_reduced = svd_transformer.transform(tfidf_vectorizer.transform(dataframe["soup"]))
    title_to_index = artifacts["title_to_index"]
    idx_to_title = {index: title for title, index in title_to_index.items()}

    return {
        "dataframe": dataframe,
        "tfidf_vectorizer": tfidf_vectorizer,
        "svd_transformer": svd_transformer,
        "tfidf_reduced": tfidf_reduced,
        "cosine_similarity_matrix": artifacts["cosine_similarity_matrix"],
        "title_to_index": title_to_index,
        "idx_to_title": idx_to_title,
    }


def search_titles(query: str, dataframe: pd.DataFrame, limit: int = 20) -> pd.DataFrame:
    query = _to_text(query).strip().lower()
    if not query:
        return dataframe[["title", "type", "release_year", "rating", "listed_in"]].head(limit)
    matches = dataframe[dataframe["title"].str.lower().str.contains(query, na=False)]
    if matches.empty:
        return matches
    matches = matches.copy()
    startswith_mask = matches["title"].str.lower().str.startswith(query, na=False)
    matches["_rank"] = np.where(startswith_mask, 0, 1)
    matches = matches.sort_values(["_rank", "release_year", "title"], ascending=[True, False, True])
    return matches[["title", "type", "release_year", "rating", "listed_in"]].head(limit)


def resolve_title(query: str, dataframe: pd.DataFrame, title_to_index: dict[str, int]) -> tuple[str | None, int | None]:
    normalized = _to_text(query).strip().lower()
    if not normalized:
        return None, None
    exact_map = {title.lower(): title for title in title_to_index}
    if normalized in exact_map:
        title = exact_map[normalized]
        return title, title_to_index[title]
    matches = search_titles(normalized, dataframe, limit=1)
    if matches.empty:
        return None, None
    title = matches.iloc[0]["title"]
    return title, title_to_index.get(title)


def _row_matches_filters(row: pd.Series, filters: dict[str, Any]) -> bool:
    type_filter = filters.get("type_filter")
    if type_filter and type_filter != "All" and row["type"] != type_filter:
        return False

    year_min, year_max = filters.get("year_range", (None, None))
    if year_min is not None and int(row["release_year"]) < int(year_min):
        return False
    if year_max is not None and int(row["release_year"]) > int(year_max):
        return False

    ratings = filters.get("ratings") or []
    if ratings and row["rating"] not in ratings:
        return False

    movie_range = filters.get("movie_duration_range")
    season_range = filters.get("season_range")
    duration_value = row.get("duration_value")
    if row["type"] == "Movie" and movie_range and duration_value is not None:
        low, high = movie_range
        if not (low <= int(duration_value) <= high):
            return False
    if row["type"] == "TV Show" and season_range and duration_value is not None:
        low, high = season_range
        if not (low <= int(duration_value) <= high):
            return False

    return True


def _build_recommendation_frame(dataframe: pd.DataFrame, indices: Iterable[int], scores: np.ndarray) -> pd.DataFrame:
    selected = dataframe.iloc[list(indices)].copy()
    selected["similarity_score"] = scores[list(indices)]
    selected = selected.sort_values("similarity_score", ascending=False)
    return selected[[
        "title",
        "type",
        "release_year",
        "rating",
        "duration",
        "duration_value",
        "duration_unit",
        "listed_in",
        "description",
        "director",
        "cast",
        "country",
        "similarity_score",
    ]]


def get_recommendations(title: str, n: int, filters: dict[str, Any], artifacts: dict[str, Any]) -> tuple[str | None, pd.DataFrame]:
    dataframe = artifacts["dataframe"]
    title_to_index = artifacts["title_to_index"]
    cosine_matrix = artifacts["cosine_similarity_matrix"]

    resolved_title, source_idx = resolve_title(title, dataframe, title_to_index)
    if source_idx is None:
        return None, pd.DataFrame()

    similarities = cosine_matrix[source_idx]
    sorted_indices = np.argsort(similarities)[::-1]
    filtered_indices = []

    for index in sorted_indices:
        if index == source_idx:
            continue
        row = dataframe.iloc[index]
        if _row_matches_filters(row, filters):
            filtered_indices.append(index)
        if len(filtered_indices) >= max(n, 1):
            break

    if not filtered_indices:
        return resolved_title, pd.DataFrame()

    recs = _build_recommendation_frame(dataframe, filtered_indices, similarities)
    return resolved_title, recs.head(n)


def _prepare_profile_query(genres: list[str], cast: list[str], directors: list[str]) -> str:
    tokens: list[str] = []
    tokens.extend(genres * 3)
    tokens.extend(cast * 2)
    tokens.extend(directors * 2)
    raw_profile = " ".join(tokens)
    return f"{clean_text(raw_profile)} {clean_list_field(raw_profile)}".strip()


def get_profile_recs(
    genres: list[str],
    cast: list[str],
    directors: list[str],
    n: int,
    filters: dict[str, Any],
    artifacts: dict[str, Any],
) -> pd.DataFrame:
    dataframe = artifacts["dataframe"]
    tfidf_vectorizer = artifacts["tfidf_vectorizer"]
    svd_transformer = artifacts["svd_transformer"]
    tfidf_reduced = artifacts["tfidf_reduced"]

    profile_query = _prepare_profile_query(genres, cast, directors)
    if not profile_query:
        return pd.DataFrame()

    profile_reduced = svd_transformer.transform(tfidf_vectorizer.transform([profile_query]))
    similarities = cosine_similarity(profile_reduced, tfidf_reduced)[0]
    ranked_indices = np.argsort(similarities)[::-1]

    selected_indices = []
    for index in ranked_indices:
        row = dataframe.iloc[index]
        if _row_matches_filters(row, filters):
            selected_indices.append(index)
        if len(selected_indices) >= max(n, 1):
            break

    if not selected_indices:
        return pd.DataFrame()

    recs = _build_recommendation_frame(dataframe, selected_indices, similarities)
    return recs.head(n)


def explain_rec(source_idx: int, rec_idx: int, dataframe: pd.DataFrame) -> dict[str, list[str]]:
    source_row = dataframe.iloc[source_idx]
    rec_row = dataframe.iloc[rec_idx]

    def shared(source_value: Any, rec_value: Any) -> list[str]:
        source_terms = {term.lower().strip() for term in split_terms(source_value) if term.strip()}
        rec_terms = {term.lower().strip() for term in split_terms(rec_value) if term.strip()}
        return sorted(term.title() for term in source_terms.intersection(rec_terms))

    return {
        "shared_genres": shared(source_row["listed_in"], rec_row["listed_in"]),
        "shared_cast": shared(source_row["cast"], rec_row["cast"]),
        "shared_director": shared(source_row["director"], rec_row["director"]),
        "shared_country": shared(source_row["country"], rec_row["country"]),
    }


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                query_title TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                top_result TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS likes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                title TEXT NOT NULL UNIQUE,
                similarity_score REAL NOT NULL
            )
            """
        )
        connection.commit()


def save_search(query_title: str, filters: dict[str, Any], top_result: str | None) -> None:
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            "INSERT INTO history (timestamp, query_title, filters_json, top_result) VALUES (?, ?, ?, ?)",
            (datetime.utcnow().isoformat(timespec="seconds"), query_title, json.dumps(filters, default=str), top_result),
        )
        connection.commit()


def save_like(title: str, score: float) -> None:
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            INSERT INTO likes (timestamp, title, similarity_score)
            VALUES (?, ?, ?)
            ON CONFLICT(title) DO UPDATE SET timestamp=excluded.timestamp, similarity_score=excluded.similarity_score
            """,
            (datetime.utcnow().isoformat(timespec="seconds"), title, float(score)),
        )
        connection.commit()


def remove_like(title: str) -> None:
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("DELETE FROM likes WHERE title = ?", (title,))
        connection.commit()


def get_recent_searches(limit: int = 10) -> list[dict[str, Any]]:
    if not DB_PATH.exists():
        return []
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT timestamp, query_title, filters_json, top_result FROM history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_liked_titles() -> list[dict[str, Any]]:
    if not DB_PATH.exists():
        return []
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT timestamp, title, similarity_score FROM likes ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def is_liked(title: str) -> bool:
    if not DB_PATH.exists():
        return False
    with sqlite3.connect(DB_PATH) as connection:
        row = connection.execute("SELECT 1 FROM likes WHERE title = ? LIMIT 1", (title,)).fetchone()
    return row is not None


def toggle_like(title: str, score: float) -> None:
    if is_liked(title):
        remove_like(title)
    else:
        save_like(title, score)


def format_score(score: float) -> str:
    return f"{score:.3f}"


def truncate_text(text: Any, limit: int = 150) -> str:
    value = _to_text(text).strip()
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def split_csv_input(text: str) -> list[str]:
    return [piece.strip() for piece in re.split(r"[,;|]+", _to_text(text)) if piece.strip()]


def render_chips(values: Iterable[str], css_class: str = "tag") -> str:
    chips = []
    for value in values:
        safe_value = html.escape(value)
        chips.append(f'<span class="{css_class}">{safe_value}</span>')
    return "".join(chips)


def render_card(row: pd.Series, index: int, source_title: str | None = None, source_idx: int | None = None, artifacts: dict[str, Any] | None = None) -> None:
    title = html.escape(_to_text(row["title"]))
    genre_text = _to_text(row["listed_in"]).split(",")[:3]
    tags = render_chips([item.strip() for item in genre_text if item.strip()])
    duration_label = html.escape(format_duration(int(row["duration_value"]) if pd.notna(row["duration_value"]) else None, _to_text(row["duration_unit"]) or None))
    score = float(row["similarity_score"])
    liked = is_liked(_to_text(row["title"]))
    star = "♥" if liked else "♡"

    st.markdown(
        f"""
        <div class="netflix-card">
            <div class="card-topline">
                <span class="netflix-badge">{format_score(score)}</span>
                <span class="card-type">{html.escape(_to_text(row['type']))}</span>
            </div>
            <h3 class="card-title">{title}</h3>
            <div class="meta-row">
                <span>{int(row['release_year']) if pd.notna(row['release_year']) else 'Unknown'}</span>
                <span>{html.escape(_to_text(row['rating']) or 'NR')}</span>
                <span>{duration_label}</span>
            </div>
            <div class="chip-row">{tags}</div>
            <p class="card-description">{html.escape(truncate_text(row['description'], 180))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1])
    like_clicked = col1.button(f"{star} Like", key=f"like_{index}_{_to_text(row['title'])}", use_container_width=True)
    if like_clicked:
        toggle_like(_to_text(row["title"]), score)
        st.rerun()

    if source_idx is not None and source_title and artifacts is not None:
        with col2:
            with st.expander("Why recommended?", expanded=False):
                explanation = explain_rec(source_idx, int(row.name), artifacts["dataframe"])
                for key, values in explanation.items():
                    label = key.replace("shared_", "").replace("_", " ").title()
                    if values:
                        st.markdown(f"**{label}:** {', '.join(values)}")
                    else:
                        st.caption(f"{label}: No direct overlap detected")


def render_results(recs: pd.DataFrame, source_title: str | None = None, source_idx: int | None = None, artifacts: dict[str, Any] | None = None) -> None:
    if recs.empty:
        st.info("No recommendations matched the current filters.")
        return

    columns = 3 if len(recs) >= 6 else 2 if len(recs) >= 3 else 1
    for start in range(0, len(recs), columns):
        row_slice = recs.iloc[start:start + columns]
        cols = st.columns(columns)
        for column, (_, row) in zip(cols, row_slice.iterrows()):
            with column:
                render_card(row, index=int(row.name), source_title=source_title, source_idx=source_idx, artifacts=artifacts)


def sidebar_filters(dataframe: pd.DataFrame) -> dict[str, Any]:
    st.sidebar.markdown("<div class='sidebar-section'>Filters</div>", unsafe_allow_html=True)
    type_filter = st.sidebar.selectbox("Type", ["All", "Movie", "TV Show"], index=0)

    year_values = dataframe.loc[dataframe["release_year"] > 0, "release_year"]
    year_min = int(year_values.min()) if not year_values.empty else 1900
    year_max = int(year_values.max()) if not year_values.empty else 2024
    year_range = st.sidebar.slider("Release year", min_value=year_min, max_value=year_max, value=(year_min, year_max))

    rating_options = [rating for rating in sorted(dataframe["rating"].dropna().unique().tolist()) if rating]
    selected_ratings = st.sidebar.multiselect("Ratings", options=rating_options, default=[])

    duration_range_movie = None
    duration_range_show = None
    movie_values = dataframe.loc[dataframe["duration_unit"] == "min", "duration_value"].dropna().astype(int)
    show_values = dataframe.loc[dataframe["duration_unit"] == "season", "duration_value"].dropna().astype(int)

    if not movie_values.empty:
        movie_min = int(movie_values.min())
        movie_max = int(movie_values.max())
        duration_range_movie = st.sidebar.slider("Movie duration (minutes)", movie_min, movie_max, (movie_min, movie_max))

    if not show_values.empty:
        show_min = int(show_values.min())
        show_max = int(show_values.max())
        duration_range_show = st.sidebar.slider("TV seasons", show_min, show_max, (show_min, show_max))

    return {
        "type_filter": type_filter,
        "year_range": year_range,
        "ratings": selected_ratings,
        "movie_duration_range": duration_range_movie,
        "season_range": duration_range_show,
    }


def sidebar_activity() -> None:
    st.sidebar.markdown("<div class='sidebar-section'>Recent Searches</div>", unsafe_allow_html=True)
    recent_searches = get_recent_searches(8)
    if recent_searches:
        for item in recent_searches:
            st.sidebar.markdown(
                f"<div class='sidebar-item'><strong>{html.escape(item['query_title'])}</strong><br><span>{html.escape(item['timestamp'])}</span></div>",
                unsafe_allow_html=True,
            )
    else:
        st.sidebar.caption("No searches yet.")

    st.sidebar.markdown("<div class='sidebar-section'>Your Likes</div>", unsafe_allow_html=True)
    liked_titles = get_liked_titles()
    if liked_titles:
        for item in liked_titles:
            st.sidebar.markdown(
                f"<div class='sidebar-item'><strong>♥ {html.escape(item['title'])}</strong><br><span>{float(item['similarity_score']):.3f}</span></div>",
                unsafe_allow_html=True,
            )
    else:
        st.sidebar.caption("No liked titles yet.")


def title_tab(dataframe: pd.DataFrame, filters: dict[str, Any], artifacts: dict[str, Any]) -> None:
    st.markdown("### Find titles similar to a Netflix title")
    query = st.text_input("Search titles", value=st.session_state.get("title_query", ""), placeholder="Try 'Stranger Things' or 'dark'")
    st.session_state["title_query"] = query

    matches = search_titles(query, dataframe, limit=12)
    if not matches.empty:
        st.caption(f"{len(matches)} matching titles")
    selected_title = st.selectbox(
        "Select a title",
        options=matches["title"].tolist() if not matches.empty else dataframe["title"].head(20).tolist(),
        index=0,
    )

    recommendation_count = st.slider("Number of recommendations", 3, 12, 8)

    if st.button("Generate recommendations", type="primary", use_container_width=True):
        resolved_title, recs = get_recommendations(selected_title, recommendation_count, filters, artifacts)
        st.session_state["title_results"] = recs
        st.session_state["title_resolved_title"] = resolved_title or selected_title
        st.session_state["title_source_idx"] = artifacts["title_to_index"].get(resolved_title or selected_title)
        if resolved_title and not recs.empty:
            save_search(resolved_title, filters, recs.iloc[0]["title"])

    if st.session_state.get("title_results") is not None:
        resolved_title = st.session_state.get("title_resolved_title")
        st.markdown(f"#### Results for {html.escape(_to_text(resolved_title) or selected_title)}")
        render_results(
            st.session_state["title_results"],
            source_title=st.session_state.get("title_resolved_title"),
            source_idx=st.session_state.get("title_source_idx"),
            artifacts=artifacts,
        )


def profile_tab(dataframe: pd.DataFrame, filters: dict[str, Any], artifacts: dict[str, Any]) -> None:
    st.markdown("### Build a profile and discover matching content")
    genre_options = sorted({genre.strip() for value in dataframe["listed_in"].dropna() for genre in split_terms(value) if genre.strip()})

    with st.form("profile_form"):
        genres = st.multiselect("Preferred genres", options=genre_options, default=[])
        cast_text = st.text_input("Preferred cast", placeholder="Leonardo DiCaprio, Winona Ryder")
        director_text = st.text_input("Preferred directors", placeholder="Christopher Nolan, Greta Gerwig")
        profile_count = st.slider("Number of recommendations", 3, 12, 8, key="profile_count")
        submitted = st.form_submit_button("Find matching titles", use_container_width=True)

    if submitted:
        recs = get_profile_recs(genres, split_csv_input(cast_text), split_csv_input(director_text), profile_count, filters, artifacts)
        st.session_state["profile_results"] = recs
        if not recs.empty:
            save_search("Profile search", filters, recs.iloc[0]["title"])

    if st.session_state.get("profile_results") is not None:
        render_results(st.session_state["profile_results"], artifacts=artifacts)


def render_header(dataframe: pd.DataFrame) -> None:
    total_titles = len(dataframe)
    movie_count = int((dataframe["type"] == "Movie").sum())
    show_count = int((dataframe["type"] == "TV Show").sum())

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-kicker">Netflix content recommender</div>
            <h1>Discover titles that feel hand-picked.</h1>
            <p>Search by title or profile, filter by release year and duration, and keep a local history of what you loved.</p>
            <div class="kpi-grid">
                <div class="kpi"><span>Total titles</span><strong>{total_titles:,}</strong></div>
                <div class="kpi"><span>Movies</span><strong>{movie_count:,}</strong></div>
                <div class="kpi"><span>TV shows</span><strong>{show_count:,}</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Netflix Movie Recommender", page_icon="🎬", layout="wide")
    st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

    init_db()
    artifacts = load_artifacts()
    dataframe = artifacts["dataframe"]

    render_header(dataframe)

    with st.sidebar:
        st.markdown("<div class='sidebar-brand'>Netflix Recommender</div>", unsafe_allow_html=True)
        st.caption("Local SQLite history and likes are stored beside the app.")

    filters = sidebar_filters(dataframe)
    sidebar_activity()

    tabs = st.tabs(["By Title", "By Profile"])
    with tabs[0]:
        title_tab(dataframe, filters, artifacts)
    with tabs[1]:
        profile_tab(dataframe, filters, artifacts)


if __name__ == "__main__":
    main()