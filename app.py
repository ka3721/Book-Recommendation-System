
# ============================================================
# PROJECT 726 - BOOK RECOMMENDATION SYSTEM
# Streamlit Application
#
# Uses the already-trained Content_Item_Focused Hybrid Model.
# Combines:
# 1. Popularity-Based Recommendation
# 2. User-Based Collaborative Filtering
# 3. Item-Based Collaborative Filtering
# 4. SVD-Based Recommendation
# 5. Content-Based Recommendation
#
# Hybrid method: Weighted Reciprocal Rank Fusion (RRF)
# No model training is performed in this application.
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from collections import defaultdict


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Book Discovery | Project 726",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_hybrid_recommender.pkl"
)


# ============================================================
# 3. PROFESSIONAL CSS DESIGN
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F7F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #211B45, #51428B);
    padding: 42px 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: 42px;
    color: white;
    margin-bottom: 10px;
}

.hero p {
    color: #E4DFFA;
    font-size: 16px;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 27px;
    color: #292344;
    margin-top: 25px;
    margin-bottom: 15px;
}

.small-label {
    color: #817B96;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-card {
    background: white;
    border: 1px solid #ECEAF3;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 3px 12px rgba(30, 20, 70, 0.04);
}

.metric-number {
    color: #30245E;
    font-size: 27px;
    font-weight: 700;
}

.metric-caption {
    color: #77718A;
    font-size: 13px;
}

.book-card {
    background: white;
    padding: 12px;
    border-radius: 15px;
    border: 1px solid #ECEAF3;
    margin-bottom: 10px;
    min-height: 345px;
}

.book-title {
    font-size: 14px;
    font-weight: 700;
    color: #292344;
    margin-top: 9px;
    min-height: 40px;
}

.book-author {
    font-size: 12px;
    color: #817B96;
    min-height: 32px;
}

.source-tag {
    display: inline-block;
    padding: 5px 9px;
    border-radius: 20px;
    background: #F0EDFA;
    color: #51428B;
    font-size: 10px;
    font-weight: 700;
}

div.stButton > button {
    border-radius: 9px;
    border: 1px solid #51428B;
    color: #51428B;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #51428B;
    color: white;
}

[data-testid="stSidebar"] {
    background: #F0EFF7;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD THE EXISTING TRAINED HYBRID MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    required_keys = [
        "model_name",
        "best_configuration",
        "weights",
        "rrf_k",
        "top_n",
        "seen_by_user",
        "candidate_isbns",
        "popularity_ranked_books",
        "user_item_matrix",
        "user_to_index",
        "index_to_book",
        "neighbor_distances",
        "neighbor_indices",
        "book_to_index",
        "item_neighbor_results",
        "explicit_history_by_user",
        "svd_user_to_index",
        "svd_index_to_book",
        "user_factors",
        "book_factors",
        "tfidf_matrix",
        "content_isbn_to_index",
        "content_index_to_isbn",
        "content_neighbor_results",
        "books_metadata"
    ]

    missing_keys = [
        key for key in required_keys
        if key not in model
    ]

    if missing_keys:
        raise ValueError(
            f"Missing model components: {missing_keys}"
        )

    return model


try:

    model = load_model()

except Exception as error:

    st.error("Unable to load the saved recommendation model.")

    st.exception(error)

    st.stop()


# ============================================================
# 5. VALIDATE THE SELECTED MODEL CONFIGURATION
# ============================================================

EXPECTED_WEIGHTS = {
    "popularity": 0.5,
    "user_cf": 0.5,
    "item_cf": 1.5,
    "svd": 1.0,
    "content": 2.0
}

if model["best_configuration"] != "Content_Item_Focused":

    st.error(
        "The loaded model does not match the selected "
        "Content_Item_Focused configuration."
    )

    st.stop()


if model["weights"] != EXPECTED_WEIGHTS:

    st.error(
        "The saved hybrid weights do not match the "
        "expected trained configuration."
    )

    st.stop()


# ============================================================
# 6. PREPARE BOOK METADATA
# ============================================================
@st.cache_data
def prepare_book_metadata(_metadata):
    metadata = _metadata.copy()

    metadata["ISBN"] = (
        metadata["ISBN"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    metadata = metadata.drop_duplicates(
        subset="ISBN",
        keep="first"
    )

    metadata["Book-Title"] = (
        metadata["Book-Title"]
        .fillna("Unknown Title")
    )

    metadata["Book-Author"] = (
        metadata["Book-Author"]
        .fillna("Unknown Author")
    )

    metadata["Publisher"] = (
        metadata["Publisher"]
        .fillna("Unknown Publisher")
    )

    if "Image-URL-M" not in metadata.columns:
        metadata["Image-URL-M"] = ""

    metadata["Cover_URL"] = (
        metadata["Image-URL-M"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    return metadata


try:

    book_metadata = prepare_book_metadata(
        model["books_metadata"]
    )

except Exception as error:

    st.error("Unable to prepare book information.")

    st.exception(error)

    st.stop()


# ============================================================
# 7. COMMON MODEL DATA
# ============================================================

seen_by_user = model["seen_by_user"]

candidate_isbns = set(
    str(isbn) for isbn in model["candidate_isbns"]
)

popularity_ranked_books = [
    str(isbn)
    for isbn in model["popularity_ranked_books"]
]

weights = model["weights"]

rrf_k = int(model["rrf_k"])

TOP_N = 10

HYBRID_CANDIDATE_N = 20


# ============================================================
# 8. USER ID NORMALIZATION
# ============================================================

def normalize_user_id(user_id):

    try:
        return int(str(user_id).strip())

    except (ValueError, TypeError):
        return None


# ============================================================
# 9. REMOVE ALREADY-SEEN BOOKS
# ============================================================

def remove_seen_books(
    user_id,
    ranked_books,
    top_n=TOP_N
):

    already_seen = seen_by_user.get(
        user_id,
        set()
    )

    recommendations = []

    for isbn in ranked_books:

        isbn = str(isbn)

        if isbn in already_seen:
            continue

        if isbn not in candidate_isbns:
            continue

        if isbn in recommendations:
            continue

        recommendations.append(isbn)

        if len(recommendations) >= top_n:
            break

    return recommendations


# ============================================================
# 10. POPULARITY-BASED RECOMMENDATION
# ============================================================

def recommend_popular_books(
    user_id=None,
    top_n=HYBRID_CANDIDATE_N
):

    if user_id is None:
        seen = set()
    else:
        seen = seen_by_user.get(user_id, set())

    recommendations = []

    for isbn in popularity_ranked_books:

        isbn = str(isbn)

        if isbn in seen:
            continue

        if isbn not in candidate_isbns:
            continue

        recommendations.append(isbn)

        if len(recommendations) >= top_n:
            break

    return recommendations


# ============================================================
# 11. USER-BASED COLLABORATIVE FILTERING
# ============================================================

def recommend_user_based(
    user_id,
    top_n=HYBRID_CANDIDATE_N
):

    user_to_index = model["user_to_index"]

    if user_id not in user_to_index:
        return []

    target_index = user_to_index[user_id]

    user_item_matrix = model["user_item_matrix"]

    neighbor_indices = model["neighbor_indices"]

    neighbor_distances = model["neighbor_distances"]

    index_to_book = model["index_to_book"]

    book_scores = defaultdict(float)

    seen = seen_by_user.get(user_id, set())

    for neighbor_index, distance in zip(
        neighbor_indices[target_index],
        neighbor_distances[target_index]
    ):

        if neighbor_index == target_index:
            continue

        similarity = max(
            0.0,
            1.0 - float(distance)
        )

        if similarity <= 0:
            continue

        neighbor_row = user_item_matrix.getrow(
            neighbor_index
        )

        for book_index, rating in zip(
            neighbor_row.indices,
            neighbor_row.data
        ):

            isbn = str(
                index_to_book[book_index]
            )

            if isbn in seen:
                continue

            if isbn not in candidate_isbns:
                continue

            book_scores[isbn] += (
                similarity * float(rating)
            )

    ranked_books = sorted(
        book_scores,
        key=book_scores.get,
        reverse=True
    )

    return remove_seen_books(
        user_id,
        ranked_books,
        top_n
    )


# ============================================================
# 12. ITEM-BASED COLLABORATIVE FILTERING
# ============================================================

def recommend_item_based(
    user_id,
    top_n=HYBRID_CANDIDATE_N
):

    explicit_history = model[
        "explicit_history_by_user"
    ]

    item_neighbor_results = model[
        "item_neighbor_results"
    ]

    book_to_index = model["book_to_index"]

    user_history = explicit_history.get(
        user_id,
        []
    )

    if not user_history:
        return []

    seen = seen_by_user.get(
        user_id,
        set()
    )

    book_scores = defaultdict(float)

    similarity_totals = defaultdict(float)

    for history_isbn, rating in user_history:

        history_isbn = str(history_isbn)

        source_index = book_to_index.get(
            history_isbn
        )

        if source_index is None:
            continue

        neighbors = item_neighbor_results.get(
            source_index,
            []
        )

        for recommended_isbn, similarity in neighbors:

            recommended_isbn = str(
                recommended_isbn
            )

            if recommended_isbn in seen:
                continue

            if recommended_isbn not in candidate_isbns:
                continue

            book_scores[recommended_isbn] += (
                float(similarity) * float(rating)
            )

            similarity_totals[recommended_isbn] += (
                float(similarity)
            )

    ranked_books = sorted(
        book_scores,
        key=lambda isbn: (
            book_scores[isbn]
            / max(similarity_totals[isbn], 1e-12)
        ),
        reverse=True
    )

    return remove_seen_books(
        user_id,
        ranked_books,
        top_n
    )


# ============================================================
# 13. SVD-BASED RECOMMENDATION
# ============================================================

def recommend_svd(
    user_id,
    top_n=HYBRID_CANDIDATE_N
):

    svd_user_to_index = model[
        "svd_user_to_index"
    ]

    if user_id not in svd_user_to_index:
        return []

    user_index = svd_user_to_index[user_id]

    user_factors = model["user_factors"]

    book_factors = model["book_factors"]

    svd_index_to_book = model["svd_index_to_book"]

    svd_book_to_index = model["svd_book_to_index"]

    seen = seen_by_user.get(
        user_id,
        set()
    )

    # Calculate predicted preference scores.
    scores = (
        user_factors[user_index]
        @ book_factors.T
    )

    scores = scores.copy()

    # Remove books already seen by the user.
    seen_indices = [
        svd_book_to_index[isbn]
        for isbn in seen
        if isbn in svd_book_to_index
    ]

    scores[seen_indices] = -np.inf

    valid_count = int(
        np.isfinite(scores).sum()
    )

    if valid_count == 0:
        return []

    n = min(top_n, valid_count)

    top_indices = np.argpartition(
        scores,
        -n
    )[-n:]

    top_indices = top_indices[
        np.argsort(scores[top_indices])[::-1]
    ]

    ranked_books = [
        str(svd_index_to_book[index])
        for index in top_indices
    ]

    return remove_seen_books(
        user_id,
        ranked_books,
        top_n
    )


# ============================================================
# 14. CONTENT-BASED RECOMMENDATION
# ============================================================

def get_content_neighbors(source_index):

    content_neighbor_results = model[
        "content_neighbor_results"
    ]

    # Use saved neighbors whenever available.
    if source_index in content_neighbor_results:

        similarities, neighbor_indices = (
            content_neighbor_results[source_index]
        )

        return list(
            zip(
                neighbor_indices,
                similarities
            )
        )

    # Calculate similarities only when the source book
    # does not have a saved neighbor list.
    tfidf_matrix = model["tfidf_matrix"]

    similarity_row = (
        tfidf_matrix[source_index]
        @ tfidf_matrix.T
    ).tocsr()

    similarities = similarity_row.data

    neighbor_indices = similarity_row.indices

    valid_mask = (
        (neighbor_indices != source_index)
        & (similarities > 0)
    )

    similarities = similarities[valid_mask]

    neighbor_indices = neighbor_indices[valid_mask]

    if len(similarities) == 0:
        return []

    n = min(20, len(similarities))

    top_positions = np.argpartition(
        similarities,
        -n
    )[-n:]

    top_positions = top_positions[
        np.argsort(
            similarities[top_positions]
        )[::-1]
    ]

    return [
        (
            int(neighbor_indices[position]),
            float(similarities[position])
        )
        for position in top_positions
    ]


def recommend_content_based(
    user_id,
    top_n=HYBRID_CANDIDATE_N
):

    seen = seen_by_user.get(
        user_id,
        set()
    )

    content_isbn_to_index = model[
        "content_isbn_to_index"
    ]

    content_index_to_isbn = model[
        "content_index_to_isbn"
    ]

    book_scores = defaultdict(float)

    # Avoid processing an excessively large user history.
    seed_books = list(seen)[:100]

    for isbn in seed_books:

        source_index = content_isbn_to_index.get(
            isbn
        )

        if source_index is None:
            continue

        neighbors = get_content_neighbors(
            source_index
        )

        for neighbor_index, similarity in neighbors:

            recommended_isbn = str(
                content_index_to_isbn[
                    int(neighbor_index)
                ]
            )

            if recommended_isbn in seen:
                continue

            if recommended_isbn not in candidate_isbns:
                continue

            book_scores[recommended_isbn] += float(
                similarity
            )

    ranked_books = sorted(
        book_scores,
        key=book_scores.get,
        reverse=True
    )

    return remove_seen_books(
        user_id,
        ranked_books,
        top_n
    )


# ============================================================
# 15. WEIGHTED RECIPROCAL RANK FUSION
# ============================================================

def hybrid_rrf_score(
    user_candidates,
    model_weights,
    rrf_k=60
):

    scores = defaultdict(float)

    for model_name, ranked_items in user_candidates.items():

        weight = model_weights.get(
            model_name,
            0.0
        )

        if weight <= 0:
            continue

        for rank, isbn in enumerate(
            ranked_items,
            start=1
        ):

            scores[isbn] += (
                weight / (rrf_k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda pair: pair[1],
        reverse=True
    )


# ============================================================
# 16. GENERATE FIVE MODEL CANDIDATE LISTS
# ============================================================

def generate_hybrid_candidates(user_id):

    candidates = {

        "popularity": recommend_popular_books(
            user_id,
            HYBRID_CANDIDATE_N
        ),

        "user_cf": recommend_user_based(
            user_id,
            HYBRID_CANDIDATE_N
        ),

        "item_cf": recommend_item_based(
            user_id,
            HYBRID_CANDIDATE_N
        ),

        "svd": recommend_svd(
            user_id,
            HYBRID_CANDIDATE_N
        ),

        "content": recommend_content_based(
            user_id,
            HYBRID_CANDIDATE_N
        )

    }

    return candidates


# ============================================================
# 17. FINAL HYBRID RECOMMENDATION
# ============================================================

def recommend_hybrid(
    user_id,
    top_n=TOP_N
):

    user_candidates = generate_hybrid_candidates(
        user_id
    )

    ranked_hybrid = hybrid_rrf_score(
        user_candidates,
        weights,
        rrf_k
    )

    seen = seen_by_user.get(
        user_id,
        set()
    )

    recommendations = []

    for isbn, score in ranked_hybrid:

        if isbn in seen:
            continue

        if isbn not in candidate_isbns:
            continue

        recommendations.append({
            "ISBN": isbn,
            "Hybrid_Score": float(score),
            "Recommendation_Source": "Hybrid RRF"
        })

        if len(recommendations) >= top_n:
            break

    # Use popularity only if the hybrid list is too short.
    selected_isbns = {
        item["ISBN"]
        for item in recommendations
    }

    if len(recommendations) < top_n:

        popular_books = recommend_popular_books(
            user_id,
            top_n
        )

        for isbn in popular_books:

            if isbn in selected_isbns:
                continue

            recommendations.append({
                "ISBN": isbn,
                "Hybrid_Score": None,
                "Recommendation_Source": "Popularity Fallback"
            })

            selected_isbns.add(isbn)

            if len(recommendations) >= top_n:
                break

    return pd.DataFrame(
        recommendations,
        columns=[
            "ISBN",
            "Hybrid_Score",
            "Recommendation_Source"
        ]
    )


# ============================================================
# 18. POPULARITY RECOMMENDATIONS FOR UNKNOWN USERS
# ============================================================

def recommend_popular(
    top_n=10
):

    recommendations = []

    for isbn in recommend_popular_books(
        user_id=None,
        top_n=top_n
    ):

        recommendations.append({
            "ISBN": isbn,
            "Hybrid_Score": None,
            "Recommendation_Source": "Popularity Ranking"
        })

    return pd.DataFrame(
        recommendations,
        columns=[
            "ISBN",
            "Hybrid_Score",
            "Recommendation_Source"
        ]
    )


# ============================================================
# 19. ADD BOOK DETAILS TO RECOMMENDATIONS
# ============================================================

def add_book_details(
    recommendations,
    metadata
):

    if recommendations.empty:
        return recommendations

    result = recommendations.copy()

    result["ISBN"] = (
        result["ISBN"]
        .astype(str)
        .str.strip()
    )

    result = result.merge(
        metadata,
        on="ISBN",
        how="left"
    )

    result["Book-Title"] = (
        result["Book-Title"]
        .fillna("Unknown Title")
    )

    result["Book-Author"] = (
        result["Book-Author"]
        .fillna("Unknown Author")
    )

    result["Publisher"] = (
        result["Publisher"]
        .fillna("Unknown Publisher")
    )

    result["Cover_URL"] = (
        result["Cover_URL"]
        .fillna("")
    )

    return result


# ============================================================
# 20. DISPLAY BOOK CARDS
# ============================================================

def display_book_cards(
    recommendations,
    columns_per_row=5
):

    if recommendations.empty:

        st.info(
            "No recommendations are available for this selection."
        )

        return

    for start in range(
        0,
        len(recommendations),
        columns_per_row
    ):

        row = recommendations.iloc[
            start:start + columns_per_row
        ]

        columns = st.columns(columns_per_row)

        for column, (_, book) in zip(
            columns,
            row.iterrows()
        ):

            with column:

                image_url = book.get(
                    "Cover_URL",
                    ""
                )

                if (
                    isinstance(image_url, str)
                    and image_url.startswith(
                        ("http://", "https://")
                    )
                ):

                    st.image(
                        image_url,
                        use_container_width=True
                    )

                else:

                    st.markdown("""
                    <div style="
                        height:210px;
                        background:#EAE7F3;
                        border-radius:10px;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        color:#51428B;
                        font-size:42px;">
                        📚
                    </div>
                    """, unsafe_allow_html=True)

                title = str(
                    book.get(
                        "Book-Title",
                        "Unknown Title"
                    )
                )

                author = str(
                    book.get(
                        "Book-Author",
                        "Unknown Author"
                    )
                )

                source = str(
                    book.get(
                        "Recommendation_Source",
                        "Catalogue"
                    )
                )

                st.markdown(
                    f'<div class="book-title">{title[:75]}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="book-author">{author[:55]}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<span class="source-tag">{source}</span>',
                    unsafe_allow_html=True
                )

                score = book.get("Hybrid_Score")

                if pd.notna(score):

                    st.caption(
                        f"Hybrid RRF score: {score:.5f}"
                    )

                with st.expander("Book details"):

                    st.write("**Title:**", title)

                    st.write("**Author:**", author)

                    st.write("**ISBN:**", book["ISBN"])

                    st.write(
                        "**Publisher:**",
                        book.get("Publisher", "Unknown Publisher")
                    )

                    if "Year-Of-Publication" in book.index:

                        st.write(
                            "**Publication year:**",
                            book["Year-Of-Publication"]
                        )


# ============================================================
# 21. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    "# 📚 Book Discovery"
)

st.sidebar.caption(
    " Hybrid Recommendation System"
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "For You",
        "Popular Books",
        "Explore Books",
        "About Model"
    ]
)




# ============================================================
# 22. HOME PAGE
# ============================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
       <h1>Find your next favourite book.</h1>
        <p>
            Discover books through reading patterns,
            similar readers and intelligent recommendations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-number">
                    {len(book_metadata):,}
                </div>
                <div class="metric-caption">
                    Books in model metadata
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-number">
                    {len(seen_by_user):,}
                </div>
                <div class="metric-caption">
                    Users with training history
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-number">
                    5
                </div>
                <div class="metric-caption">
                    Recommendation components
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">Start discovering</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Choose a section from the sidebar to get started."
    )

    st.info(
        "Already have a Book-Crossing User ID? "
        "Open the For You page to get personalized recommendations."
    )

    st.markdown(
        '<div class="section-title">Popular books</div>',
        unsafe_allow_html=True
    )

    popular = recommend_popular(
        top_n=10
    )

    popular = add_book_details(
        popular,
        book_metadata
    )

    display_book_cards(popular)


# ============================================================
# 23. PERSONALIZED RECOMMENDATIONS PAGE
# ============================================================

elif page == "For You":

    st.markdown(
        '<div class="section-title">Recommendations for you</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter an existing User ID from the trained dataset."
    )

    with st.form("user_recommendation_form"):

        user_input = st.text_input(
            "Book-Crossing User ID",
            placeholder="Example: 120565"
        )

        submitted = st.form_submit_button(
            "Get My Recommendations",
            use_container_width=True
        )

    if submitted:

        user_id = normalize_user_id(user_input)

        if user_id is None:

            st.error(
                "Please enter a valid numeric User ID."
            )

        elif user_id in seen_by_user:

            st.success(
                f"User ID {user_id} found in the training history."
            )

            with st.spinner(
                "Finding books using all five recommendation components..."
            ):

                try:

                    recommendations = recommend_hybrid(
                        user_id,
                        top_n=TOP_N
                    )

                except Exception as error:

                    st.error(
                        "Unable to generate recommendations."
                    )

                    st.exception(error)

                    recommendations = pd.DataFrame()

            if recommendations.empty:

                st.warning(
                    "No personalized recommendations were found. "
                    "Showing popular books instead."
                )

                recommendations = recommend_popular(
                    top_n=TOP_N
                )

            else:

                st.markdown(
                    "### Your personalized book collection"
                )

                st.caption(
                    "Recommendations are ranked using the saved "
                    "Content_Item_Focused Hybrid RRF configuration. "
                    "Popularity fallback is used only when needed."
                )

        else:

            st.warning(
                "This User ID is not present in the model's "
                "training history."
            )

            st.info(
                "Showing popular books as an alternative."
            )

            recommendations = recommend_popular(
                top_n=TOP_N
            )

        if not recommendations.empty:

            recommendations = add_book_details(
                recommendations,
                book_metadata
            )

            st.markdown(
                f"### {len(recommendations)} recommended books"
            )

            display_book_cards(
                recommendations
            )


# ============================================================
# 24. POPULAR BOOKS PAGE
# ============================================================

elif page == "Popular Books":

    st.markdown(
        '<div class="section-title">Popular books</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Discover books from the trained model's popularity ranking."
    )

    popular = recommend_popular(
        top_n=30
    )

    popular = add_book_details(
        popular,
        book_metadata
    )

    display_book_cards(
        popular,
        columns_per_row=5
    )


# ============================================================
# 25. EXPLORE BOOKS PAGE
# ============================================================

elif page == "Explore Books":

    st.markdown(
        '<div class="section-title">Explore the book catalogue</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Search books using their title, author or ISBN."
    )

    search_query = st.text_input(
        "Search books",
        placeholder="Enter a title, author or ISBN..."
    )

    if search_query.strip():

        query = search_query.strip()

        title_match = (
            book_metadata["Book-Title"]
            .astype(str)
            .str.contains(
                query,
                case=False,
                na=False
            )
        )

        author_match = (
            book_metadata["Book-Author"]
            .astype(str)
            .str.contains(
                query,
                case=False,
                na=False
            )
        )

        isbn_match = (
            book_metadata["ISBN"]
            .astype(str)
            .str.contains(
                query,
                case=False,
                na=False
            )
        )

        results = book_metadata[
            title_match | author_match | isbn_match
        ].head(50).copy()

        results["Recommendation_Source"] = "Catalogue Search"

        results["Hybrid_Score"] = None

        st.write(
            f"Found {len(results)} matching books."
        )

        display_book_cards(
            results,
            columns_per_row=5
        )

    else:

        st.info(
            "Enter a book title, author name or ISBN to search."
        )


# ============================================================
# 26. ABOUT THE MODEL PAGE
# ============================================================

elif page == "About Model":

    st.markdown(
        '<div class="section-title">About the recommendation model</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        Project 726 uses a five-component Hybrid Recommendation
        System. It combines collaborative filtering, matrix
        factorization, content similarity and popularity ranking.
        """
    )

    st.markdown("### Selected hybrid configuration")

    st.write(
        model["best_configuration"]
    )

    component_descriptions = {

        "popularity":
            "Ranks books using the trained popularity score.",

        "user_cf":
            "Finds similar users using their explicit rating patterns.",

        "item_cf":
            "Finds books related to books rated by the user.",

        "svd":
            "Uses latent factors to estimate user-book preference scores.",

        "content":
            "Uses TF-IDF book information to find similar books."
    }

    for component, weight in weights.items():

        st.markdown(
            f"### {component.replace('_', ' ').title()}"
        )

        st.metric(
            "RRF Weight",
            weight
        )

        st.write(
            component_descriptions[component]
        )

    st.divider()

    st.markdown("### Hybrid ranking method")

    st.write(
        """
        The application combines the ranked recommendation lists
        from all five components using Weighted Reciprocal Rank Fusion.

        Each component contributes according to its saved weight
        and the position of a book in that component's ranked list.
        """
    )

    st.latex(
        r"RRF(i) = \sum_m \frac{w_m}{k + rank_m(i)}"
    )

    st.write(
        "**RRF k value:**",
        rrf_k
    )

    st.divider()

    st.markdown("### Popularity fallback")

    st.write(
        """
        When the hybrid components cannot provide enough
        recommendations, the application fills the remaining
        positions using the trained popularity ranking.

        Unknown users receive popularity-based recommendations.
        """
    )

    st.divider()

    st.markdown("### Validation results")

    validation_metrics = model.get(
        "validation_metrics",
        []
    )

    if validation_metrics:

        metrics_df = pd.DataFrame(
            validation_metrics
        )

        st.dataframe(
            metrics_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Validation metrics are not available in the saved artifact."
        )

    st.divider()

    st.markdown("### Saved model information")

    st.write(
        "**Model name:**",
        model["model_name"]
    )

    st.write(
        "**Selected configuration:**",
        model["best_configuration"]
    )

    st.write(
        "**Books in metadata:**",
        f"{len(book_metadata):,}"
    )

    st.write(
        "**Users with training history:**",
        f"{len(seen_by_user):,}"
    )

    st.write(
        "**Candidate books:**",
        f"{len(candidate_isbns):,}"
    )

    st.caption(
        "This application loads the saved trained model. "
        "It does not perform model training."
    )


# ============================================================
# 27. FOOTER
# ============================================================

st.markdown(
    """
    <style>
    .footer {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background-color: var(--background-color);
        color: #89839B;
        text-align: center;
        padding: 12px 5px;
        font-size: 12px;
        line-height: 1.8;
        z-index: 999;
        border-top: 1px solid rgba(128,128,128,0.2);
    }

    .footer-title {
        font-weight: bold;
    }

    .main .block-container {
        padding-bottom: 85px;
    }
    </style>

    <div class="footer">
        <div class="footer-title">
            Project 726 | Book Recommendation System
        </div>
        <div>
            Five-Component Hybrid Recommendation System | RRF
        </div>
    </div>
    """,
    unsafe_allow_html=True
)