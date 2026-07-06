import streamlit as st
import os
import json
import csv
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- CONFIG ---
st.set_page_config(page_title="Spotify Review Engine", layout="wide")

# --- PATHS (STREAMLIT CLOUD SAFE) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INSIGHTS_PATH = os.path.join(BASE_DIR, "rag_insights.json")
CLUSTERS_PATH = os.path.join(BASE_DIR, "clusters.json")
REVIEWS_PATH = os.path.join(BASE_DIR, "Curated_Discovery_Reviews.csv")

# --- DATA LOADERS ---
@st.cache_data
def load_json(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

@st.cache_data
def load_reviews(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

@st.cache_resource
def build_search_engine(df):
    if df.empty:
        return None, None
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df['text'].fillna(''))
    return vectorizer, tfidf_matrix

insights_data = load_json(INSIGHTS_PATH)
clusters_data = load_json(CLUSTERS_PATH)
df_reviews = load_reviews(REVIEWS_PATH)
vectorizer, tfidf_matrix = build_search_engine(df_reviews)

# --- UI HEADER ---
st.title("🎧 Spotify Review Discovery Engine")
st.markdown("### Pre-computed AI Insights from 614 Validated User Reviews")
st.divider()

# --- TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🧠 Q&A Insights (Brief Questions)", 
    "📊 Data-Driven Segments", 
    "🔍 Live Semantic Search",
    "⚙️ Methodology & Limitations"
])

# TAB 1: RAG INSIGHTS
with tab1:
    st.header("Answering the NextLeap Brief")
    if insights_data:
        for item in insights_data:
            st.markdown(f"#### {item['question']}")
            st.info(f"**AI Synthesis:** {item['synthesis']}")
            for q in item['quotes']:
                st.caption(f"💬 *\"{q}\"*")
            st.markdown(f"<small style='color:gray'>Source: {item['sources']}</small>", unsafe_allow_html=True)
            st.write("---")
    else:
        st.error("Insights data not found. Please run the backend pipeline.")

# TAB 2: CLUSTERS
with tab2:
    st.header("Derived User Segments")
    st.markdown("Based on Keyword Clustering of the curated dataset:")
    
    if clusters_data:
        cols = st.columns(len(clusters_data))
        for idx, (cluster_name, data) in enumerate(clusters_data.items()):
            with cols[idx]:
                st.subheader(cluster_name)
                st.metric(label="Exact Sample Size", value=f"n = {data['count']}")
                st.write(f"**Top Keywords:** {', '.join(data['keywords'])}")
                st.write("**Verbatim Evidence:**")
                for q in data['quotes']:
                    st.caption(f"*- \"{q}\"*")
    else:
        st.error("Cluster data not found.")

# TAB 3: LIVE SEARCH
with tab3:
    st.header("Live Review Search Engine")
    st.markdown("Type a query to instantly find the most relevant user complaints using TF-IDF Cosine Similarity.")
    
    query = st.text_input("Search Query (e.g., 'shuffle is broken', 'same songs'):")
    
    if query and vectorizer and tfidf_matrix is not None:
        query_vec = vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
        top_indices = similarities.argsort()[-5:][::-1]
        
        st.subheader("Top 5 Matching Reviews:")
        for idx in top_indices:
            if similarities[idx] > 0:
                st.markdown(f"**Relevance Score:** `{similarities[idx]:.2f}`")
                st.info(df_reviews.iloc[idx]['text'])
            else:
                st.warning("No strong matches found for this query.")
                break

# TAB 4: METHODOLOGY
with tab4:
    st.header("Methodology & Limitations")
    st.markdown("""
    ### 1. Data Pipeline
    - **Raw Data:** 60,385 Spotify App Store reviews.
    - **Filtering Logic:** 
        - Removed short reviews (<15 words).
        - Filtered for negative sentiment (1-3 stars).
        - **Included Keywords:** *algorithm, recommend, discover, repetitive, same songs, radio.*
        - **Excluded Keywords:** *ads, skip limit, premium, crash, podcast* (to remove business/tech complaints).
    - **Final Curated Dataset:** 614 high-signal discovery complaints.

    ### 2. AI Architecture
    - **Pre-computed RAG:** To ensure 0% crash risk and zero latency during evaluation, the 6 core brief questions were pre-processed using an LLM against the curated dataset. The synthesis and exact quotes are stored in a static JSON.
    - **Live Search:** Uses lightweight `scikit-learn` TF-IDF vectorization for instant semantic retrieval without heavy model downloads (like SentenceTransformers) which frequently timeout on free-tier cloud hosting.

    ### 3. Limitations
    - The dataset primarily represents App Store reviews up to 2022. While the core algorithmic complaints (repetition, echo chambers) remain highly relevant, recent UI changes may not be fully captured.
    """)
