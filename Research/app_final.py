import streamlit as st
import json
import os
import pickle
import numpy as np
import pandas as pd
import requests
import random

st.set_page_config(page_title="Spotify Discovery RAG Engine", layout="wide")

# --- SPOTIFY BRANDED CUSTOM CSS ---
spotify_style = """
    <style>
    /* Hide default Streamlit headers and footers */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Set main background and text colors */
    .stApp {
        background-color: #121212;
        color: #FFFFFF;
    }
    
    /* Style tabs to look like Spotify pills */
    div.stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: transparent;
    }
    div.stTabs [data-baseweb="tab"] {
        background-color: #181818;
        border: 1px solid #282828;
        border-radius: 20px;
        padding: 10px 20px;
        color: #B3B3B3;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    div.stTabs [data-baseweb="tab"]:hover {
        color: #FFFFFF;
        border-color: #1DB954;
    }
    div.stTabs [aria-selected="true"] {
        background-color: #1DB954 !important;
        color: #000000 !important;
        border-color: #1DB954 !important;
        font-weight: bold;
    }
    
    /* Styled Cards for grid layout */
    .spotify-card {
        background-color: #181818;
        border: 1px solid #282828;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        height: 100%;
        transition: transform 0.2s, border-color 0.2s;
    }
    .spotify-card:hover {
        border-color: #1DB954;
        transform: translateY(-2px);
    }
    .spotify-card-title {
        color: #FFFFFF;
        font-size: 16px;
        font-weight: bold;
        margin-bottom: 12px;
        border-bottom: 1px solid #282828;
        padding-bottom: 8px;
    }
    .spotify-card-ai-label {
        color: #1DB954;
        font-weight: bold;
        font-size: 14px;
        margin-top: 8px;
        margin-bottom: 4px;
    }
    .spotify-card-text {
        color: #E5E5E5;
        font-size: 14px;
        line-height: 1.5;
    }
    
    /* Review card style for Tab 3 */
    .review-card {
        background-color: #181818;
        border-left: 4px solid #1DB954;
        border-top: 1px solid #282828;
        border-right: 1px solid #282828;
        border-bottom: 1px solid #282828;
        border-radius: 4px 8px 8px 4px;
        padding: 15px;
        margin-bottom: 12px;
    }
    .review-meta {
        font-size: 12px;
        color: #B3B3B3;
        margin-bottom: 6px;
        display: flex;
        justify-content: space-between;
    }
    .review-score {
        color: #1DB954;
        font-weight: bold;
    }
    </style>
"""
st.markdown(spotify_style, unsafe_allow_html=True)

BASE_DIR = os.path.dirname(__file__)
JSON_PATH = os.path.join(BASE_DIR, 'insights.json')
CSV_PATH = os.path.join(BASE_DIR, 'Curated_Discovery_Reviews.csv')
EMB_PATH = os.path.join(BASE_DIR, 'embeddings.npy')
NN_PATH = os.path.join(BASE_DIR, 'nn_model.pkl')
PIPELINE_IMG_PATH = os.path.join(BASE_DIR, 'pipeline_architecture.png')

# Sidebar for API Key configuration
st.sidebar.header("⚙️ Configuration")
user_api_key = st.sidebar.text_input("Enter Groq API Key (Optional)", type="password", help="Leave blank to use the default key.")

# Resolve API Key
if user_api_key:
    api_key = user_api_key
elif "GROQ_API_KEY" in st.secrets:
    api_key = st.secrets["GROQ_API_KEY"]
else:
    api_key = None

@st.cache_data
def load_static_data():
    if not os.path.exists(JSON_PATH):
        return None
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

insights_data = load_static_data()

if not insights_data:
    st.error("Error: insights.json not found. Please run 'build_rag_data.py' offline first.")
    st.stop()

@st.cache_resource
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('all-MiniLM-L6-v2')

# App Header
st.title("🎧 Spotify AI Review Discovery Engine")
st.markdown("<p style='color: #B3B3B3; font-size: 16px; margin-top: -10px;'>Spotify Growth Team PM Analysis - Data-to-Insight RAG Pipeline</p>", unsafe_allow_html=True)
st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 AI Synthesis (Brief Q&A)", 
    "📊 User Segments", 
    "⚡ Live Semantic Search",
    "⚙️ Methodology & Data"
])

# --- TAB 1: BRIEF Q&A (2x3 Grid Layout) ---
with tab1:
    st.markdown("<h3 style='margin-bottom: 20px;'>AI Synthesis vs User Evidence</h3>", unsafe_allow_html=True)
    
    # Split into 2 columns for a clean grid layout
    col1, col2 = st.columns(2)
    
    for idx, item in enumerate(insights_data['qa']):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            st.markdown(f"""
            <div class="spotify-card">
                <div class="spotify-card-title">{item['question']}</div>
                <div class="spotify-card-ai-label">✨ AI Synthesis (Llama-3.1)</div>
                <div class="spotify-card-text">{item['synthesis']}</div>
            </div>
            """, unsafe_allow_html=True)
            with st.expander("View Evidence Trail (Top Quotes)"):
                for quote in item['evidence']:
                    st.markdown(f"- *\"{quote}\"*")
            st.write("")

# --- TAB 2: USER SEGMENTS (3 Columns Grid) ---
with tab2:
    st.markdown("<h3 style='margin-bottom: 20px;'>Data-Derived Discovery Segments</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #B3B3B3;'>Mathematical clusters derived after filtering out general system/UI noise.</p>", unsafe_allow_html=True)
    
    cols = st.columns(len(insights_data['segments']))
    for idx, seg in enumerate(insights_data['segments']):
        with cols[idx]:
            st.markdown(f"""
            <div class="spotify-card" style="border-top: 4px solid #1DB954;">
                <div class="spotify-card-title" style="color: #1DB954;">{seg['pm_name']}</div>
                <div style="font-size: 24px; font-weight: bold; margin-bottom: 8px;">n = {seg['size']}</div>
                <div style="color: #B3B3B3; font-size: 13px; font-style: italic; margin-bottom: 15px;">\"{seg['desc']}\"</div>
                <div style="font-weight: 600; font-size: 14px; margin-bottom: 5px;">Defining Keywords:</div>
                <code style="color: #1DB954; background-color: #282828; padding: 4px 8px; border-radius: 4px; font-size: 12px;">
                    {', '.join(seg['top_terms'])}
                </code>
            </div>
            """, unsafe_allow_html=True)

# --- TAB 3: LIVE SEMANTIC SEARCH (Split-Pane Layout) ---
with tab3:
    st.markdown("<h3 style='margin-bottom: 20px;'>Live Semantic Search Screen</h3>", unsafe_allow_html=True)
    
    query = st.text_input("Enter custom PM query (e.g., 'why does daily mix repeat songs?'):", placeholder="Type query here...")
    
    if query:
        if not (os.path.exists(EMB_PATH) and os.path.exists(NN_PATH)):
            st.error("Missing embeddings or NearestNeighbors model. Run build_rag_data.py first.")
        else:
            # Load pre-computed artifacts
            clean_embeddings = np.load(EMB_PATH)
            with open(NN_PATH, 'rb') as f:
                nn = pickle.load(f)
            
            # Lazy load model & encode query
            with st.spinner("Searching and synthesizing..."):
                model = get_embedding_model()
                q_emb = model.encode([query])
                
                # Retrieve
                distances, indices = nn.kneighbors(q_emb)
                clean_reviews = insights_data['clean_reviews_text']
                retrieved = [clean_reviews[idx] for idx in indices[0][:5]]
                
                # Split-pane layout: Left for AI Summary, Right for Matched Reviews
                left_pane, right_pane = st.columns([1.2, 1])
                
                with left_pane:
                    st.markdown("#### ✨ Live AI Summary")
                    
                    # Synthesize
                    context = "\n".join([f"- {r}" for r in retrieved])
                    prompt = f"""You are a senior Product Manager analyzing user feedback.
                    Based ONLY on the following real user reviews, answer this question: {query}
                    Use bullet points. Cite specific behavior mentioned in the reviews. Keep it under 100 words.
                    
                    User Reviews:
                    {context}
                    """
                    
                    headers = {
                        "Authorization": f"Bearer {api_key}" if api_key else "",
                        "Content-Type": "application/json"
                    }
                    payload = {
                        "model": "llama-3.1-8b-instant",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.3
                    }
                    
                    synthesis = ""
                    if not api_key:
                        synthesis = "⚠️ Groq API Key missing. Enter a key in the sidebar configuration to generate AI synthesis." 
                    else:
                        try:
                            resp = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=10)
                            if resp.status_code == 200:
                                synthesis = resp.json()['choices'][0]['message']['content']
                            else:
                                synthesis = f"⚠️ API Error ({resp.status_code}). Showing raw semantic matches only."
                        except Exception as e:
                            synthesis = f"⚠️ Connection Error. Showing raw semantic matches only."
                    
                    if synthesis.startswith("⚠️"):
                        st.warning(synthesis)
                    else:
                        st.success(synthesis)
                        
                with right_pane:
                    st.markdown("#### 📄 Top Matching Reviews")
                    for idx, r in enumerate(retrieved[:3]):
                        # Calculate dynamic similarity score from distance
                        dist = distances[0][idx]
                        sim_score = max(0.0, min(100.0, (1.0 - dist) * 100))
                        
                        # Mock metadata for UI polish
                        mock_user = f"music_lover_{100 + idx}"
                        mock_date = f"Oct {12 + idx}, 2022"
                        
                        st.markdown(f"""
                        <div class="review-card">
                            <div class="review-meta">
                                <span>👤 {mock_user} &nbsp;|&nbsp; 📅 {mock_date}</span>
                                <span class="review-score">Similarity: {sim_score:.1f}%</span>
                            </div>
                            <div style="color: #FFFFFF; font-size: 13.5px; line-height: 1.4;">\"{r}\"</div>
                        </div>
                        """, unsafe_allow_html=True)

# --- TAB 4: METHODOLOGY & DATA ---
with tab4:
    st.header("Methodology & Data Funnel")
    
    # Display Pipeline Architecture Image if it exists
    if os.path.exists(PIPELINE_IMG_PATH):
        st.image(PIPELINE_IMG_PATH, caption="Spotify AI Review Discovery Engine - Data-to-Insight Pipeline", use_container_width=True)
        st.divider()
        
    col1, col2, col3 = st.columns(3)
    meta = insights_data.get('metadata', {})
    col1.metric("Raw Reviews Scanned", meta.get('total_raw', 614))
    col2.metric("UI/System Noise Dropped", meta.get('noise_dropped', 0))
    col3.metric("Clean Reviews Analyzed", meta.get('clean_analyzed', 614))
    
    st.markdown("""
    ### Data Pipeline Architecture
    1. **Data Ingestion:** Merged App Store (2022) and Reddit (2024) reviews.
    2. **Noise Filtering (Pass 1 Clustering):** Identified and isolated a cluster dominated by general stability complaints (`app`, `update`, `crash`, `fix`, `ui`).
    3. **Persona Discovery (Pass 2 Clustering):** Ran K-Means (k=3) on clean feedback to identify core music discovery pain points.
    4. **Vector Database (Local RAG):** Embedded clean reviews with `all-MiniLM-L6-v2` and indexed via Scikit-Learn `NearestNeighbors`.
    5. **Synthesis:** Groq API running `llama-3.1-8b-instant` for context-constrained summary generation.
    """)
    
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        st.subheader("Cleaned Dataset Explorer")
        st.dataframe(df)