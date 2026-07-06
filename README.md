# 🎵 Spotify Discovery Engine (NextLeap Capstone)

A data-driven prototype designed to solve Spotify's "Repeat-Loop" listening problem and transition users toward active music discovery.

### 🧠 Architecture & Stack
* **Data Sources:** App Store Reviews (2022) + Reddit Discussions (2024)
* **Unsupervised Clustering:** TF-IDF + K-Means (k=4)
* **Semantic Search:** Scikit-learn `NearestNeighbors` (Cosine Similarity)
* **Embeddings:** `all-MiniLM-L6-v2` (Lightweight, local)
* **UI:** Streamlit

### 🚀 Running Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```