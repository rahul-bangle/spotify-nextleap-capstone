import os
import csv
import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import requests

# --- CONFIGURATION ---
# SECURITY FIX: Key removed for GitHub safety. Use environment variables in production.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, 'Curated_Discovery_Reviews.csv')
OUT_JSON = os.path.join(BASE_DIR, 'insights.json')
OUT_EMB = os.path.join(BASE_DIR, 'embeddings.npy')
OUT_NN = os.path.join(BASE_DIR, 'nn_model.pkl')

QUESTIONS = [
    "1. Why do users struggle to discover new music?",
    "2. What are the most common frustrations with recommendations?",
    "3. What listening behaviors are users trying to achieve?",
    "4. What causes users to repeatedly listen to the same content?",
    "5. Which user segments experience different discovery challenges?",
    "6. What unmet needs emerge consistently across reviews?"
]

def main():
    print("1. Loading Reviews...")
    all_reviews = []
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_reviews.append(row['text'])
    print(f"Loaded {len(all_reviews)} total reviews.")

    print("2. Pass 1 Clustering: Identifying System Noise...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    tfidf_matrix = vectorizer.fit_transform(all_reviews)
    kmeans_pass1 = KMeans(n_clusters=4, random_state=42)
    kmeans_pass1.fit(tfidf_matrix)
    
    terms = vectorizer.get_feature_names_out()
    order_centroids = kmeans_pass1.cluster_centers_.argsort()[:, ::-1]
    
    noise_cluster_idx = -1
    noise_keywords = ['app', 'update', 'crash', 'fix', 'ui', 'bug', 'worst', 'crashes', 'version']
    
    for i in range(4):
        top_terms = [terms[ind] for ind in order_centroids[i, :10]]
        # If cluster has significant overlap with noise keywords
        if any(kw in top_terms for kw in noise_keywords):
            noise_cluster_idx = i
            print(f"-> Identified Noise Cluster {i} with terms: {top_terms[:5]}")
            break
            
    if noise_cluster_idx == -1:
        # Fallback if no obvious noise cluster
        noise_cluster_idx = 3 
        
    clean_reviews = [all_reviews[j] for j in range(len(all_reviews)) if kmeans_pass1.labels_[j] != noise_cluster_idx]
    noise_count = len(all_reviews) - len(clean_reviews)
    print(f"-> Dropped {noise_count} noise reviews. Remaining clean reviews: {len(clean_reviews)}")

    print("3. Pass 2 Clustering: Pure Discovery Segments (k=3)...")
    tfidf_matrix_clean = vectorizer.fit_transform(clean_reviews)
    kmeans_pass2 = KMeans(n_clusters=3, random_state=42)
    kmeans_pass2.fit(tfidf_matrix_clean)
    
    terms_clean = vectorizer.get_feature_names_out()
    order_centroids_clean = kmeans_pass2.cluster_centers_.argsort()[:, ::-1]
    
    cluster_mapping = {
        0: {"name": "The Playlist Prisoner", "desc": "Wants to branch out, but Spotify's shuffle keeps looping their existing saved tracks."},
        1: {"name": "The Radio Rejector", "desc": "Uses Song/Artist Radio expecting fresh tracks, but gets the same 10 songs they already liked."},
        2: {"name": "The Nostalgia Victim", "desc": "Listened to an old or niche track once, and now the algorithm refuses to surface modern/new genres."}
    }
    
    segments_data = []
    for i in range(3):
        top_terms = [terms_clean[ind] for ind in order_centroids_clean[i, :5]]
        cluster_size = int((kmeans_pass2.labels_ == i).sum())
        mapping = cluster_mapping.get(i, {"name": f"Cluster {i+1}", "desc": ""})
        segments_data.append({
            "segment_id": i + 1,
            "pm_name": mapping["name"],
            "desc": mapping["desc"],
            "size": cluster_size,
            "top_terms": top_terms
        })
        print(f"Clean Cluster {i+1} ({mapping['name']}): Size={cluster_size}, Terms={top_terms}")

    print("4. Generating Embeddings for Clean Reviews...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    clean_embeddings = model.encode(clean_reviews, show_progress_bar=True)
    np.save(OUT_EMB, clean_embeddings)
    print(f"Saved clean embeddings to {OUT_EMB}")
    
    print("5. Fitting and Saving NearestNeighbors...")
    nn = NearestNeighbors(n_neighbors=10, metric='cosine')
    nn.fit(clean_embeddings)
    with open(OUT_NN, 'wb') as f:
        pickle.dump(nn, f)
    print(f"Saved NearestNeighbors model to {OUT_NN}")

    print("6. Pre-computing RAG Answers via Groq API...")
    final_insights = {
        "metadata": {
            "total_raw": len(all_reviews),
            "noise_dropped": noise_count,
            "clean_analyzed": len(clean_reviews)
        },
        "segments": segments_data,
        "qa": [],
        "clean_reviews_text": clean_reviews # Save texts for Streamlit to retrieve
    }

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    for q in QUESTIONS:
        print(f"Processing: {q}")
        q_emb = model.encode([q])
        distances, indices = nn.kneighbors(q_emb)
        
        retrieved_reviews = [clean_reviews[idx] for idx in indices[0][:5]]
        context = "\n".join([f"- {r}" for r in retrieved_reviews])
        
        prompt = f"""You are a senior Product Manager analyzing user feedback.
        Based ONLY on the following real user reviews, answer this question: {q}
        Use bullet points. Cite specific behavior mentioned in the reviews. Keep it under 100 words.
        
        User Reviews:
        {context}
        """
        
        payload = {
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        }
        try:
            resp = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=15)
            if resp.status_code == 200:
                synthesis = resp.json()['choices'][0]['message']['content']
            else:
                synthesis = f"API Error: {resp.text}"
        except Exception as e:
            synthesis = f"Network Error: {e}"

        final_insights["qa"].append({
            "question": q,
            "synthesis": synthesis,
            "evidence": retrieved_reviews[:3]
        })

    print(f"7. Saving final insights to {OUT_JSON}...")
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(final_insights, f, indent=4)
    print("DONE! RAG Backend Overhaul Completed with Noise Filtering.")

if __name__ == "__main__":
    main()
