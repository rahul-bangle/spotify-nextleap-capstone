import csv
import os
import numpy as np
from sentence_transformers import SentenceTransformer

# Paths
base_path = r'C:\Users\rahul\OneDrive\Desktop\NextLeap_Capstone_V2\Assets'
file_path = os.path.join(base_path, 'Curated_Discovery_Reviews.csv')
out_path = os.path.join(base_path, 'review_embeddings.npy')

print("1. Reading curated reviews...")
texts = []
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row['text'])
    print(f"Successfully loaded {len(texts)} reviews.")
except Exception as e:
    print(f"Error reading file: {e}")
    exit(1)

print("2. Loading the SentenceTransformer model (all-MiniLM-L6-v2)...")
try:
    # This will download the model weights (~80MB) if not already cached
    model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

print("3. Converting text to embeddings (Vectors)...")
try:
    # Encode all texts
    embeddings = model.encode(texts, show_progress_bar=True)
    
    # Save to a NumPy file for Streamlit to load instantly later
    np.save(out_path, embeddings)
    print(f"SUCCESS! Saved embeddings of shape {embeddings.shape} to {out_path}")
except Exception as e:
    print(f"Error during encoding/saving: {e}")
