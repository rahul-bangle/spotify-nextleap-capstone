import csv
import re
import os
from collections import Counter

base_path = r'C:\Users\rahul\OneDrive\Desktop\NextLeap_Capstone_V2\Assets'
file_path = os.path.join(base_path, 'Curated_Discovery_Reviews.csv')

# Expanded stop words to remove generic terms
stop_words = set([
    "the", "and", "to", "i", "a", "it", "of", "is", "spotify", "for", "in", "my", "this", "that", "on", 
    "but", "with", "they", "you", "app", "have", "not", "so", "just", "like", "music", "songs", "are", 
    "me", "it's", "be", "was", "if", "or", "can", "as", "all", "about", "up", "out", "from", "do", "we", 
    "at", "what", "would", "when", "an", "your", "more", "now", "same", "get", "play", "only", "even", 
    "because", "why", "their", "how", "no", "one", "song", "listen", "listening", "playing", "time", 
    "really", "don't", "can't", "been", "much", "too", "every", "some", "which", "will", "has", "make"
])

bigrams = []
words = []

try:
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row['text'].lower()
            tokens = re.findall(r'\b[a-z]{3,}\b', text)
            filtered_tokens = [w for w in tokens if w not in stop_words]
            words.extend(filtered_tokens)
            
            # Create bigrams
            for i in range(len(filtered_tokens)-1):
                bigrams.append(f"{filtered_tokens[i]} {filtered_tokens[i+1]}")
                
    common_words = Counter(words).most_common(20)
    common_bigrams = Counter(bigrams).most_common(15)
    
    print("--- TOP SINGLE KEYWORDS ---")
    for w, c in common_words:
        print(f"{w}: {c}")
        
    print("\n--- TOP PHRASES (BIGRAMS) ---")
    for b, c in common_bigrams:
        print(f"{b}: {c}")
        
except Exception as e:
    print(f"Error: {e}")