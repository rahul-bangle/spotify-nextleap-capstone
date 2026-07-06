import json
import csv
import os
import re

base_path = r'C:\Users\rahul\OneDrive\Desktop\NextLeap_Capstone_V2\Assets'
file_path = os.path.join(base_path, 'updated_spotify_review.csv')
out_path = os.path.join(base_path, 'Curated_Discovery_Reviews.csv')

include_kw = ['algorithm', 'recommend', 'discover', 'repetitive', 'same songs', 'radio']
exclude_kw = ['ads', 'skip limit', 'premium', 'crash', 'podcast']

include_pattern = re.compile('|'.join(include_kw), re.IGNORECASE)
exclude_pattern = re.compile('|'.join(exclude_kw), re.IGNORECASE)

total_rows = 0
filtered_rows = []

try:
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            rating_str = row.get('Rating', '')
            if rating_str in ['1', '2', '3']:
                review_text = row.get('Cleaned_Review', '')
                if not review_text:
                    review_text = row.get('Review', '')
                
                # Length filter
                if len(review_text.split()) > 15:
                    if include_pattern.search(review_text) and not exclude_pattern.search(review_text):
                        # Keep it
                        filtered_rows.append({
                            'text': row.get('Review', ''),
                            'rating': rating_str,
                            'source': 'app_store',
                            'year': '2022'
                        })
                        
    print(f"Spotify Data: {total_rows} rows")
    print(f"Filtered Spotify Data: {len(filtered_rows)} rows")
    
    if filtered_rows:
        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['text', 'rating', 'source', 'year'])
            writer.writeheader()
            writer.writerows(filtered_rows)
        print("Saved Curated_Discovery_Reviews.csv")
        
except Exception as e:
    print(f"Error: {e}")
