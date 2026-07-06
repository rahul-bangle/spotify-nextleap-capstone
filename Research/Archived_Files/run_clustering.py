import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import os

base_path = r"C:\Users\rahul\OneDrive\Desktop\NextLeap_Capstone_V2"
csv_path = os.path.join(base_path, "Assets", "Curated_Discovery_Reviews.csv")
out_path = os.path.join(base_path, "Research", "Clustered_Discovery_Reviews.csv")

df = pd.read_csv(csv_path)

# Vectorize
vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
X = vectorizer.fit_transform(df['text'].fillna(''))

# K-Means
kmeans = KMeans(n_clusters=4, random_state=42)
df['cluster'] = kmeans.fit_predict(X)

df.to_csv(out_path, index=False)

order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
terms = vectorizer.get_feature_names_out()
for i in range(4):
    print(f"Cluster {i} Size: {len(df[df['cluster'] == i])}")
    print(f"Top terms: {[terms[ind] for ind in order_centroids[i, :5]]}\n")
