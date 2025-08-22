# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 2. Load Data
df = pd.read_csv('Mall_Customers.csv')

# 3. Preprocessing
df.drop('CustomerID', axis=1, inplace=True)

# Encode Gender
df['Gender'] = LabelEncoder().fit_transform(df['Gender'])  # Male=1, Female=0

# Feature Scaling
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df)

# 4. Elbow Method to Determine Optimal K
wcss = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()

# 5. Silhouette Score for K evaluation
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(scaled_features)
    sil_score = silhouette_score(scaled_features, labels)
    print(f'Silhouette Score for k={k}: {sil_score:.4f}')

# 6. Fit KMeans with optimal k (assume k=5 from Elbow/Silhouette)
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled_features)

# 7. Cluster Profiling
cluster_profile = df.groupby('Cluster').agg({
    'Age': ['mean', 'min', 'max'],
    'Annual Income (k$)': ['mean', 'min', 'max'],
    'Spending Score (1-100)': ['mean', 'min', 'max'],
    'Gender': lambda x: f"{(x.sum()/len(x))*100:.1f}% Male"
})
print(cluster_profile)

# 8. 2D Visualization (Income vs Spending)
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='Annual Income (k$)', y='Spending Score (1-100)',
    hue='Cluster', data=df, palette='Set2', s=100
)
plt.title('Customer Segments')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score')
plt.legend(title='Cluster')
plt.grid(True)
plt.show()

# 9. PCA for 2D Visualization
pca = PCA(n_components=2)
pca_components = pca.fit_transform(scaled_features)
df['PCA1'] = pca_components[:, 0]
df['PCA2'] = pca_components[:, 1]

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x='PCA1', y='PCA2', hue='Cluster',
    data=df, palette='tab10', s=100
)
plt.title('Clusters Visualized using PCA')
plt.grid(True)
plt.show()
