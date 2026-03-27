import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load cleaned data
df = pd.read_csv("data/processed/311_cleaned.csv", low_memory=False)

# Remove missing values
df = df.dropna(subset=["Neighborhood", "response_time_hours"])

# Aggregate by neighborhood
agg = df.groupby("Neighborhood").agg(
    response_time_hours=("response_time_hours", "median"),
    request_count=("response_time_hours", "size")
).reset_index()

# Features
X = agg[["response_time_hours", "request_count"]]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
inertia = []
for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(range(2,7), inertia)
plt.title("Elbow Method")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.savefig("outputs/kmeans_elbow.png")
plt.close()

# Final model
kmeans = KMeans(n_clusters=3, random_state=42)
agg["cluster"] = kmeans.fit_predict(X_scaled)

# Cluster plot
plt.scatter(agg["request_count"], agg["response_time_hours"], c=agg["cluster"])
plt.xlabel("Request Count")
plt.ylabel("Median Response Time")
plt.title("K-Means Clustering")
plt.savefig("outputs/kmeans_clusters.png")
plt.close()

print("K-Means completed. Check outputs folder.")