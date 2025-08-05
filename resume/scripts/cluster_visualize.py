# cluster_visualize.py
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import seaborn as sns


def cluster_embeddings(embeddings, num_clusters=5):
    """Cluster BERT embeddings using KMeans."""
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    labels = kmeans.fit_predict(embeddings)
    return labels


def visualize_tsne(embeddings, labels):
    """Visualize embeddings with t-SNE."""
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    reduced = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=labels, palette='Set2')
    plt.title("Resume Embedding Clusters (t-SNE)")
    plt.savefig("outputs/clustered_resume_plot.png")
    plt.show()
