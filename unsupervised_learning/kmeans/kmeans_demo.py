import logging
import os
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np

# 设置日志格式和级别
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def generate_data(n_samples=300, centers=3, random_state=42):
    """
    Generate synthetic data for clustering.

    Args:
        n_samples (int): Number of samples to generate.
        centers (int): Number of cluster centers.
        random_state (int): Random seed.
    Returns:
        X (np.ndarray): Generated features.
        y (np.ndarray): True cluster labels.
    """
    # 生成聚类用的合成数据
    X, y = make_blobs(n_samples=n_samples, centers=centers, random_state=random_state)
    logging.info(f"Generated synthetic data with {n_samples} samples and {centers} centers.")
    return X, y


def run_kmeans(X, n_clusters=3, random_state=42):
    """
    Run KMeans clustering on the data.

    Args:
        X (np.ndarray): Features.
        n_clusters (int): Number of clusters.
        random_state (int): Random seed.
    Returns:
        kmeans (KMeans): Trained KMeans model.
        y_pred (np.ndarray): Predicted cluster labels.
    """

    # 运行KMeans聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    y_pred = kmeans.fit_predict(X)
    logging.info(f"Ran KMeans clustering with {n_clusters} clusters.")
    return kmeans, y_pred

def plot_clusters(X, y_pred, centers, save_path):
    """
    Plot the clustering results and save the figure.

    Args:
        X (np.ndarray): Features.
        y_pred (np.ndarray): Predicted cluster labels.
        centers (np.ndarray): Cluster centers.
        save_path (str): Path to save the plot image.
    Returns:
        None
    """
    # 可视化聚类结果
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis', marker='o', edgecolor='k', s=50)
    plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=200, label='Centers')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('KMeans Clustering Result')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Saved cluster plot to {save_path}.")

def plot_raw_data(X, save_path):
    """
    Plot the raw data points (before clustering) and save the figure.

    Args:
        X (np.ndarray): Features.
        save_path (str): Path to save the plot image.
    Returns:
        None
    """
    # 画原始数据分布，统一颜色
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], color='gray', marker='o', edgecolor='k', s=50, label='Raw Data')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Raw Data Distribution (Before Clustering)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Saved raw data plot to {save_path}.")

def plot_clusters(X, y_pred, centers, save_path):
    """
    Plot the clustering results and save the figure.

    Args:
        X (np.ndarray): Features.
        y_pred (np.ndarray): Predicted cluster labels.
        centers (np.ndarray): Cluster centers.
        save_path (str): Path to save the plot image.
    Returns:
        None
    """
    # 可视化聚类结果
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis', marker='o', edgecolor='k', s=50)
    plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=200, label='Centers')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('KMeans Clustering Result')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Saved cluster plot to {save_path}.")

def plot_raw_data(X, save_path):
    """
    Plot the raw data points (before clustering) and save the figure.

    Args:
        X (np.ndarray): Features.
        save_path (str): Path to save the plot image.
    Returns:
        None
    """
    # 画原始数据分布，统一颜色
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], color='gray', marker='o', edgecolor='k', s=50, label='Raw Data')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Raw Data Distribution (Before Clustering)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)


# 新增：原始数据分布图函数
def plot_raw_data(X, save_path):
    """
    Plot the raw data points (before clustering) and save the figure.

    Args:
        X (np.ndarray): Features.
        save_path (str): Path to save the plot image.
    Returns:
        None
    """
    # 画原始数据分布，统一颜色
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], color='gray', marker='o', edgecolor='k', s=50, label='Raw Data')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Raw Data Distribution (Before Clustering)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Saved raw data plot to {save_path}.")


def main():
    """
    Main function to run the KMeans demo.
    """
    # 获取当前脚本目录，所有输出都保存在kmeans目录下
    save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    # 生成数据
    X, y_true = generate_data()


    # 保存原始数据和真实标签
    import pandas as pd
    df = pd.DataFrame(X, columns=["feature1", "feature2"])
    df['true_label'] = y_true
    data_csv_path = os.path.join(save_dir, "kmeans_data_vectors.csv")
    df.to_csv(data_csv_path, index=False)
    logging.info(f"Saved data vectors to {data_csv_path}.")

    # 可视化原始数据分布（未聚类，统一颜色）
    plot_raw_data(X, os.path.join(save_dir, "kmeans_raw_data.png"))

    # 运行KMeans
    kmeans, y_pred = run_kmeans(X)

    # 保存聚类标签
    df['cluster_label'] = y_pred
    cluster_csv_path = os.path.join(save_dir, "kmeans_cluster_result.csv")
    df.to_csv(cluster_csv_path, index=False)
    logging.info(f"Saved cluster result to {cluster_csv_path}.")

    # 可视化聚类结果
    plot_clusters(X, y_pred, kmeans.cluster_centers_, os.path.join(save_dir, "kmeans_result.png"))

if __name__ == "__main__":
    main()
