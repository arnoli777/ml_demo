import logging
import os
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

# 设置日志格式和级别
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_and_split_data(test_size=0.2, random_state=42):
    """
    Load the Iris dataset and split it into train and test sets.

    Args:
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed.
    Returns:
        X_train (np.ndarray): Training features.
        X_test (np.ndarray): Test features.
        y_train (np.ndarray): Training labels.
        y_test (np.ndarray): Test labels.
    """
    # 加载鸢尾花数据集
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=test_size, random_state=random_state)
    logging.info("Loaded Iris dataset and performed train-test split.")
    return X_train, X_test, y_train, y_test


def train_knn_classifier(X_train, y_train, n_neighbors=3):
    """
    Train a K-Nearest Neighbors classifier.

    Args:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels.
        n_neighbors (int): Number of neighbors to use.
    Returns:
        model (KNeighborsClassifier): Trained KNN model.
    """
    # 训练KNN分类器
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    logging.info(f"Trained KNN classifier with n_neighbors={n_neighbors}.")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model and return accuracy.

    Args:
        model (KNeighborsClassifier): Trained KNN model.
        X_test (np.ndarray): Test features.
        y_test (np.ndarray): Test labels.
    Returns:
        accuracy (float): Accuracy score.
    """
    # 预测并计算准确率
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    logging.info(f"Model accuracy: {accuracy:.4f}")
    return accuracy


def plot_iris_data(X, y, save_path):
    """
    Plot the Iris dataset (first two features) and save the figure.

    Args:
        X (np.ndarray): Features.
        y (np.ndarray): Labels.
        save_path (str): Path to save the plot image.
    Returns:
        None
    """
    # 只画前两个特征
    plt.figure(figsize=(8, 6))
    for i, color, label in zip(range(3), ['red', 'green', 'blue'], ['Setosa', 'Versicolor', 'Virginica']):
        plt.scatter(X[y == i, 0], X[y == i, 1], color=color, label=label)
    plt.xlabel('Sepal length')
    plt.ylabel('Sepal width')
    plt.title('Iris Dataset (First Two Features)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Saved Iris data plot to {save_path}.")


def main():
    """
    Main function to run the KNN demo.
    """
    # 创建保存目录
    save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    # 加载和分割数据
    X_train, X_test, y_train, y_test = load_and_split_data()

    # 保存训练集和测试集向量到csv
    import pandas as pd
    train_df = pd.DataFrame(X_train, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
    train_df['label'] = y_train
    train_csv_path = os.path.join(save_dir, "iris_train_vectors.csv")
    train_df.to_csv(train_csv_path, index=False)
    logging.info(f"Saved train vectors to {train_csv_path}.")

    test_df = pd.DataFrame(X_test, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
    test_df['label'] = y_test
    test_csv_path = os.path.join(save_dir, "iris_test_vectors.csv")
    test_df.to_csv(test_csv_path, index=False)
    logging.info(f"Saved test vectors to {test_csv_path}.")

    # 可视化训练集
    plot_iris_data(X_train, y_train, os.path.join(save_dir, "iris_train.png"))

    # 可视化测试集
    plot_iris_data(X_test, y_test, os.path.join(save_dir, "iris_test.png"))

    # 多种K值下训练和评估
    best_acc = 0
    best_k = 1
    for k in range(1, 16):
        model = train_knn_classifier(X_train, y_train, n_neighbors=k)
        acc = evaluate_model(model, X_test, y_test)
        logging.info(f"K={k}, accuracy={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_k = k
    logging.info(f"Best K: {best_k}, Best accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    main()
