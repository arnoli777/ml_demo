# VS Code Copilot 深度学习基础Demo

本项目展示了如何使用 VS Code Copilot 快速构建和运行经典的机器学习与无监督学习算法Demo。

## 目录结构

```
ml_demo/
├── supervised_learning/
│   └── knn/           # 监督学习：K近邻算法Demo
├── unsupervised_learning/
│   └── kmeans/        # 无监督学习：KMeans聚类Demo
```

## 依赖环境
- Python 3.10+
- numpy
- scikit-learn
- matplotlib
- pandas

建议使用conda或venv虚拟环境，所有依赖已在`llm`环境下测试通过。

## 使用方法

1. **克隆或下载本项目**
2. **进入对应Demo目录**
   - 监督学习KNN：`cd supervised_learning/knn`
   - 无监督学习KMeans：`cd unsupervised_learning/kmeans`
3. **运行Demo**
   ```bash
   # 以KNN为例
   python knn_demo.py
   # 以KMeans为例
   python kmeans_demo.py
   ```
4. **查看输出**
   - 所有图片和数据文件均保存在各自Demo目录下
   - 日志信息会输出到终端

## Demo说明

### 监督学习 - K近邻算法（KNN）
- 使用Iris鸢尾花数据集，自动遍历多种K值，输出每个K的准确率。
- 训练集、测试集向量和可视化图片均保存在`knn`目录下。
- 适合初学者理解KNN分类器的基本用法和参数调优。

### 无监督学习 - KMeans聚类
- 使用make_blobs生成合成聚类数据。
- 保存原始数据、聚类结果、聚类前后可视化图片到`kmeans`目录。
- 适合初学者理解KMeans聚类效果和数据分布。

---

> 本项目由 VS Code Copilot 辅助自动生成和完善，适合教学、实验和快速原型开发。
