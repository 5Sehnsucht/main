import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def plot_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    output_path: str,
    perplexity: int = 30,
    random_state: int = 42,
    max_samples: int = 5000,
    title: str = "t-SNE Visualization",
):
    """
    绘制 t-SNE 可视化图
    
    Args:
        features: 特征矩阵 [N, D]
        labels: 标签 [N]
        output_path: 保存路径
        perplexity: t-SNE perplexity 参数
        random_state: 随机种子
        max_samples: 最大采样数量（加速计算）
        title: 图表标题
    """
    logger.info("正在计算 t-SNE 降维...")
    
    # 确保是 numpy 数组
    if isinstance(features, torch.Tensor):
        features = features.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    labels = labels.squeeze().astype(np.uint8)
    
    # 如果样本太多，随机采样
    if len(features) > max_samples:
        indices = np.random.choice(len(features), max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]
        logger.info(f"采样 {max_samples} 个样本用于 t-SNE")
    
    # 标准化
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # 如果特征维度太高（>50），先用 PCA 降维
    if features_scaled.shape[1] > 50:
        logger.info("特征维度较高，先用 PCA 降到 50 维...")
        pca = PCA(n_components=50, random_state=random_state)
        features_scaled = pca.fit_transform(features_scaled)
    
    # t-SNE 降维
    # perplexity 不能大于样本数减1
    actual_perplexity = min(perplexity, len(features) - 1)
    tsne = TSNE(
        n_components=2,
        perplexity=actual_perplexity,
        random_state=random_state,
        max_iter=1000,
        verbose=0,
    )
    X_tsne = tsne.fit_transform(features_scaled)
    
    # 绘图
    plt.figure(figsize=(10, 8), dpi=120)
    
    unique_labels = np.unique(labels)
    palette = sns.color_palette("Set1", len(unique_labels))
    
    label_names = {0: "Negative", 1: "Positive"}
    
    for i, label in enumerate(unique_labels):
        idx = labels == label
        plt.scatter(
            X_tsne[idx, 0],
            X_tsne[idx, 1],
            label=label_names.get(label, f"Class {label}"),
            s=70,
            linewidths=0.5,
            alpha=0.8,
            color=palette[i],
            edgecolors="none",
        )
    
    plt.xticks([])
    plt.yticks([])
    plt.box(False)
    plt.grid(False)
    plt.legend(frameon=False, fontsize=16, loc="best")
    plt.title(title, fontsize=14)
    plt.tight_layout()
    
    # 保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"t-SNE 图已保存: {output_path}")


def plot_umap(
    features: np.ndarray,
    labels: np.ndarray,
    output_path: str,
    n_neighbors: int = 15,
    random_state: int = 42,
    max_samples: int = 5000,
    title: str = "UMAP Visualization",
):
    """
    绘制 UMAP 可视化图（需要安装 umap-learn）
    
    Args:
        features: 特征矩阵 [N, D]
        labels: 标签 [N]
        output_path: 保存路径
        n_neighbors: UMAP n_neighbors 参数
        random_state: 随机种子
        max_samples: 最大采样数量
        title: 图表标题
    """
    try:
        import umap
    except ImportError:
        logger.error("请安装 umap-learn: pip install umap-learn")
        return
    
    logger.info("正在计算 UMAP 降维...")
    
    if isinstance(features, torch.Tensor):
        features = features.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    labels = labels.squeeze().astype(np.uint8)
    
    if len(features) > max_samples:
        indices = np.random.choice(len(features), max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]
    
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    if features_scaled.shape[1] > 50:
        pca = PCA(n_components=50, random_state=random_state)
        features_scaled = pca.fit_transform(features_scaled)
    
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        random_state=random_state,
    )
    X_umap = reducer.fit_transform(features_scaled)
    
    plt.figure(figsize=(10, 8), dpi=120)
    
    unique_labels = np.unique(labels)
    palette = sns.color_palette("Set1", len(unique_labels))
    label_names = {0: "Negative", 1: "Positive"}
    
    for i, label in enumerate(unique_labels):
        idx = labels == label
        plt.scatter(
            X_umap[idx, 0],
            X_umap[idx, 1],
            label=label_names.get(label, f"Class {label}"),
            s=70,
            linewidths=0.5,
            alpha=0.8,
            color=palette[i],
            edgecolors="none",
        )
    
    plt.xticks([])
    plt.yticks([])
    plt.box(False)
    plt.grid(False)
    plt.legend(frameon=False, fontsize=16, loc="best")
    plt.title(title, fontsize=14)
    plt.tight_layout()
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"UMAP 图已保存: {output_path}")