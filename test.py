import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import torchvision.transforms.functional as TF

from data import AcouslicAIDataModule
from train import MultiTaskModel, get_encoder_and_transforms, is_transformer_model
from utils import init_logger

# 导入 tsne 模块
from tsne import plot_tsne, plot_umap

# ===== 腹围测量所需库 =====
from skimage import measure
import math

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
init_logger()

import warnings
warnings.filterwarnings("ignore")

def parse_args():
    parser = argparse.ArgumentParser(description="测试模型")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型权重文件路径 (.pth)")
    parser.add_argument("--config", type=str, default=None,
                        help="训练配置文件路径 (.json)")
    parser.add_argument("--data_dir", type=str, default="data/acouslic-ai/workshop",
                        help="数据目录")
    parser.add_argument("--model_name", type=str, default="resnet50",
                        choices=["resnet50", "vit_base_patch16_224" ],
                        help="特征提取器名称")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="批次大小")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="数据加载进程数")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu", "mps"],
                        help="计算设备")
    parser.add_argument("--output_dir", type=str, default="test_results",
                        help="结果保存目录")
    parser.add_argument("--num_vis_samples", type=int, default=10,
                        help="分割可视化样本数量")
    parser.add_argument("--no_tsne", action="store_true",
                        help="禁用 t-SNE 可视化（默认启用）")
    parser.add_argument("--visual_method", type=str, default="umap",
                        choices=["tsne", "umap"],
                        help="特征可视化方法")
    return parser.parse_args()


# ============================================================
# 腹围测量函数
# ============================================================
def compute_abdominal_circumference(mask, pixel_spacing=0.28):
    """
    根据分割掩码计算腹围（单位：mm）
    
    Args:
        mask: 二值掩码 [H, W]，0/1 或 0/255
        pixel_spacing: 像素间距 (mm/pixel)，ACOUSLIC为0.28
    
    Returns:
        circumference_mm: 腹围 (mm)，计算失败返回 None
        params: 椭圆参数 (xc, yc, a, b, theta)
    """
    # 确保是二值掩码
    if mask.max() > 1:
        mask = (mask > 0.5).astype(np.uint8)
    
    # 提取轮廓
    contours = measure.find_contours(mask, 0.5)
    if len(contours) == 0:
        return None, None
    
    # 取最大轮廓
    contour = max(contours, key=len)
    
    if len(contour) < 5:
        return None, None
    
    try:
        from skimage.measure import EllipseModel
        ellipse = EllipseModel()
        ellipse.estimate(contour)
        params = ellipse.params  # (xc, yc, a, b, theta)
        xc, yc, a, b, theta = params
        
        # Ramanujan 近似公式计算椭圆周长
        h = ((a - b) ** 2) / ((a + b) ** 2)
        circumference_pixels = math.pi * (a + b) * (1 + 3*h / (10 + math.sqrt(4 - 3*h)))
        
        # 转换为毫米
        circumference_mm = circumference_pixels * pixel_spacing
        
        return circumference_mm, params
    except:
        return None, None


def evaluate_classification(model, test_loader, device, output_dir, visual_method="tsne", save_tsne=True):
    """评估分类任务"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_features = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="分类评估"):
            images = batch["image"].to(device)
            labels = batch["label"].cpu().numpy()
            
            outputs = model(images)
            
            # 提取分类特征
            features = model.encoder(images).cpu().numpy()
            all_features.extend(features)
            
            # 处理 logits
            logits = outputs["logits"]
            if logits.dim() == 1:
                logits = logits.unsqueeze(1)
            logits = logits.cpu().numpy()
            
            probs = 1 / (1 + np.exp(-logits))
            preds = (probs > 0.5).astype(np.float32)
            
            all_preds.extend(preds.flatten())
            all_labels.extend(labels.flatten())
            all_probs.extend(probs.flatten())
    
    all_features = np.array(all_features)
    all_labels = np.array(all_labels)
    
    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    logger.info("=" * 60)
    logger.info("分类结果:")
    logger.info(f"  Accuracy:  {accuracy:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1-Score:  {f1:.4f}")
    logger.info("=" * 60)
    logger.info("混淆矩阵:")
    logger.info(cm)
    
    # 保存结果
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存混淆矩阵图
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    logger.info(f"混淆矩阵图已保存: {output_dir / 'confusion_matrix.png'}")
    
    # 保存详细结果
    results = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist()
    }
    with open(output_dir / "classification_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # ===== t-SNE / UMAP 可视化 =====
    if save_tsne and len(all_features) > 0:
        try:
            if visual_method == "tsne":
                tsne_path = output_dir / "tsne_visualization.png"
                plot_tsne(
                    features=all_features,
                    labels=all_labels,
                    output_path=str(tsne_path),
                    title="t-SNE of Classification Features"
                )
            elif visual_method == "umap":
                umap_path = output_dir / "umap_visualization.png"
                plot_umap(
                    features=all_features,
                    labels=all_labels,
                    output_path=str(umap_path),
                    title="UMAP of Classification Features"
                )
        except Exception as e:
            logger.warning(f"特征可视化绘制失败: {e}")
    
    return results


def evaluate_segmentation(model, test_loader, device, output_dir, num_samples=10):
    """评估分割任务并保存可视化结果（只评估有标注的样本），同时计算腹围"""
    model.eval()
    dice_scores = []
    circumference_errors = []
    gt_circ_values = []
    pred_circ_values = []
    
    vis_dir = Path(output_dir) / "segmentation_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    saved_count = 0
    total_valid = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="分割评估")):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            
            outputs = model(images)
            seg_logits = outputs["seg_logits"]
            
            for i in range(images.size(0)):
                mask_i = masks[i]
                
                if mask_i.sum() > 0:
                    total_valid += 1
                    seg_logit_i = seg_logits[i].unsqueeze(0)
                    
                    # 计算 Dice
                    probs = torch.sigmoid(seg_logit_i)
                    preds = (probs > 0.5).float()
                    
                    preds_flat = preds.view(preds.size(0), -1)
                    masks_flat = mask_i.view(1, -1)
                    
                    intersection = (preds_flat * masks_flat).sum(dim=1)
                    union = preds_flat.sum(dim=1) + masks_flat.sum(dim=1)
                    dice = (2.0 * intersection + 1e-7) / (union + 1e-7)
                    dice_scores.append(dice.item())
                    
                    # 计算腹围
                    gt_mask = masks[i].cpu().numpy().squeeze()
                    pred_mask = preds[0].cpu().numpy().squeeze()
                    
                    gt_mask = (gt_mask > 0.5).astype(np.uint8)
                    pred_mask = (pred_mask > 0.5).astype(np.uint8)
                    
                    gt_circ, _ = compute_abdominal_circumference(gt_mask)
                    pred_circ, _ = compute_abdominal_circumference(pred_mask)
                    
                    if gt_circ is not None:
                        gt_circ_values.append(gt_circ)
                    
                    if pred_circ is not None:
                        pred_circ_values.append(pred_circ)
                        if gt_circ is not None:
                            error = abs(pred_circ - gt_circ) / gt_circ * 100
                            circumference_errors.append(error)
                    
                    # ===== 保存可视化 =====
                    if saved_count < num_samples:
                        img = images[i].cpu()
                        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                        gt_mask_vis = masks[i].cpu()
                        pred_mask_vis = torch.sigmoid(seg_logits[i]).cpu() > 0.5
                        
                        # 保存原图、真实掩码、预测掩码
                        TF.to_pil_image(img).save(vis_dir / f"sample_{saved_count}_image.png")
                        TF.to_pil_image(gt_mask_vis.float()).save(vis_dir / f"sample_{saved_count}_gt.png")
                        TF.to_pil_image(pred_mask_vis.float()).save(vis_dir / f"sample_{saved_count}_pred.png")
                        
                        # ===== 叠加图：画面内部显示所有信息 =====
                        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
                        ax.imshow(img.permute(1, 2, 0).numpy())
                        
                        pred_np = pred_mask_vis.squeeze().numpy()
                        contours = measure.find_contours(pred_np, 0.5)
                        
                        # 绘制红色轮廓
                        for contour in contours:
                            ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='red')
                        
                        # ===== 信息面板（左上角） =====
                        info_lines = [
                            f"Dice: {dice.item():.3f}",
                            f"Pred AC: {pred_circ:.1f}mm" if pred_circ is not None else "Pred AC: N/A",
                            f"GT AC: {gt_circ:.1f}mm" if gt_circ is not None else "GT AC: N/A"
                        ]
                        info_text = "\n".join(info_lines)
                        
                        ax.text(0.02, 0.98, info_text,
                                transform=ax.transAxes,
                                fontsize=10,
                                verticalalignment='top',
                                horizontalalignment='left',
                                color='black',
                                fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.5',
                                          facecolor='white',
                                          edgecolor='black',
                                          alpha=0.85))
                        
                        ax.axis('off')
                        plt.tight_layout()
                        plt.savefig(vis_dir / f"sample_{saved_count}_overlay.png", dpi=150)
                        plt.close()
                        
                        saved_count += 1
    
    # ===== 统计结果 =====
    avg_dice = np.mean(dice_scores) if dice_scores else 0.0
    avg_circ_error = np.mean(circumference_errors) if circumference_errors else None
    avg_gt_circ = np.mean(gt_circ_values) if gt_circ_values else None
    avg_pred_circ = np.mean(pred_circ_values) if pred_circ_values else None
    
    logger.info("=" * 60)
    logger.info(f"有标注样本数: {total_valid}")
    logger.info(f"分割结果 - 平均 Dice 分数: {avg_dice:.4f}")
    
    if avg_circ_error is not None:
        logger.info(f"腹围测量 - 平均相对误差: {avg_circ_error:.2f}%")
        logger.info(f"腹围测量 - 平均真实值: {avg_gt_circ:.2f} mm")
        logger.info(f"腹围测量 - 平均预测值: {avg_pred_circ:.2f} mm")
    else:
        logger.info("腹围测量: 未能计算有效值（可能所有样本轮廓提取失败）")
    
    logger.info(f"分割可视化已保存至: {vis_dir}")
    logger.info("=" * 60)
    
    return {
        "dice": avg_dice,
        "valid_count": total_valid,
        "circ_error": avg_circ_error,
        "avg_gt_circ": avg_gt_circ,
        "avg_pred_circ": avg_pred_circ
    }


def test():
    args = parse_args()
    
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"使用设备: {device}")
    
    if args.config:
        with open(args.config, "r") as f:
            config = json.load(f)
        logger.info(f"已加载配置: {args.config}")
    else:
        config = {}
        logger.warning("未提供配置文件，使用默认参数")
    
    model_name = config.get("model_name", "resnet50")
    task = config.get("task", "classification")
    freeze_encoder = config.get("freeze_encoder", False)
    use_pretrained = config.get("use_pretrained", True)

    if args.model_name is not None:
        model_name = args.model_name
        logger.info(f"使用命令行指定的模型: {model_name}")

    # 获取 encoder 和 input_dim
    encoder, image_size, image_transform = get_encoder_and_transforms(model_name, use_pretrained)

    if hasattr(encoder, "num_features"):
        input_dim = encoder.num_features
    elif hasattr(encoder, "embed_dim"):
        input_dim = encoder.embed_dim
    else:
        dummy_input = torch.randn(1, 3, image_size, image_size)
        with torch.no_grad():
            dummy_output = encoder(dummy_input)
            input_dim = dummy_output.shape[-1]
    logger.info(f"实际特征维度: {input_dim}")
    
    model = MultiTaskModel(
        model_name=model_name,
        encoder=encoder,
        input_dim=input_dim,
        num_classes=1,
        task=task,
        freeze_encoder=freeze_encoder
    )
    
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"检查点文件不存在: {checkpoint}")
    
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    
    model.to(device)
    logger.info(f"已加载模型权重: {checkpoint}")
    
    data_module = AcouslicAIDataModule(
        data_dir=Path(args.data_dir),
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        use_augmentation=False,
        image_transform=image_transform,
        mask_transform=None,
    )
    data_module.setup()
    test_loader = data_module.test_dataloader()
    
    task_suffix = ""
    if task == "classification":
        task_suffix = "classification"
    elif task == "segmentation":
        task_suffix = "segmentation"
    else:
        task_suffix = "both"

    vis_suffix = args.visual_method
    folder_name = f"{model_name}_{task_suffix}_{vis_suffix}"
    output_dir = Path(args.output_dir) / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 评估分类任务
    if task in ["classification", "both"]:
        save_tsne = not args.no_tsne
        results = evaluate_classification(
            model, test_loader, device, output_dir,
            visual_method=args.visual_method,
            save_tsne=save_tsne
        )
        
        with open(output_dir / "summary.txt", "w") as f:
            f.write(f"模型: {model_name}\n")
            f.write(f"任务: {task}\n")
            f.write(f"检查点: {checkpoint}\n")
            f.write("-" * 40 + "\n")
            f.write(f"Accuracy:  {results['accuracy']:.4f}\n")
            f.write(f"Precision: {results['precision']:.4f}\n")
            f.write(f"Recall:    {results['recall']:.4f}\n")
            f.write(f"F1-Score:  {results['f1_score']:.4f}\n")
    
    # 评估分割任务
    if task in ["segmentation", "both"]:
        seg_results = evaluate_segmentation(model, test_loader, device, output_dir, args.num_vis_samples)
        with open(output_dir / "summary.txt", "a") as f:
            f.write(f"Dice Score: {seg_results['dice']:.4f}\n")
            if seg_results['circ_error'] is not None:
                f.write(f"腹围平均相对误差: {seg_results['circ_error']:.2f}%\n")
                f.write(f"平均真实腹围: {seg_results['avg_gt_circ']:.2f} mm\n")
                f.write(f"平均预测腹围: {seg_results['avg_pred_circ']:.2f} mm\n")
    
    logger.info(f"测试完成! 结果保存在: {output_dir}")


if __name__ == "__main__":
    test()