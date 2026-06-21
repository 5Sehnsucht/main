import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm

from data import AcouslicAIDataModule
from utils import init_logger
import timm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
init_logger()


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="ACOUSLIC-AI 模型训练")
    
    # ===== 数据参数 =====
    parser.add_argument("--data_dir", type=str, default="data/acouslic-ai/workshop", help="数据目录路径")
    parser.add_argument("--output_dir", type=str, default="outputs", help="输出目录路径")
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载进程数")
    
    # ===== 训练参数 =====
    parser.add_argument("--max_epochs", type=int, default=5, help="最大训练轮数")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="学习率")
    parser.add_argument("--num_trials", type=int, default=1, help="重复实验次数")
    
    # ===== 模型参数 =====
    parser.add_argument("--model_name", type=str, default="resnet50",
                        choices=[
                            # ===== CNN =====
                            "resnet50",              # 经典CNN基线
    
                            # ===== Transformer =====
                            "vit_base_patch16_224",  # ViT标准版
                        ],
                        help="特征提取器名称")
    parser.add_argument("--task", type=str, default="segmentation",
                        choices=["classification", "segmentation", "both"],
                        help="任务类型")
    parser.add_argument("--freeze_encoder", action="store_true", help="是否冻结特征提取器")
    parser.add_argument("--use_pretrained", action="store_true", default=True, help="是否使用预训练权重")
    
    # ===== 调试参数 =====
    parser.add_argument("--debug_mode", action="store_true", help="调试模式")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu", "mps"])
    parser.add_argument("--seed", type=int, default=42)
    
    return parser.parse_args()


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def is_transformer_model(model_name: str) -> bool:
    """判断是否为 Transformer 类模型（ViT、Swin 等）"""
    transformer_keywords = ["vit", "swin", "deit", "cait"]
    return any(kw in model_name.lower() for kw in transformer_keywords)


def get_encoder_and_transforms(model_name: str, use_pretrained: bool):
    """获取特征提取器和对应的图像变换"""
    encoder = timm.create_model(model_name, pretrained=use_pretrained, num_classes=0)
    
    if hasattr(encoder, "default_cfg"):
        image_size = encoder.default_cfg.get("input_size", (3, 224, 224))[-1]
    else:
        image_size = 224
    
    try:
        from timm.data import resolve_data_config
        from timm.data.transforms_factory import create_transform
        config = resolve_data_config({}, model=encoder)
        transform = create_transform(**config)
    except:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    return encoder, image_size, transform


class MultiTaskModel(nn.Module):
    """
    多任务模型：自动根据模型类型选择合适的分割头
    - Transformer (ViT/Swin): 使用 EncoderWrapper + UNETR
    - CNN (ResNet/ConvNeXt/EfficientNet): 使用 U-Net
    """
    def __init__(self, model_name: str, encoder, input_dim: int, num_classes: int = 1,
                 task: str = "classification", freeze_encoder: bool = False):
        super().__init__()
        self.model_name = model_name
        self.task = task
        self.encoder = encoder
        self.is_transformer = is_transformer_model(model_name)
        
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # ===== 分类头 =====
        if task in ["classification", "both"]:
            self.classifier = nn.Linear(input_dim, num_classes)
        
        # ===== 分割头 =====
        if task in ["segmentation", "both"]:
            if self.is_transformer:
                # Transformer: 使用 EncoderWrapper + UNETR
                from embeddings import EncoderWrapper
                from model import UNETR
                self.seg_encoder = EncoderWrapper(encoder)
                self.decoder = UNETR(input_dim, num_classes, input_dim=3, init_filters=32)
                logger.info("分割使用 UNETR (Transformer)")
            else:
                # CNN: 使用 U-Net
                from embeddings import UNet
                self.decoder = UNet(n_channels=3, n_classes=num_classes, bilinear=False)
                logger.info("分割使用 U-Net (CNN)")
    
    def forward(self, x):
        results = {}
        
        if self.task == "classification":
            feat = self.encoder(x)
            results["logits"] = self.classifier(feat).squeeze()
            
        elif self.task == "segmentation":
            if self.is_transformer:
                embs = self.seg_encoder(x)
                results["seg_logits"] = self.decoder([x, *embs.values()])
            else:
                results["seg_logits"] = self.decoder(x)
            
        else:  # both
            # 分类分支
            feat = self.encoder(x)
            results["logits"] = self.classifier(feat).squeeze()
            
            # 分割分支
            if self.is_transformer:
                embs = self.seg_encoder(x)
                results["seg_logits"] = self.decoder([x, *embs.values()])
            else:
                results["seg_logits"] = self.decoder(x)
        
        return results


def train():
    args = parse_args()
    set_seed(args.seed)
    
    # ===== 设备检测 =====
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"使用 CUDA: {torch.cuda.get_device_name(0)}")
    elif args.device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("使用 Apple MPS 加速")
    else:
        device = torch.device("cpu")
        logger.info("使用 CPU")
    
    # ===== 输出目录 =====
    output_dir = Path(args.output_dir) / args.task / args.model_name
    run_dir = output_dir / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    logger.info(f"配置已保存: {run_dir / 'config.json'}")
    
    # ===== 获取编码器 =====
    encoder, image_size, image_transform = get_encoder_and_transforms(
        args.model_name, args.use_pretrained
    )
    
    # ===== 获取特征维度 =====
    if hasattr(encoder, "num_features"):
        input_dim = encoder.num_features
    elif hasattr(encoder, "embed_dim"):
        input_dim = encoder.embed_dim
    else:
        dummy_input = torch.randn(1, 3, image_size, image_size)
        with torch.no_grad():
            dummy_output = encoder(dummy_input)
            input_dim = dummy_output.shape[-1]
    
    logger.info(f"模型: {args.model_name}")
    logger.info(f"特征维度: {input_dim}")
    logger.info(f"图像尺寸: {image_size}")
    logger.info(f"模型类型: {'Transformer' if is_transformer_model(args.model_name) else 'CNN'}")
    
    # ===== 创建模型 =====
    model = MultiTaskModel(
        model_name=args.model_name,
        encoder=encoder,
        input_dim=input_dim,
        num_classes=1,
        task=args.task,
        freeze_encoder=args.freeze_encoder
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    
    # ===== 数据加载 =====
    data_module = AcouslicAIDataModule(
        data_dir=Path(args.data_dir),
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        use_augmentation=True,
        image_transform=image_transform,
        mask_transform=None,
    )
    data_module.setup()
    
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()
    
    # ===== 损失函数 =====
    cls_loss_fn = nn.BCEWithLogitsLoss()
    import segmentation_models_pytorch as smp
    seg_loss_fn = smp.losses.DiceLoss(mode="multilabel", from_logits=True)
    
    # ===== 优化器 =====
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )
    
    # ===== 训练循环 =====
    best_val_loss = float("inf")
    best_model_state = None
    
    logger.info("=" * 60)
    logger.info("开始训练...")
    logger.info("=" * 60)
    
    for epoch in range(1, args.max_epochs + 1):
        # ---------- 训练 ----------
        model.train()
        train_loss = 0.0
        train_start = time.time()
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.max_epochs}")
        for batch in progress_bar:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            
            outputs = model(images)
            
            loss = 0.0
            if args.task in ["classification", "both"]:
                cls_loss = cls_loss_fn(outputs["logits"], labels.float().squeeze())
                loss += cls_loss
            
            if args.task in ["segmentation", "both"]:
                seg_loss = seg_loss_fn(outputs["seg_logits"], batch["mask"].to(device))
                loss += seg_loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})
        
        train_loss /= len(train_loader)
        train_time = time.time() - train_start
        
        # ---------- 验证 ----------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                outputs = model(images)
                
                loss = 0.0
                if args.task in ["classification", "both"]:
                    cls_loss = cls_loss_fn(outputs["logits"], batch["label"].to(device).float().squeeze())
                    loss += cls_loss
                if args.task in ["segmentation", "both"]:
                    seg_loss = seg_loss_fn(outputs["seg_logits"], batch["mask"].to(device))
                    loss += seg_loss
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # ---------- 学习率调度 ----------
        scheduler.step(val_loss)
        
        # ---------- 保存最佳模型 ----------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, run_dir / "best_model.pth")
            logger.info(f"最佳模型已保存 (val_loss: {best_val_loss:.4f})")
        
        # ---------- 打印日志 ----------
        logger.info(
            f"Epoch {epoch:2d}/{args.max_epochs} | "
            f"Time: {train_time:.2f}s | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )
    
    # ===== 保存最终模型 =====
    torch.save(model.state_dict(), run_dir / "final_model.pth")
    
    # ===== 测试 =====
    logger.info("=" * 60)
    logger.info("在测试集上评估...")
    logger.info("=" * 60)
    
    model.load_state_dict(best_model_state)
    model.eval()
    
    test_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images = batch["image"].to(device)
            outputs = model(images)
            
            loss = 0.0
            if args.task in ["classification", "both"]:
                cls_loss = cls_loss_fn(outputs["logits"], batch["label"].to(device).float().squeeze())
                loss += cls_loss
            if args.task in ["segmentation", "both"]:
                seg_loss = seg_loss_fn(outputs["seg_logits"], batch["mask"].to(device))
                loss += seg_loss
            test_loss += loss.item()
    
    test_loss /= len(test_loader)
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"最佳验证损失: {best_val_loss:.4f}")
    logger.info(f"训练完成! 结果保存在: {run_dir}")


if __name__ == "__main__":
    train()