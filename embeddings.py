import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip


class HF_VisualEncoderWithHooks(nn.Module):
    """
    REFERENCES:
    - https://github.com/huggingface/pytorch-image-models/blob/v1.0.19/timm/models/vision_transformer.py#L444
    """

    def __init__(self, visual_encoder):
        super().__init__()
        self.visual_encoder = visual_encoder
        self.hooks = []
        self.intermediate_outputs = {}

        self.width = self.visual_encoder.transformer.width
        self.grid_size = self.visual_encoder.grid_size

        # Register hooks when the class is initialized
        self._register_hooks()

    def _register_hooks(self):
        """
        Register hooks for the layers specified in self.layers_to_hook.
        """
        n_blocks = len(self.visual_encoder.transformer.resblocks)
        for layer_idx in [n_blocks // i - 1 for i in range(1, 5)]:
            layer = self.visual_encoder.transformer.resblocks[layer_idx]
            hook = layer.register_forward_hook(
                self._get_intermediate_output(f"layer_{layer_idx+1}")
            )
            self.hooks.append(hook)

    def _get_intermediate_output(self, layer_name):
        """
        Hook function to capture the intermediate output.
        """

        def hook(module, input, output):
            self.intermediate_outputs[layer_name] = output

        return hook

    def forward(self, x):
        """
        Perform the forward pass while capturing intermediate outputs.
        """
        # Reset intermediate outputs before forward pass
        self.intermediate_outputs = {}

        # Perform the forward pass of the VisionTransformer
        output = self.visual_encoder(x)

        list_keys = sorted(
            list(self.intermediate_outputs.keys()), key=lambda x: int(x.split("_")[1])
        )
        intermediate_outputs = [
            self.intermediate_outputs[key].permute(1, 0, 2)[1:] for key in list_keys
        ]

        return output, intermediate_outputs

    def remove_hooks(self):
        """
        Remove all hooks after usage.
        """
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


class TIMM_VisualEncoderWithHooks(nn.Module):
    """
    REFERENCES:
    - https://github.com/mlfoundations/open_clip/blob/v3.0.0/src/open_clip/transformer.py#L583
    """

    def __init__(self, visual_encoder):
        super().__init__()
        self.visual_encoder = visual_encoder
        self.hooks = []
        self.intermediate_outputs = {}

        self.width = self.visual_encoder.trunk.embed_dim
        self.grid_size = self.visual_encoder.trunk.patch_embed.grid_size

        # Register hooks when the class is initialized
        self._register_hooks()

    def _register_hooks(self):
        """
        Register hooks for the layers specified in self.layers_to_hook.
        """
        n_blocks = len(self.visual_encoder.trunk.blocks)
        for layer_idx in [n_blocks // i - 1 for i in range(1, 5)]:
            layer = self.visual_encoder.trunk.blocks[layer_idx]
            hook = layer.register_forward_hook(
                self._get_intermediate_output(f"layer_{layer_idx+1}")
            )
            self.hooks.append(hook)

    def _get_intermediate_output(self, layer_name):
        """
        Hook function to capture the intermediate output.
        """

        def hook(module, input, output):
            self.intermediate_outputs[layer_name] = output

        return hook

    def forward(self, x):
        """
        Perform the forward pass while capturing intermediate outputs.
        """
        # Reset intermediate outputs before forward pass
        self.intermediate_outputs = {}

        # Perform the forward pass of the VisionTransformer
        output = self.visual_encoder(x)

        list_keys = sorted(
            list(self.intermediate_outputs.keys()), key=lambda x: int(x.split("_")[1])
        )
        intermediate_outputs = [
            self.intermediate_outputs[key].permute(1, 0, 2)[1:].detach().cpu()
            for key in list_keys
        ]

        return output, intermediate_outputs

    def remove_hooks(self):
        """
        Remove all hooks after usage.
        """
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        
class EncoderWrapper(nn.Module):
    def __init__(self, visual_encoder):
        super().__init__()
        self.visual_encoder = visual_encoder
        self.width = None
        self.grid_size = None
        
        # 检测是否是 timm 的 ViT
        if hasattr(visual_encoder, 'patch_embed'):
            # timm ViT
            self.is_timm_vit = True
            self.width = visual_encoder.embed_dim
            if hasattr(visual_encoder.patch_embed, 'grid_size'):
                self.grid_size = visual_encoder.patch_embed.grid_size
            else:
                # 从图像尺寸推断 grid_size
                self.grid_size = (14, 14)  # 224/16 = 14
        else:
            self.is_timm_vit = False
            raise TypeError(f"Unsupported encoder type: {type(visual_encoder)}")
        
        # 注册 hooks
        self.hooks = []
        self.intermediate_outputs = {}
        self._register_hooks()
    
    def _register_hooks(self):
        """注册前向钩子，提取中间层特征"""
        if self.is_timm_vit and hasattr(self.visual_encoder, 'blocks'):
            n_blocks = len(self.visual_encoder.blocks)
            # 提取 1/4, 1/2, 3/4 和最后一层
            layer_indices = [n_blocks // 4 - 1, n_blocks // 2 - 1, 3 * n_blocks // 4 - 1, n_blocks - 1]
            for idx, layer_idx in enumerate(layer_indices):
                layer_names = ['z3', 'z6', 'z9', 'z12']
                layer = self.visual_encoder.blocks[layer_idx]
                hook = layer.register_forward_hook(
                    self._get_intermediate_output(layer_names[idx])
                )
                self.hooks.append(hook)
    
    def _get_intermediate_output(self, name):
        def hook(module, input, output):
            self.intermediate_outputs[name] = output
        return hook
    
    def forward(self, x):
        # 清除之前的中间输出
        self.intermediate_outputs = {}
        
        # 前向传播
        _ = self.visual_encoder(x)
        
        # 提取中间特征并重塑
        z3 = self.intermediate_outputs.get('z3')
        z6 = self.intermediate_outputs.get('z6')
        z9 = self.intermediate_outputs.get('z9')
        z12 = self.intermediate_outputs.get('z12')
        
        if z3 is None:
            raise RuntimeError("Failed to capture intermediate features")
        
        # 重塑为空间特征图: (B, seq_len, C) -> (B, C, H, W)
        B = x.size(0)
        grid_h, grid_w = self.grid_size
        
        z3 = z3.permute(1, 0, 2)[1:].permute(1, 0, 2).reshape(B, -1, grid_h, grid_w)
        z6 = z6.permute(1, 0, 2)[1:].permute(1, 0, 2).reshape(B, -1, grid_h, grid_w)
        z9 = z9.permute(1, 0, 2)[1:].permute(1, 0, 2).reshape(B, -1, grid_h, grid_w)
        z12 = z12.permute(1, 0, 2)[1:].permute(1, 0, 2).reshape(B, -1, grid_h, grid_w)
        
        # 上采样到 14x14
        z3 = F.interpolate(z3, size=(14, 14), mode='bilinear', align_corners=False)
        z6 = F.interpolate(z6, size=(14, 14), mode='bilinear', align_corners=False)
        z9 = F.interpolate(z9, size=(14, 14), mode='bilinear', align_corners=False)
        z12 = F.interpolate(z12, size=(14, 14), mode='bilinear', align_corners=False)
        
        return {'z3': z3, 'z6': z6, 'z9': z9, 'z12': z12}
        
class DoubleConv(nn.Module):
    """(卷积 → BN → ReLU) × 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样：MaxPool → DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样：转置卷积 → DoubleConv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 处理尺寸不一致的情况
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """输出层：1×1 卷积"""
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net 分割网络，用于 CNN 特征提取器
    输入: 224x224 图像
    输出: 224x224 分割掩码
    """
    def __init__(self, n_channels=3, n_classes=1, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


class CNN_UNet(nn.Module):
    """
    封装 CNN + U-Net 分割头
    直接使用原始图像作为输入，不依赖 EncoderWrapper
    """
    def __init__(self, encoder, encoder_name="resnet50"):
        super().__init__()
        self.encoder = encoder
        # U-Net 直接用原始图像做分割
        self.unet = UNet(n_channels=3, n_classes=1, bilinear=False)
    
    def forward(self, x):
        return self.unet(x)