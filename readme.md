# 基于盲扫超声序列的胎儿腹部平面识别与腹围自动测量

此文件夹包含使用 acoustic - ai 2024盲扫描数据集评估胎儿超声图像质量的代码。


## 准备工作

- Python 3.9 或更高版本

安装所需的Python包：

```bash
pip install -r requirements.txt
```

## 注意事项

1.数据集很大，zip为35GB，解压+数据预处理后为256GB，提前准备好充足的空间，否则会失败。下载+解压+预处理时间为2h左右。

2.整个项目基于PyTorch实现，支持ResNet50、Vision Transformer两种骨干网络，并统一使用全连接层作为分类器，代码实现了分类、分割和腹围自动测量功能。

3.在本文件夹中，data.py负责模型数据的输入与加载，embeddings.py专门用于Transformer架构的特征提取封装，model.py定义了分类与分割任务的模型类，preprocessing.py用于对下载后的原始数据进行预处理，utils.py提供日志、配置等通用工具函数，tsne.py用于测试阶段绘制t-SNE特征可视化图，train.py为模型训练主程序，test.py为模型测试主程序。数据存储于data文件夹中，训练过程的输出结果保存在outputs目录下，测试结果则存放在test_results目录中，requirements.txt列出了项目所需的环境依赖清单，download_data.sh为自动化数据下载脚本。

## 1. 数据下载

使用数据集链接为 [ACOUSLIC-AI dataset](https://zenodo.org/records/12697994). 可以直接运行以下代码进行数据下载:

```sh
bash download_data.sh
```

运行脚本后，data目录应该具有如下结构：

```
data/
└── acouslic-ai/
    ├── circumferences/
    │   └── fetal_abdominal_circumferences_per_sweep.csv
    ├── images/
    │   └── stacked_fetal_ultrasound/
    │       └── *.mha
    └── masks/
        └── stacked_fetal_abdomen/
            └── *.mha
```

## 2. 数据预处理

预处理原始数据，包括训练、验证和测试分割以及数据扩充，执行以下代码：

```bash
python preprocess.py
```

经过预处理，data文件结构如下:

```
data/
└── acouslic-ai/
    ├── circumferences/
    │   └── fetal_abdominal_circumferences_per_sweep.csv
    ├── images/
    │   └── stacked_fetal_ultrasound/
    │       └── *.mha
    ├── masks/
    │   └── stacked_fetal_abdomen/
    │       └── *.mha
    └── workshop/
        ├── train/
        │   └── *.npz
        ├── val/
        │   └── *.npz
        ├── test/
        │   └── *.npz
        └── meta_info.csv
```


每个 `.npz` 文件包含:

```python
{
    "image": numpy.ndarray,
    "mask": numpy.ndarray
}
```

## 3. 复现代码

### 分类任务

```bash
python train.py --task classification
```

### 分割任务

```bash
python train.py --task segmentation
```

### 分类+分割任务

```bash
python train.py --task both
```

### 测试

```bash
python test.py --checkpoint /path/to/pth --config /path/to/json
```