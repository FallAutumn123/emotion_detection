# Emotion Detection System (基于深度学习的情绪识别系统)

## 项目简介
本项目是一个基于深度学习的面部情绪识别系统，能够实时检测视频流或图像中的人脸，并识别其情绪状态。系统集成了轻量级人脸检测算法与多种深度学习分类模型（如 ResNet, MobileNet 等），并提供了一个基于 PyQt5 的图形用户界面（GUI），支持实时数据可视化和结果存储。

## 主要功能
- **多模型支持**: 支持 ResNet50, MobileNetV2, SE-ResNet 等多种主流骨干网络。
- **实时检测**: 集成轻量级人脸检测器，在 CPU/GPU 上均能保持流畅的帧率。
- **图形界面**: 提供友好的 GUI，支持图片文件、视频文件及实时摄像头输入。
- **数据可视化**: 实时统计并展示各类情绪的占比图表。
- **数据库集成**: 自动将检测结果（时间戳、检测框、情绪类别、置信度）保存至 MySQL 数据库。

## 环境要求
- Python 3.9
- CUDA (推荐，用于 GPU 加速)
- MySQL (用于存储检测记录)

## 安装指南

### 1. 克隆项目
```bash
git clone https://gitee.com/your_username/Emotion_detection.git
cd Emotion_detection
```

### 2. 创建并激活 Conda 环境
```bash
conda env create -f environment.yml
conda activate pytorch-py39
```
或者手动安装依赖：
```bash
pip install -r requirements.txt
```

### 3. 数据库配置
本项目默认连接本地 MySQL 数据库。请确保已安装 MySQL 并执行以下操作：
1. 创建数据库 `emodb`。
2. 若需修改数据库连接配置（用户名/密码），请编辑 `demo.py` 文件中的 `MainWindow` 类初始化部分：
```python
self.db_handler = DatabaseHandler(
    host="localhost",
    user="root",        # 修改为你的用户名
    password="your_password", # 修改为你的密码
    database="emodb"
)
```

## 数据准备
本项目支持 RAF-DB 数据集格式。请将数据集放置在 `data/dataset_RAF` 目录下，结构如下：