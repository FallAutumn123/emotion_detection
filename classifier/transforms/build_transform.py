# -*-coding: utf-8 -*-
"""
# --------------------------------------------------------
# @Project: torch-image-classification-pipeline
# @Author : Mingrui
# @E-mail : wangmingruirui@126.com
# @Date   : 2025.04
# --------------------------------------------------------
"""
import numbers
import random
import PIL.Image as Image
import numpy as np
from torchvision import transforms


def image_transform(input_size, rgb_mean, rgb_std, trans_type):
    """Build transform"""
    # 添加空列表检查
    if not trans_type:  # 当trans_type为空列表时返回基础转换
        return transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=rgb_mean, std=rgb_std)
        ])
        
    # 原始处理逻辑保持不变
    trans_type = trans_type[0]
    if trans_type == "train":
        transform = transforms.Compose([
            transforms.Resize([int(128 * input_size[1] / 112), int(128 * input_size[0] / 112)]), #保持宽高比的缩放
            transforms.RandomHorizontalFlip(),  # 随机左右翻转
            # transforms.RandomVerticalFlip(), # 随机上下翻转
            transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),# 颜色扰动
            transforms.RandomRotation(degrees=5), # ±5度随机旋转
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),# 随机平移+缩放
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5),# 50%概率透视变换
            transforms.RandomCrop([input_size[1], input_size[0]]),# 最终随机裁剪到目标尺寸
            transforms.ToTensor(),
            transforms.Normalize(mean=rgb_mean, std=rgb_std),
        ])
    elif trans_type == "val" or trans_type == "test":
        transform = transforms.Compose([
            transforms.Resize([int(128 * input_size[1] / 112), int(128 * input_size[0] / 112)]),# 保持宽高比缩放
            transforms.CenterCrop([input_size[1], input_size[0]]), # 中心裁剪
            # transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=rgb_mean, std=rgb_std),
        ])
    else:
        raise Exception("transform_type ERROR:{}".format(trans_type))
    return transform
