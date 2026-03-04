# -*- coding: utf-8 -*-
"""
# --------------------------------------------------------
# 权重策略模块
# 支持多种类别平衡策略：inverse/sqrt/log等基础策略
# @Author : Mingrui
# @E-mail : wangmingruirui@126.com
# @Date   : 2025.04
# --------------------------------------------------------
"""
import torch

class WeightStrategy:
    @staticmethod
    def calculate(class_counts, method='inverse'):
        """
        统一计算类别权重
        Args:
            class_counts (Tensor): 类别样本数量张量
            method (str): 权重计算策略 [inverse/sqrt/log]

        Returns:
            Tensor: 归一化后的权重张量
        """
        if method == 'inverse':
            weights = 1.0 / (class_counts.float() + 1e-6)
        elif method == 'sqrt':
            weights = 1.0 / torch.sqrt(class_counts.float() + 1e-6)
        elif method == 'log':
            weights = 1.0 / torch.log(class_counts.float() + 1e-6)
        else:
            weights = torch.ones_like(class_counts.float())

        # 归一化处理
        return weights / weights.sum() * len(weights)


class AdvancedWeightStrategy(WeightStrategy):
    @staticmethod
    def calculate(class_counts, method='focal'):
        """
        扩展高级权重策略（预留接口）
        """
        # 后续可扩展其他策略
        return super().calculate(class_counts, method)