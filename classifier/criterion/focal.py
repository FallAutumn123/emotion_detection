# -*- coding: utf-8 -*-
"""
# --------------------------------------------------------
# @Project: torch-image-classification-pipeline
# @Author : Mingrui
# @E-mail : wangmingruirui@126.com
# @Date   : 2025.04
# --------------------------------------------------------
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Support: ['FocalLoss']


class FocalLoss(nn.Module):
    """ focal loss"""
    def __init__(self, gamma = 2, eps = 1e-7):
        super(FocalLoss, self).__init__()
        self.gamma = gamma # 调节困难样本权重的指数因子
        self.eps = eps # 数值稳定系数
        self.ce = nn.CrossEntropyLoss() # 基础交叉熵损失

    def forward(self, input, target):
        logp = self.ce(input, target) # 计算交叉熵损失
        p = torch.exp(-logp) # 转换为概率形式
        loss = (1 - p) ** self.gamma * logp
        return loss.mean()


class BCEFocalLoss(torch.nn.Module):
    """
    二分类的Focalloss alpha 固定
    """

    def __init__(self, gamma=2, alpha=0.25, reduction='elementwise_mean'):
        """
        Focal_Loss= -1*alpha*(1-pt)^gamma*log(pt)
        :param gamma:
        :param alpha:
        :param reduction:
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha# 正样本权重系数
        self.reduction = reduction

    def forward(self, _input, target):
        pt = torch.sigmoid(_input)# 二分类概率输出
        alpha = self.alpha
        loss = - alpha * (1 - pt) ** self.gamma * target * torch.log(pt) - \
               (1 - alpha) * pt ** self.gamma * (1 - target) * torch.log(1 - pt)
        if self.reduction == 'elementwise_mean':
            loss = torch.mean(loss)
        elif self.reduction == 'sum':
            loss = torch.sum(loss)
        return loss


class MultiFocalLoss(nn.Module):
    """
    This is a implementation of Focal Loss with smooth label cross entropy supported which is proposed in
    'Focal Loss for Dense Object Detection. (https://arxiv.org/abs/1708.02002)'
    Focal_Loss= -1*alpha*(1-pt)^gamma*log(pt)
    :param num_class:
    :param alpha: (tensor) 3D or 4D the scalar factor for this criterion
    :param gamma: (float,double) gamma > 0 reduces the relative loss for well-classified examples (p>0.5) putting more
                    focus on hard misclassified example
    :param smooth: (float,double) smooth value when cross entropy
    :param balance_index: (int) balance class index, should be specific when alpha is float
    :param size_average: (bool, optional) By default, the losses are averaged over each loss element in the batch.
    """

    def __init__(self, num_class, alpha=None, gamma=2, balance_index=-1, smooth=0.1, size_average=True):
        super(MultiFocalLoss, self).__init__()
        self.num_class = num_class
        self.alpha = alpha# 可配置的类别权重张量
        self.gamma = gamma
        self.smooth = smooth# 标签平滑系数
        self.size_average = size_average

        if self.alpha is None:
            self.alpha = torch.ones(self.num_class, 1)
        elif isinstance(self.alpha, (list, np.ndarray)):
            assert len(self.alpha) == self.num_class
            self.alpha = torch.FloatTensor(alpha).view(self.num_class, 1)
            self.alpha = self.alpha / self.alpha.sum()
        elif isinstance(self.alpha, float):
            alpha = torch.ones(self.num_class, 1)
            alpha = alpha * (1 - self.alpha)
            alpha[balance_index] = self.alpha
            self.alpha = alpha
        else:
            raise TypeError('Not support alpha type')

        if self.smooth is not None:
            if self.smooth < 0 or self.smooth > 1.0:
                raise ValueError('smooth value should be in [0,1]')

    def forward(self, input, target):
        logit = F.softmax(input, dim=1)

        if logit.dim() > 2:
            # 检测三维及以上输入（如分割任务的输出）
            # 原始形状：N(批大小), C(类别数), d1,d2...（空间维度）
            # N,C,d1,d2 -> N,C,m (m=d1*d2*...)
            logit = logit.view(logit.size(0), logit.size(1), -1)# 压平空间维度 → N,C,m(m=d1*d2*...)
            logit = logit.permute(0, 2, 1).contiguous()# 交换C和m → N,m,C
            logit = logit.view(-1, logit.size(-1))# 合并前两维 → N*m, C
        target = target.view(-1, 1)

        # N = input.size(0)
        # alpha = torch.ones(N, self.num_classes)
        # alpha = alpha * (1 - self.alpha)
        # alpha = alpha.scatter_(1, target.long(), self.alpha)
        # 数值稳定机制（防止log(0)）
        epsilon = 1e-10
        # 获取类别权重矩阵并确保设备一致
        alpha = self.alpha
        if alpha.device != input.device:
            alpha = alpha.to(input.device)

        idx = target.cpu().long()# 目标索引转换
        # 生成one-hot编码
        one_hot_key = torch.FloatTensor(target.size(0), self.num_class).zero_()
        one_hot_key = one_hot_key.scatter_(1, idx, 1)# 在dim=1按idx位置填1
        # 设备对齐（确保one-hot编码与logit同设备
        if one_hot_key.device != logit.device:
            one_hot_key = one_hot_key.to(logit.device)
        # 标签平滑处理（防止过拟合）
        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth, 1.0 - self.smooth)
        pt = (one_hot_key * logit).sum(1) + epsilon# 计算置信度，添加epsilon防止log(0)的情况出现
        logpt = pt.log()
        # 损失计算核心公式
        gamma = self.gamma

        alpha = alpha[idx]# 按样本选择对应类别的alpha值
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt# 完整焦点损失公式
        # 返回均值或总和
        if self.size_average:
            loss = loss.mean()
        else:
            loss = loss.sum()
        return loss
