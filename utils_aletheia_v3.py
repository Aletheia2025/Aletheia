#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   utils_aletheia_v3.py
@Contact :   hanxueying@iie.ac.cn
@License :   (C)Copyright 2017-2018, Liugroup-NLPR-CASIA

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
2025/01/XX        xueying      3.0        Aletheia 3.0: 四平面架构实现（v3 utils，供批次级别漂移检测使用）
'''

import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from collections import OrderedDict
from typing import Dict, List, Tuple, Optional
import json
import os
import uuid
import random
import sys
import io
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from peft import get_peft_model, LoraConfig, TaskType
import warnings
warnings.filterwarnings('ignore')

# 强制重定向标准输出，使用 utf-8 编码，防止 GBK 报错
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 导入OpenAI客户端（用于DeepSeek API）
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai package not available. LLM backend will use mock mode.")

# ==============================================================================
# 1. 特征平面的结构化组织 (Structural Feature Grounding)
# ==============================================================================

class RedundantResidualBlock(nn.Module):
    """
    冗余残差块：采用过参数化设计以提供学习冗余，配合残差连接确保深层信号的稳定性
    """
    def __init__(self, input_dim, hidden_dim=None, redundancy_factor=2.0):
        super(RedundantResidualBlock, self).__init__()
        if hidden_dim is None:
            hidden_dim = int(input_dim * redundancy_factor)
        
        # 过参数化设计：隐藏层宽度大于输入维度
        self.block = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),  # 额外的冗余层
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, input_dim)  # 投影回原始维度
        )
        self.layer_norm = nn.LayerNorm(input_dim)
        
    def forward(self, x=None, **kwargs):
        """
        Args:
            x: [batch_size, input_dim] - 输入张量，可以是位置参数或关键字参数
            **kwargs: 额外的关键字参数（用于兼容PEFT等库）
        Returns:
            out: [batch_size, input_dim]
        """
        # 如果 x 为 None，尝试从 kwargs 中获取
        if x is None:
            if 'x' in kwargs:
                x = kwargs['x']
            elif 'input_ids' in kwargs:  # PEFT 可能使用 input_ids
                x = kwargs['input_ids']
            elif kwargs:
                # 尝试从 kwargs 中获取第一个张量参数
                for key, value in kwargs.items():
                    if isinstance(value, torch.Tensor):
                        x = value
                        break
                if x is None:
                    raise ValueError("forward() missing required input tensor 'x'")
            else:
                raise ValueError("forward() missing required input tensor 'x'")
        
        # 残差连接：y = F(x) + x
        residual = x
        out = self.block(x)
        out = self.layer_norm(out + residual)
        return out


class CrossAttentionFusion(nn.Module):
    """
    交叉注意力融合：使用 Multi-Head Attention 连接各个 Block 的输出
    捕捉特征组间的非线性耦合
    """
    def __init__(self, num_groups, embed_dim, num_heads=4):
        super(CrossAttentionFusion, self).__init__()
        self.num_groups = num_groups
        self.embed_dim = embed_dim
        
        # Multi-Head Attention
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        # 输出投影
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, group_outputs: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            group_outputs: List of tensors, each of shape [batch_size, embed_dim]
        Returns:
            fused_output: [batch_size, embed_dim]
        """
        # Stack group outputs: [batch_size, num_groups, embed_dim]
        stacked = torch.stack(group_outputs, dim=1)
        
        # Self-attention: each group attends to all groups
        attn_out, _ = self.multihead_attn(stacked, stacked, stacked)
        
        # Residual connection and layer norm
        attn_out = self.layer_norm(attn_out + stacked)
        
        # Aggregate across groups (mean pooling)
        fused = attn_out.mean(dim=1)  # [batch_size, embed_dim]
        
        # Final projection
        output = self.output_proj(fused)
        return output


class StructuredFeatureEncoder(nn.Module):
    """
    结构化特征编码器：为每个特征组创建独立的 Encoder Block
    """
    def __init__(self, input_dim, feature_groups: Dict[str, List[int]], 
                 embed_dim=64, redundancy_factor=2.0):
        """
        Args:
            input_dim: 总特征维度
            feature_groups: 特征组字典，key为组名，value为特征索引列表
            embed_dim: 每个组的嵌入维度
            redundancy_factor: 冗余因子（隐藏层宽度倍数）
        """
        super(StructuredFeatureEncoder, self).__init__()
        self.feature_groups = feature_groups
        self.num_groups = len(feature_groups)
        self.embed_dim = embed_dim
        
        # 为每个特征组创建独立的 Encoder Block
        self.group_encoders = nn.ModuleDict()
        for group_name, feature_indices in feature_groups.items():
            group_dim = len(feature_indices)
            # 输入投影：将组内特征投影到统一维度
            input_proj = nn.Linear(group_dim, embed_dim)
            # 冗余残差块
            residual_block = RedundantResidualBlock(
                embed_dim, 
                hidden_dim=int(embed_dim * redundancy_factor),
                redundancy_factor=redundancy_factor
            )
            self.group_encoders[group_name] = nn.Sequential(
                input_proj,
                residual_block
            )
        
        # 交叉注意力融合层
        self.cross_attention = CrossAttentionFusion(
            num_groups=self.num_groups,
            embed_dim=embed_dim
        )
        
    def forward(self, x=None, **kwargs):
        """
        Args:
            x: [batch_size, input_dim] - 输入张量，可以是位置参数或关键字参数
            **kwargs: 额外的关键字参数（用于兼容PEFT等库）
        Returns:
            group_outputs: Dict of group outputs
            fused_output: [batch_size, embed_dim]
        """
        # 如果 x 为 None，尝试从 kwargs 中获取
        if x is None:
            if 'x' in kwargs:
                x = kwargs['x']
            elif 'input_ids' in kwargs:  # PEFT 可能使用 input_ids
                x = kwargs['input_ids']
            elif kwargs:
                # 尝试从 kwargs 中获取第一个张量参数
                for key, value in kwargs.items():
                    if isinstance(value, torch.Tensor):
                        x = value
                        break
                if x is None:
                    raise ValueError("forward() missing required input tensor 'x'")
            else:
                raise ValueError("forward() missing required input tensor 'x'")
        
        batch_size = x.size(0)
        group_outputs = {}
        group_tensors = []
        
        # 为每个特征组提取并编码
        for group_name, feature_indices in self.feature_groups.items():
            # 提取组内特征
            group_features = x[:, feature_indices]  # [batch_size, group_dim]
            # 通过对应的 Encoder Block
            group_embed = self.group_encoders[group_name](group_features)  # [batch_size, embed_dim]
            group_outputs[group_name] = group_embed
            group_tensors.append(group_embed)
        
        # 交叉注意力融合
        fused_output = self.cross_attention(group_tensors)
        
        return group_outputs, fused_output


class AletheiaV2_IDS_Model(nn.Module):
    """
    Aletheia 2.0 主IDS模型：集成结构化特征编码器
    """
    def __init__(self, input_dim, feature_groups: Dict[str, List[int]], 
                 embed_dim=64, hidden_dim=128, redundancy_factor=2.0):
        super(AletheiaV2_IDS_Model, self).__init__()
        
        # 结构化特征编码器
        self.feature_encoder = StructuredFeatureEncoder(
            input_dim=input_dim,
            feature_groups=feature_groups,
            embed_dim=embed_dim,
            redundancy_factor=redundancy_factor
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x=None, **kwargs):
        """
        Args:
            x: [batch_size, input_dim] - 输入张量，可以是位置参数或关键字参数
            **kwargs: 额外的关键字参数（用于兼容PEFT等库）
        Returns:
            group_outputs: Dict of group embeddings
            fused_features: [batch_size, embed_dim]
            classification: [batch_size, 1]
        """
        # 如果 x 为 None，尝试从 kwargs 中获取
        if x is None:
            if 'x' in kwargs:
                x = kwargs['x']
            elif 'input_ids' in kwargs:  # PEFT 可能使用 input_ids
                x = kwargs['input_ids']
            elif kwargs:
                # 尝试从 kwargs 中获取第一个张量参数
                for key, value in kwargs.items():
                    if isinstance(value, torch.Tensor):
                        x = value
                        break
                if x is None:
                    raise ValueError("forward() missing required input tensor 'x'")
            else:
                raise ValueError("forward() missing required input tensor 'x'")
        
        # 调用 feature_encoder，传递 x 和可能的其他参数
        group_outputs, fused_features = self.feature_encoder(x, **kwargs)
        classification = self.classifier(fused_features)
        return group_outputs, fused_features, classification


# ==============================================================================
# 2. 数据平面的分级检测 (Tiered Detection Pipeline)
# ==============================================================================

def compute_prediction_entropy(model, data, device):
    """
    快路径指标1：计算预测概率分布的熵
    """
    model.eval()
    with torch.no_grad():
        _, _, classifications = model(data)
        probs = classifications.squeeze()
        # 计算熵：H(P) = -sum(p * log(p))
        # 对于二分类，使用 p 和 1-p
        p = torch.clamp(probs, min=1e-8, max=1-1e-8)
        entropy = -(p * torch.log(p) + (1-p) * torch.log(1-p))
    return entropy


def compute_due_uncertainty(model, data, device, T=30):
    """
    快路径指标2：DUE不确定性（使用MC-Dropout近似）
    """
    model.train()  # 开启Dropout
    with torch.no_grad():
        all_classifications = []
        for _ in range(T):
            _, _, classifications = model(data)
            all_classifications.append(classifications)
        all_classifications = torch.stack(all_classifications)
        uncertainty = torch.var(all_classifications, dim=0)
    model.eval()
    return uncertainty.squeeze()


def fast_path_detection(model, data, device, 
                       entropy_threshold=0.5, 
                       due_threshold=0.1):
    """
    快路径检测：判断是否需要激活诊断路径
    Returns:
        flag: bool, 是否需要激活诊断路径
        metrics: dict, 包含熵和DUE值
    """
    entropy = compute_prediction_entropy(model, data, device)
    due_unc = compute_due_uncertainty(model, data, device)
    
    # OR逻辑：任一指标超过阈值即触发
    flag = (entropy.mean() > entropy_threshold) or (due_unc.mean() > due_threshold)
    
    metrics = {
        'entropy': entropy.mean().item(),
        'due_uncertainty': due_unc.mean().item(),
        'flag': flag
    }
    
    return flag, metrics


def diagnostic_path_gradient(model, data, labels, device, per_sample=True):
    """
    诊断路径：计算输入梯度用于后续的认知诊断
    修改后总是返回每个样本的独立梯度，形状为 (batch_size, feature_dim)
    
    Args:
        model: PyTorch模型
        data: [batch_size, feature_dim] - 输入数据
        labels: [batch_size] 或 [batch_size, 1] - 标签
        device: 计算设备
        per_sample: 如果True，为每个样本单独计算梯度；如果False，也返回每个样本的梯度（保持兼容性）
    Returns:
        input_gradients: [batch_size, feature_dim] - 每个样本的独立梯度向量
    """
    model.train()
    batch_size = data.shape[0]
    input_gradients = torch.zeros_like(data)
    
    # 总是为每个样本单独计算梯度，确保返回 (batch_size, feature_dim) 形状
    for i in range(batch_size):
        sample = data[i:i+1].clone().detach().requires_grad_(True)  # [1, input_dim]
        label = labels[i]  # 获取单个标签（可能是标量或张量）
        
        criterion = nn.BCELoss(reduction='mean')
        _, _, classification = model(sample)  # [1, 1]
        
        # 处理classification维度：[1, 1] -> [1]
        classification = classification.view(-1)  # 确保是1D张量，形状为[1]
        
        # 处理label维度：确保是1D张量，形状为[1]
        if isinstance(label, torch.Tensor):
            label_tensor = label.view(-1)  # 展平为1D
            if label_tensor.numel() > 1:
                label_tensor = label_tensor[0:1]  # 取第一个元素，保持形状为[1]
        else:
            label_tensor = torch.tensor([float(label)], device=device)  # [1]
        
        label_float = label_tensor.float()
        
        # 确保维度匹配（都应该是[1]）
        if classification.shape[0] != label_float.shape[0]:
            # 如果形状不匹配，尝试调整
            min_size = min(classification.shape[0], label_float.shape[0])
            classification = classification[:min_size]
            label_float = label_float[:min_size]
        
        loss = criterion(classification, label_float)
        loss.backward()
        input_gradients[i] = sample.grad.clone()
        
        model.zero_grad()
    
    data.requires_grad_(False)
    return input_gradients  # 返回形状为 [batch_size, feature_dim] 的张量


# ==============================================================================
# 3. 认知平面的自省诊断 (Introspective Diagnosis)
# ==============================================================================

def compute_logical_consistency(current_grad, baseline_grad):
    """
    计算逻辑一致性(LC)：当前梯度与基准梯度的余弦相似度
    """
    # 将梯度展平并归一化
    current_flat = current_grad.flatten()
    baseline_flat = baseline_grad.flatten()
    
    # 计算余弦相似度
    cos_sim = F.cosine_similarity(
        current_flat.unsqueeze(0),
        baseline_flat.unsqueeze(0)
    )
    
    return cos_sim.item()


def compute_cognitive_discrepancy(LC, due_uncertainty, lambda_reg=0.5):
    """
    计算认知失调值(CD)
    CD = ReLU(|1 - LC| - lambda * Δσ_DUE)
    """
    delta_sigma = due_uncertainty  # 简化：直接使用当前DUE值
    cd_value = F.relu(torch.abs(torch.tensor(1.0 - LC)) - lambda_reg * delta_sigma)
    return cd_value.item()


def integrated_gradient_attribution(model, data, baseline, target_class=1, 
                                    steps=50, device='cuda'):
    """
    特征交互归因：使用集成梯度计算特征组间的交互矩阵
    Returns:
        attribution_scores: [input_dim]
        interaction_matrix: [num_groups, num_groups]
    """
    model.eval()
    data = data.to(device)
    baseline = baseline.to(device)
    
    # 创建插值路径
    alphas = torch.linspace(0, 1, steps).to(device)
    
    # 计算梯度
    data.requires_grad_(True)
    _, _, output = model(data)
    
    # 对目标类别求梯度
    if target_class == 1:
        target = output.squeeze()
    else:
        target = 1 - output.squeeze()
    
    target.sum().backward()
    gradients = data.grad
    
    # 集成梯度
    attributions = (data - baseline) * gradients
    # 需要 detach() 才能转换为 numpy（因为 gradients 在计算图中）
    attribution_scores = attributions.abs().mean(dim=0).detach().cpu().numpy()
    
    model.zero_grad()
    data.requires_grad_(False)
    
    return attribution_scores


def compute_feature_interaction_matrix(model, data, feature_groups, 
                                       baseline, device):
    """
    计算特征组间的交互矩阵
    Returns:
        interaction_matrix: [num_groups, num_groups]
    """
    # 获取每个特征组的归因分数
    attribution_scores = integrated_gradient_attribution(
        model, data, baseline, device=device
    )
    
    num_groups = len(feature_groups)
    interaction_matrix = np.zeros((num_groups, num_groups))
    
    group_names = list(feature_groups.keys())
    
    # 计算组间交互强度
    for i, group_i in enumerate(group_names):
        indices_i = feature_groups[group_i]
        score_i = attribution_scores[indices_i].mean()
        
        for j, group_j in enumerate(group_names):
            indices_j = feature_groups[group_j]
            score_j = attribution_scores[indices_j].mean()
            
            # 交互强度 = 两组的归因分数的乘积（简化版）
            interaction_matrix[i, j] = score_i * score_j
    
    return interaction_matrix, attribution_scores


def generate_drift_signature(model, data, baseline_data, baseline_grad, 
                             feature_groups, device, lc_threshold=0.7, min_drift_ratio=0.05, 
                             labels=None):
    """
    生成漂移签名：包含显著性向量、交互矩阵、CD值等
    使用基于梯度一致性的样本预筛选，确保诊断的是真正的漂移模式
    
    Args:
        lc_threshold: LC阈值，低于此值的样本被认为是漂移样本
        min_drift_ratio: 最小漂移样本占比，低于此值则判定为噪声
        labels: 可选的标签张量，如果提供则使用真值标签，否则使用伪标签
    
    Returns:
        drift_signature: dict，如果漂移样本不足则返回None
    """
    # 1. 计算每个样本的梯度（支持样本级别筛选）
    if labels is not None:
        # 使用提供的真值标签
        labels_for_gradient = labels
    else:
        # 使用伪标签（模型预测）
        with torch.no_grad():
            _, _, pseudo_labels = model(data)
            labels_for_gradient = (pseudo_labels.squeeze() > 0.5).float()
    
    # 为每个样本单独计算梯度
    current_grad_per_sample = diagnostic_path_gradient(model, data, labels_for_gradient, device, per_sample=True)
    
    # 2. 计算每个样本的LC_i（与baseline的余弦相似度）
    baseline_grad_mean = baseline_grad.mean(dim=0)  # [input_dim]
    lc_per_sample = []
    
    for i in range(current_grad_per_sample.shape[0]):
        sample_grad = current_grad_per_sample[i]  # [input_dim]
        # 计算余弦相似度
        sample_grad_flat = sample_grad.flatten()
        baseline_flat = baseline_grad_mean.flatten()
        lc_i = F.cosine_similarity(
            sample_grad_flat.unsqueeze(0),
            baseline_flat.unsqueeze(0)
        ).item()
        lc_per_sample.append(lc_i)
    
    lc_per_sample = np.array(lc_per_sample)
    
    # 3. 样本筛选：分为"稳定簇"和"漂移簇"
    drift_mask_np = lc_per_sample < lc_threshold  # LC < threshold 的样本（numpy bool数组）
    drift_mask_torch = torch.from_numpy(drift_mask_np).to(device)  # 转换为torch bool张量
    stable_mask_np = ~drift_mask_np
    
    drift_ratio = drift_mask_np.sum() / len(drift_mask_np)
    
    print(f"  - Sample Filtering: {drift_mask_np.sum()}/{len(drift_mask_np)} samples ({drift_ratio*100:.1f}%) identified as drift")
    if stable_mask_np.any():
        print(f"    Average LC (stable): {lc_per_sample[stable_mask_np].mean():.4f}")
    else:
        print(f"    No stable samples")
    if drift_mask_np.any():
        print(f"    Average LC (drift): {lc_per_sample[drift_mask_np].mean():.4f}")
    else:
        print(f"    No drift samples")
    
    # 4. 检查漂移样本占比
    if drift_ratio < min_drift_ratio:
        print(f"  - Warning: Drift ratio ({drift_ratio*100:.1f}%) below threshold ({min_drift_ratio*100:.1f}%). "
              f"Treating as noise, skipping drift signature generation.")
        return None
    
    # 5. 仅使用漂移簇样本进行后续计算（使用torch bool张量索引）
    drift_data = data[drift_mask_torch]
    drift_grad = current_grad_per_sample[drift_mask_torch]
    drift_labels = labels_for_gradient[drift_mask_torch]
    
    if len(drift_data) == 0:
        print("  - Warning: No drift samples after filtering. Returning None.")
        return None
    
    # 6. 计算漂移簇的平均LC和CD
    drift_grad_mean = drift_grad.mean(dim=0, keepdim=True)  # [1, input_dim]
    LC_drift = compute_logical_consistency(drift_grad_mean, baseline_grad_mean.unsqueeze(0))
    
    # 7. 计算DUE不确定性（使用所有数据，但记录漂移样本的DUE）
    due_unc = compute_due_uncertainty(model, data, device)
    due_unc_mean = due_unc.mean().item()
    due_unc_drift = due_unc[drift_mask_torch].mean().item() if drift_mask_torch.any() else due_unc_mean
    
    # 8. 计算CD值（基于漂移簇）
    CD = compute_cognitive_discrepancy(LC_drift, due_unc_drift)
    
    # 9. 特征交互归因（仅使用漂移簇样本）
    baseline_mean = baseline_data.mean(dim=0, keepdim=True)
    interaction_matrix, attribution_scores = compute_feature_interaction_matrix(
        model, drift_data, feature_groups, baseline_mean, device
    )
    
    # 10. 计算组级显著性向量（基于漂移簇）
    group_salience = {}
    for group_name, indices in feature_groups.items():
        group_salience[group_name] = attribution_scores[indices].mean()
    
    # 11. 可选：如果漂移样本内部存在明显的梯度方向差异，进行聚类找出主要模式
    # 这里简化处理，使用主成分分析找出主要的漂移方向
    # （未来可以扩展为更复杂的聚类方法）
    
    drift_signature = {
        'salience_vector': group_salience,
        'interaction_matrix': interaction_matrix.tolist(),
        'CD': CD,
        'LC': LC_drift,  # 使用漂移簇的LC
        'DUE': due_unc_drift,  # 使用漂移簇的DUE
        'attribution_scores': attribution_scores.tolist(),
        'drift_ratio': float(drift_ratio),
        'drift_sample_count': int(drift_mask_np.sum()),
        'total_sample_count': int(len(drift_mask_np)),
        'lc_per_sample': lc_per_sample.tolist()  # 保存每个样本的LC值用于分析
    }
    
    return drift_signature


def generate_drift_signature_batch(
    model,
    data,
    baseline_data,
    baseline_grad,
    feature_groups,
    device,
    labels=None
):
    """
    v3批次级漂移签名生成：不做任何样本级筛选，直接用整批样本计算漂移签名。

    Args:
        model: PyTorch模型
        data: [N, feature_dim]
        baseline_data: [M, feature_dim]（历史/记忆库，用于IG baseline）
        baseline_grad: [K, feature_dim]（baseline梯度样本集合）
        feature_groups: Dict[str, List[int]]
        device: 计算设备
        labels: 可选 [N] 真值标签；否则用伪标签

    Returns:
        drift_signature: dict
    """
    # 1) labels：真值 or 伪标签
    if labels is not None:
        labels_for_gradient = labels
    else:
        with torch.no_grad():
            _, _, pseudo_predictions = model(data)
            labels_for_gradient = (pseudo_predictions.squeeze() > 0.5).float()

    # 2) 梯度：按样本算（实现里本身就是逐样本），然后取 batch mean
    current_grad_per_sample = diagnostic_path_gradient(
        model, data, labels_for_gradient, device, per_sample=True
    )
    batch_grad_mean = current_grad_per_sample.mean(dim=0, keepdim=True)  # [1, feature_dim]

    # 3) baseline mean grad
    baseline_grad_mean = baseline_grad.mean(dim=0, keepdim=True)  # [1, feature_dim]

    # 4) LC / DUE / CD（全部基于整批）
    LC_batch = compute_logical_consistency(batch_grad_mean, baseline_grad_mean)
    due_unc = compute_due_uncertainty(model, data, device)
    due_unc_mean = due_unc.mean().item() if isinstance(due_unc, torch.Tensor) and due_unc.numel() > 0 else float(due_unc)
    CD = compute_cognitive_discrepancy(LC_batch, due_unc_mean)

    # 5) 交互归因（整批）
    baseline_mean = baseline_data.mean(dim=0, keepdim=True) if baseline_data is not None and baseline_data.numel() > 0 else data.mean(dim=0, keepdim=True)
    interaction_matrix, attribution_scores = compute_feature_interaction_matrix(
        model, data, feature_groups, baseline_mean, device
    )

    # 6) 组级显著性
    group_salience = {}
    for group_name, indices in feature_groups.items():
        group_salience[group_name] = float(np.array(attribution_scores)[indices].mean()) if len(indices) > 0 else 0.0

    drift_signature = {
        'salience_vector': group_salience,
        'interaction_matrix': interaction_matrix.tolist() if hasattr(interaction_matrix, "tolist") else interaction_matrix,
        'CD': float(CD),
        'LC': float(LC_batch),
        'DUE': float(due_unc_mean),
        'attribution_scores': attribution_scores.tolist() if hasattr(attribution_scores, "tolist") else list(attribution_scores),
        # 批次级：不筛选，比例恒为1
        'drift_ratio': 1.0,
        'drift_sample_count': int(data.shape[0]),
        'total_sample_count': int(data.shape[0]),
    }

    return drift_signature


# ==============================================================================
# 4. 控制平面的 LLM 驱动更新 (LLM-Driven Control)
# ==============================================================================

class DriftBuffer:
    """
    漂移样本缓冲区：临时缓存被判定为漂移的样本
    当具有类似梯度的样本数量达到阈值时，触发模型更新
    """
    def __init__(self, similarity_threshold=0.85, min_samples_per_cluster=50, device='cuda'):
        """
        Args:
            similarity_threshold: 梯度相似度阈值，用于聚类相似漂移样本
            min_samples_per_cluster: 每个聚类需要的最小样本数，达到后触发更新
            device: 计算设备
        """
        self.similarity_threshold = similarity_threshold
        self.min_samples_per_cluster = min_samples_per_cluster
        self.device = device
        
        # 存储格式：{cluster_id: {'samples': [], 'labels': [], 'gradients': []}}
        self.clusters = {}
        self.cluster_centers = {}  # {cluster_id: gradient_center}
        self.cluster_counter = 0
    
    def add_sample(self, sample, label, gradient):
        """
        添加一个漂移样本到缓冲区
        
        Args:
            sample: [feature_dim] - 样本特征
            label: scalar - 样本标签
            gradient: [feature_dim] - 样本梯度
        
        Returns:
            cluster_id: 样本所属的聚类ID，如果为None表示未匹配到现有聚类
        """
        sample = sample.to(self.device) if isinstance(sample, torch.Tensor) else torch.tensor(sample, device=self.device)
        label = label.to(self.device) if isinstance(label, torch.Tensor) else torch.tensor([float(label)], device=self.device)
        gradient = gradient.to(self.device) if isinstance(gradient, torch.Tensor) else torch.tensor(gradient, device=self.device)
        
        # 确保是一维张量
        if gradient.dim() > 1:
            gradient = gradient.flatten()
        if sample.dim() > 1:
            sample = sample.flatten()
        
        # 查找最相似的聚类
        best_cluster_id = None
        best_similarity = -1.0
        
        for cluster_id, center in self.cluster_centers.items():
            # 计算余弦相似度
            similarity = F.cosine_similarity(
                gradient.unsqueeze(0),
                center.unsqueeze(0)
            ).item()
            
            if similarity > best_similarity and similarity >= self.similarity_threshold:
                best_similarity = similarity
                best_cluster_id = cluster_id
        
        # 如果没有找到相似的聚类，创建新聚类
        if best_cluster_id is None:
            best_cluster_id = f"cluster_{self.cluster_counter}"
            self.cluster_counter += 1
            self.clusters[best_cluster_id] = {
                'samples': [],
                'labels': [],
                'gradients': []
            }
            self.cluster_centers[best_cluster_id] = gradient.clone()
        
        # 添加到聚类
        self.clusters[best_cluster_id]['samples'].append(sample.clone())
        self.clusters[best_cluster_id]['labels'].append(label.clone() if isinstance(label, torch.Tensor) else torch.tensor([float(label)], device=self.device))
        self.clusters[best_cluster_id]['gradients'].append(gradient.clone())
        
        # 更新聚类中心（使用移动平均）
        cluster_size = len(self.clusters[best_cluster_id]['gradients'])
        alpha = 1.0 / cluster_size  # 学习率
        self.cluster_centers[best_cluster_id] = (1 - alpha) * self.cluster_centers[best_cluster_id] + alpha * gradient
        
        return best_cluster_id
    
    def get_ready_clusters(self):
        """
        获取已准备好用于更新的聚类（样本数 >= min_samples_per_cluster）
        
        Returns:
            ready_clusters: dict {cluster_id: {'samples': tensor, 'labels': tensor, 'gradients': tensor}}
        """
        ready_clusters = {}
        
        for cluster_id, cluster_data in self.clusters.items():
            if len(cluster_data['samples']) >= self.min_samples_per_cluster:
                # 将列表转换为张量
                samples_tensor = torch.stack(cluster_data['samples'])  # [N, feature_dim]
                labels_stacked = torch.stack(cluster_data['labels'])  # [N, 1] or [N]
                # 确保labels是1维的：如果只有1个样本，squeeze可能变成0维，需要特殊处理
                if labels_stacked.dim() == 2:
                    labels_tensor = labels_stacked.squeeze(-1)  # [N]
                else:
                    labels_tensor = labels_stacked  # [N]
                # 如果只有1个样本且被压缩成0维，需要恢复为1维
                if labels_tensor.dim() == 0:
                    labels_tensor = labels_tensor.unsqueeze(0)  # [1]
                gradients_tensor = torch.stack(cluster_data['gradients'])  # [N, feature_dim]
                
                ready_clusters[cluster_id] = {
                    'samples': samples_tensor,
                    'labels': labels_tensor,
                    'gradients': gradients_tensor,
                    'count': len(cluster_data['samples'])
                }
        
        return ready_clusters
    
    def remove_cluster(self, cluster_id):
        """从缓冲区中移除指定的聚类"""
        if cluster_id in self.clusters:
            del self.clusters[cluster_id]
        if cluster_id in self.cluster_centers:
            del self.cluster_centers[cluster_id]
    
    def get_statistics(self):
        """获取缓冲区统计信息"""
        stats = {
            'num_clusters': len(self.clusters),
            'total_samples': sum(len(cluster_data['samples']) for cluster_data in self.clusters.values()),
            'cluster_sizes': {cluster_id: len(cluster_data['samples']) 
                            for cluster_id, cluster_data in self.clusters.items()},
            'ready_clusters': len(self.get_ready_clusters())
        }
        return stats


class SteadyBuffer:
    """
    稳态样本缓冲区：存储高置信度的稳态样本作为认知锚点
    用于在微调时保持模型对正常业务流量的判别能力
    """
    def __init__(self, max_size=1000, lc_threshold=0.95, due_threshold=0.02, device='cuda'):
        """
        Args:
            max_size: 缓冲区最大容量
            lc_threshold: LC阈值，高于此值的样本被认为是稳态样本
            due_threshold: DUE阈值，低于此值的样本被认为是稳态样本
            device: 计算设备
        """
        self.max_size = max_size
        self.lc_threshold = lc_threshold
        self.due_threshold = due_threshold
        self.device = device
        
        # 使用循环缓冲区存储稳态样本
        self.samples = []
        self.labels = []
        self.write_index = 0
    
    def add_sample(self, sample, label):
        """
        添加稳态样本到缓冲区（循环覆盖）
        
        Args:
            sample: [feature_dim] - 样本特征
            label: scalar - 样本标签
        """
        sample = sample.to(self.device) if isinstance(sample, torch.Tensor) else torch.tensor(sample, device=self.device)
        label = label.to(self.device) if isinstance(label, torch.Tensor) else torch.tensor([float(label)], device=self.device)
        
        # 确保是一维张量
        if sample.dim() > 1:
            sample = sample.flatten()
        
        # 循环缓冲区：如果未满则追加，否则覆盖
        if len(self.samples) < self.max_size:
            self.samples.append(sample.clone())
            self.labels.append(label.clone() if isinstance(label, torch.Tensor) else torch.tensor([float(label)], device=self.device))
        else:
            # 覆盖最旧的样本
            self.samples[self.write_index] = sample.clone()
            self.labels[self.write_index] = label.clone() if isinstance(label, torch.Tensor) else torch.tensor([float(label)], device=self.device)
            self.write_index = (self.write_index + 1) % self.max_size
    
    def sample(self, num_samples):
        """
        从缓冲区中随机抽取样本
        
        Args:
            num_samples: 要抽取的样本数量
        
        Returns:
            samples: [num_samples, feature_dim] - 样本特征
            labels: [num_samples] - 样本标签
        """
        if len(self.samples) == 0:
            return torch.tensor([], device=self.device), torch.tensor([], device=self.device)
        
        # 随机选择索引
        num_available = len(self.samples)
        num_to_sample = min(num_samples, num_available)
        indices = torch.randperm(num_available, device=self.device)[:num_to_sample]
        
        # 收集样本
        sampled_samples = torch.stack([self.samples[i] for i in indices])
        sampled_labels = torch.stack([self.labels[i] for i in indices]).squeeze()
        
        # 确保labels是1维的
        if sampled_labels.dim() == 0:
            sampled_labels = sampled_labels.unsqueeze(0)
        
        return sampled_samples, sampled_labels
    
    def get_statistics(self):
        """获取缓冲区统计信息"""
        return {
            'current_size': len(self.samples),
            'max_size': self.max_size,
            'utilization': len(self.samples) / self.max_size if self.max_size > 0 else 0.0
        }


def compute_distance_aware_info(expert_samples, expert_labels, unlabeled_samples, k=3):
    """
    计算未标记样本与专家种子样本之间的距离感知信息。
    用于 LLM 距离感知伪标记 (Distance-Aware Pseudo-Labeling)。
    """
    expert_np = expert_samples.detach().cpu().numpy()
    unlabeled_np = unlabeled_samples.detach().cpu().numpy()
    expert_labels_np = expert_labels.detach().cpu().numpy().astype(int)

    distance_info = []
    for u_idx, u_sample in enumerate(unlabeled_np):
        euclidean_dists = np.linalg.norm(expert_np - u_sample, axis=1)
        u_norm = np.linalg.norm(u_sample)
        expert_norms = np.linalg.norm(expert_np, axis=1)
        cos_sims = np.dot(expert_np, u_sample) / (expert_norms * u_norm + 1e-8)
        rel_diff = np.abs(expert_np - u_sample) / (np.abs(expert_np) + 1e-8)
        feature_overlap = (rel_diff < 0.1).mean(axis=1)

        top_k_idx = np.argsort(euclidean_dists)[:min(k, len(expert_np))]
        nearest = []
        label_dist = {}
        for ei in top_k_idx:
            lbl = int(expert_labels_np[ei])
            label_dist[str(lbl)] = label_dist.get(str(lbl), 0) + 1
            nearest.append({
                'labeled_sample_id': int(ei),
                'euclidean_distance': float(euclidean_dists[ei]),
                'cosine_similarity': float(cos_sims[ei]),
                'label': lbl,
                'feature_overlap': float(feature_overlap[ei]),
            })

        distance_info.append({
            'unlabeled_sample_id': int(u_idx),
            'nearest_labeled_samples': nearest,
            'label_distribution': label_dist,
        })

    return distance_info


def _format_collaborative_labeling_prompt(expert_samples, expert_labels, unlabeled_samples, distance_info, task_context):
    """构建人机协同标记提示词 P_label。"""
    labeled_samples = []
    for i in range(len(expert_samples)):
        labeled_samples.append({
            'sample_id': f'expert_{i}',
            'features': expert_samples[i].detach().cpu().numpy().tolist()[:16],
            'label': int(expert_labels[i].item()),
            'human_labeled': True,
        })

    unlabeled_list = []
    for i in range(len(unlabeled_samples)):
        unlabeled_list.append({
            'sample_id': f'unlabeled_{i}',
            'features': unlabeled_samples[i].detach().cpu().numpy().tolist()[:16],
            'label': None,
            'human_labeled': False,
        })

    prompt = f"""
You are an expert in anomaly detection and machine learning. Your task is to assist in labeling data samples for an anomaly detection system through a collaborative human-AI labeling process.

[Context]:
A human expert has labeled a small subset of anchor seed samples. Analyze the remaining unlabeled samples and either:
1. Suggest a label based on high semantic proximity to expert-labeled seeds
2. Refuse to label if the sample is too ambiguous or dissimilar

[Task Context]:
{task_context}

[Labeled Samples (Expert Seeds)]:
{json.dumps(labeled_samples, indent=2)}

[Unlabeled Samples]:
{json.dumps(unlabeled_list, indent=2)}

[Distance Information]:
{json.dumps(distance_info, indent=2)}

[Decision Guidelines]:
- Label only when multiple nearest expert seeds show consistent labels AND high similarity (low euclidean distance, high cosine similarity, high feature overlap)
- Refuse ambiguous variants where nearest neighbors disagree or similarity is insufficient
- Be conservative: refuse rather than inject label noise

[Output Requirement]:
Return a valid JSON object:
{{
  "labeling_decisions": [
    {{
      "sample_id": "unlabeled_<id>",
      "decision": "label" or "refuse",
      "suggested_label": <0 or 1> or null,
      "confidence": <float 0.0-1.0>,
      "reasoning": "brief explanation"
    }}
  ],
  "summary": {{
    "total_unlabeled": <integer>,
    "labeled_count": <integer>,
    "refused_count": <integer>,
    "overall_confidence": <float>
  }}
}}

Provide ONLY the raw JSON string. Do not include markdown formatting.
"""
    return prompt


def _mock_collaborative_labeling(distance_info, k_neighbors=3,
                                 cosine_threshold=0.85, distance_threshold=0.5,
                                 overlap_threshold=0.4):
    """基于距离感知的规则式伪标记（mock / fallback）。"""
    decisions = []
    for info in distance_info:
        sample_id = f"unlabeled_{info['unlabeled_sample_id']}"
        nearest = info.get('nearest_labeled_samples', [])
        if not nearest:
            decisions.append({
                'sample_id': sample_id,
                'decision': 'refuse',
                'suggested_label': None,
                'confidence': 0.0,
                'reasoning': 'No expert seeds available for comparison.',
            })
            continue

        neighbor_labels = [n['label'] for n in nearest[:k_neighbors]]
        unanimous = len(set(neighbor_labels)) == 1
        best = nearest[0]
        high_proximity = (
            best['cosine_similarity'] >= cosine_threshold
            or best['euclidean_distance'] <= distance_threshold
            or best['feature_overlap'] >= overlap_threshold
        )

        if unanimous and high_proximity:
            decisions.append({
                'sample_id': sample_id,
                'decision': 'label',
                'suggested_label': int(neighbor_labels[0]),
                'confidence': float(min(1.0, best['cosine_similarity'])),
                'reasoning': (
                    f"High semantic proximity to expert seeds "
                    f"(cos={best['cosine_similarity']:.3f}, dist={best['euclidean_distance']:.3f})."
                ),
            })
        else:
            decisions.append({
                'sample_id': sample_id,
                'decision': 'refuse',
                'suggested_label': None,
                'confidence': float(max(0.0, 1.0 - best['euclidean_distance'])),
                'reasoning': (
                    'Ambiguous variant: conflicting neighbor labels or insufficient proximity.'
                    if not unanimous else
                    'Insufficient semantic proximity to expert seeds.'
                ),
            })

    labeled_count = sum(1 for d in decisions if d['decision'] == 'label')
    refused_count = len(decisions) - labeled_count
    confidences = [d['confidence'] for d in decisions if d['decision'] == 'label']
    return {
        'labeling_decisions': decisions,
        'summary': {
            'total_unlabeled': len(decisions),
            'labeled_count': labeled_count,
            'refused_count': refused_count,
            'overall_confidence': float(np.mean(confidences)) if confidences else 0.0,
        },
    }


def _resolve_llm_backend_spec(backend):
    """解析 LLM 后端的 API 地址、模型名与密钥环境变量。"""
    specs = {
        'qwen-7b': {
            'base_url': os.getenv('QWEN_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
            'model': os.getenv('QWEN_7B_MODEL', 'qwen2.5-7b-instruct'),
            'no_proxy': 'dashscope.aliyuncs.com,127.0.0.1,localhost',
            'api_key_envs': ('DASHSCOPE_API_KEY', 'OPENAI_API_KEY'),
        },
        'qwen-32b': {
            'base_url': os.getenv('QWEN_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
            'model': os.getenv('QWEN_32B_MODEL', 'qwen2.5-32b-instruct'),
            'no_proxy': 'dashscope.aliyuncs.com,127.0.0.1,localhost',
            'api_key_envs': ('DASHSCOPE_API_KEY', 'OPENAI_API_KEY'),
        },
        'gpt-4o': {
            'base_url': None,
            'model': 'gpt-4o',
            'no_proxy': 'api.openai.com,127.0.0.1,localhost',
            'api_key_envs': ('OPENAI_API_KEY',),
        },
        'deepseek-r1': {
            'base_url': 'https://api.deepseek.com',
            'model': 'deepseek-reasoner',
            'no_proxy': 'api.deepseek.com,127.0.0.1,localhost',
            'api_key_envs': ('DEEPSEEK_API_KEY', 'OPENAI_API_KEY'),
        },
        # 兼容旧参数
        'deepseek': {
            'base_url': 'https://api.deepseek.com',
            'model': 'deepseek-chat',
            'no_proxy': 'api.deepseek.com,127.0.0.1,localhost',
            'api_key_envs': ('DEEPSEEK_API_KEY', 'OPENAI_API_KEY'),
        },
        'openai': {
            'base_url': None,
            'model': 'gpt-4',
            'no_proxy': 'api.openai.com,127.0.0.1,localhost',
            'api_key_envs': ('OPENAI_API_KEY',),
        },
    }
    return specs.get(backend)


class CognitiveControlAgent:
    """
    认知控制智能体 (Cognitive Control Agent)
    负责根据漂移签名生成微调配置
    """
    def __init__(self, llm_backend='mock', api_key=None):
        """
        Args:
            llm_backend: 'mock', 'qwen-7b', 'qwen-32b', 'gpt-4o', 'deepseek-r1' 等
            api_key: API密钥（如果需要）
        """
        self.llm_backend = llm_backend
        self.llm_model = None
        self.client = None

        backend_spec = _resolve_llm_backend_spec(self.llm_backend)
        if backend_spec is None:
            if self.llm_backend != 'mock':
                print(f"Warning: Unknown LLM backend '{self.llm_backend}'. Falling back to mock mode.")
                self.llm_backend = 'mock'
            return

        # 安全：不要在代码中硬编码任何 API Key。优先显式传参，其次读取环境变量。
        self.api_key = api_key
        if not self.api_key:
            for env_name in backend_spec['api_key_envs']:
                self.api_key = os.getenv(env_name)
                if self.api_key:
                    break

        if not self.api_key:
            print(f"Warning: No API key provided for LLM backend '{self.llm_backend}'. Falling back to mock mode.")
            self.llm_backend = 'mock'
            return

        if not OPENAI_AVAILABLE:
            print("Warning: openai package not available. Falling back to mock mode.")
            self.llm_backend = 'mock'
            return

        # 初始化 LLM 客户端
        os.environ['NO_PROXY'] = backend_spec['no_proxy']
        client_kwargs = {'api_key': self.api_key}
        if backend_spec['base_url']:
            client_kwargs['base_url'] = backend_spec['base_url']
        self.client = OpenAI(**client_kwargs)
        self.llm_model = backend_spec['model']
        
    def diagnose_and_configure(self, drift_signature, feature_groups):
        """
        漂移诊断与微调配置
        根据漂移签名生成微调处方
        """
        CD = drift_signature['CD']
        LC = drift_signature['LC']
        DUE = drift_signature['DUE']
        salience = drift_signature['salience_vector']
        interaction_matrix = np.array(drift_signature['interaction_matrix'])
        
        # 决策逻辑（模拟LLM推理）
        if self.llm_backend == 'mock':
            return self._mock_llm_decision(CD, LC, DUE, salience, interaction_matrix, feature_groups)
        else:
            # 实际LLM调用（需要实现）
            return self._llm_decision(CD, LC, DUE, salience, interaction_matrix, feature_groups)
    
    def _mock_llm_decision(self, CD, LC, DUE, salience, interaction_matrix, feature_groups):
        """
        模拟LLM决策逻辑（用于测试）
        """
        num_groups = len(feature_groups)
        group_names = list(feature_groups.keys())
        
        # Rank分配逻辑：CD越大，Rank越高
        if CD > 0.7:
            base_rank = 32  # 高Rank用于对抗性偏移
            learning_rate = 5e-5
            noise_injection = True
        elif CD > 0.3:
            base_rank = 16  # 中等Rank
            learning_rate = 1e-5
            noise_injection = False
        else:
            base_rank = 4  # 低Rank用于业务演进
            learning_rate = 5e-6
            noise_injection = False
        
        # 根据显著性分配Rank
        # block_config = {}
        # max_salience = max(salience.values()) if salience else 0
        # salience_threshold = max_salience * 0.3  # 30%阈值
        
        # for group_name in group_names:
        #     group_salience = salience.get(group_name, 0)
        #     if group_salience > salience_threshold:
        #         # 显著性高的组分配高Rank
        #         rank_scale = float(group_salience) / float(max_salience) if max_salience > 0 else 1.0
        #         # 确保是Python原生int类型（不是NumPy int64）
        #         block_config[group_name] = int(base_rank * rank_scale)
        #     else:
        #         # 显著性低的组冻结
        #         block_config[group_name] = 0
        
        # 之前的代码中会出现所有的block的显著性都为0的情况，此处进行修改，按照排序，并且降低阈值
        block_config = {}
        max_salience = max(salience.values()) if salience else 0
        salience_threshold = max_salience * 0.1  # 10%阈值
        sorted_salience = sorted(salience.items(), key=lambda x: x[1], reverse=True)
        top_group_name = sorted_salience[0][0] if sorted_salience else None

        for group_name in group_names:
            group_salience = salience.get(group_name, 0)
            if group_name == top_group_name or group_salience > salience_threshold:
                rank_scale = float(group_salience) / float(max_salience) if max_salience > 0 else 1.0
                # 即使 scale 很小，也给一个最小 Rank 保底 (例如 4)
                block_config[group_name] = max(4, int(base_rank * rank_scale))
            else:
                block_config[group_name] = 0

        
        # Cross-Attention更新决策
        # 如果交互矩阵显示多组关联变化，则更新
        interaction_strength = float(interaction_matrix.sum()) / float(num_groups * num_groups)
        update_cross_attention = bool(interaction_strength > 0.1)  # 确保是Python原生bool
        
        cross_attn_rank = int(base_rank // 4 if update_cross_attention else 0)  # 确保是Python原生int
        
        # 约束权重设置
        if CD > 0.6:
            ortho_weight = 0.1  # 激进更新，允许权重重合
            consist_weight = 0.5
        else:
            ortho_weight = 1.0  # 稳定更新，强制正交
            consist_weight = 1.0
        
        diagnosis = f"CD={CD:.3f}, LC={LC:.3f}, DUE={DUE:.3f}. "
        if CD > 0.7:
            diagnosis += "High cognitive discrepancy suggests adversarial evasion attack."
        elif CD > 0.3:
            diagnosis += "Moderate drift detected, likely benign evolution."
        else:
            diagnosis += "Low drift, minor adaptation needed."
        
        config = {
            'blocks': block_config,  # 已经是Python原生int类型
            'cross_attention': {
                'update': bool(update_cross_attention),  # 确保是Python原生bool
                'rank': int(cross_attn_rank)  # 确保是Python原生int
            },
            'learning_rate': float(learning_rate),  # 确保是Python原生float
            'noise_injection': bool(noise_injection),  # 确保是Python原生bool
            'regularization': {
                'ortho_weight': float(ortho_weight),  # 确保是Python原生float
                'consist_weight': float(consist_weight)  # 确保是Python原生float
            }
        }
        
        return {
            'diagnosis': str(diagnosis),  # 确保是Python原生str
            'config': config
        }
    
    def _llm_decision(self, CD, LC, DUE, salience, interaction_matrix, feature_groups):
        """
        实际LLM调用：根据漂移签名生成微调配置
        使用DeepSeek API进行智能决策
        """
        if self.client is None:
            print("Warning: LLM client not available. Falling back to mock decision.")
            return self._mock_llm_decision(CD, LC, DUE, salience, interaction_matrix, feature_groups)
        
        # 准备特征组信息
        group_names = list(feature_groups.keys())
        num_groups = len(group_names)
        
        # 格式化显著性向量（按重要性排序）
        sorted_salience = sorted(salience.items(), key=lambda x: x[1], reverse=True)
        salience_text = "\n".join([f"  - {name}: {value:.6f}" for name, value in sorted_salience])
        
        # 格式化交互矩阵（只显示主要交互）
        interaction_summary = []
        for i, group_i in enumerate(group_names):
            for j, group_j in enumerate(group_names):
                if i <= j:  # 只显示上三角
                    interaction_val = interaction_matrix[i, j]
                    if interaction_val > 0.01:  # 只显示显著交互
                        interaction_summary.append(f"  - {group_i} <-> {group_j}: {interaction_val:.6f}")
        interaction_text = "\n".join(interaction_summary) if interaction_summary else "  (No significant interactions detected)"
        
        # 构建详细的提示词
        prompt = f"""
You are an expert AI system architect specializing in adaptive machine learning and network intrusion detection systems. Your task is to analyze a drift signature and generate a precise fine-tuning configuration for a Block-wise LoRA architecture.

[Drift Signature Analysis]:
- Cognitive Discrepancy (CD): {CD:.6f}
  * Interpretation: CD measures the cognitive gap between model's current understanding and baseline. Higher CD (>0.7) suggests adversarial evasion attacks; moderate CD (0.3-0.7) indicates benign evolution; low CD (<0.3) means minor adaptation needed.
  
- Logical Consistency (LC): {LC:.6f}
  * Interpretation: LC is the cosine similarity between current and baseline gradients. LC≈1.0 means consistent understanding; LC≈0.0 means fundamental change; LC<0 means opposite understanding (rare but severe).
  
- DUE Uncertainty: {DUE:.6f}
  * Interpretation: Model's prediction uncertainty. High DUE (>0.15) suggests distribution shift; moderate DUE (0.05-0.15) indicates partial drift; low DUE (<0.05) means confident predictions.
  
- Feature Group Salience (contribution to drift):
{salience_text}

- Feature Group Interactions (synergistic drift patterns):
{interaction_text}

[Available Feature Groups]:
{chr(10).join([f"  - {name}: {len(feature_groups[name])} features" for name in group_names])}

[Decision Principles]:
1. **Rank Allocation Strategy**:
   - High CD (>0.7) + Low LC (<0.6): Adversarial attack detected → Use high rank (16-32) for affected groups
   - Moderate CD (0.3-0.7) + Moderate LC (0.6-0.8): Benign evolution → Use medium rank (8-16) for salient groups
   - Low CD (<0.3) + High LC (>0.8): Minor drift → Use low rank (4-8) or freeze (0) non-salient groups
   - Rank should be proportional to salience: rank = base_rank * (salience / max_salience)

2. **Cross-Attention Update Decision**:
   - Update if: (1) Multiple groups show high salience (>0.1), OR (2) Interaction matrix shows strong cross-group coupling (>0.05 average)
   - Cross-attention rank should be base_rank / 4 (typically 4-8)

3. **Learning Rate Selection**:
   - High CD (>0.7): Aggressive update → 5e-5 to 1e-4
   - Moderate CD (0.3-0.7): Balanced update → 1e-5 to 5e-5
   - Low CD (<0.3): Conservative update → 5e-6 to 1e-5

4. **Regularization Weights**:
   - High CD: Allow weight overlap (ortho_weight=0.1, consist_weight=0.5) for rapid adaptation
   - Low CD: Enforce orthogonality (ortho_weight=1.0, consist_weight=1.0) for stable update

5. **Noise Injection**:
   - Enable only for high CD (>0.7) scenarios to improve robustness against adversarial samples

[Output Requirement]:
Return a valid JSON object strictly following this structure:
{{
  "diagnosis": "String: Brief analysis of drift type and severity (e.g., 'High cognitive discrepancy (CD=0.85) with low logical consistency (LC=0.45) suggests adversarial evasion attack targeting Traffic_Volume_Block.')",
  "config": {{
    "blocks": {{
      "GroupName1": <rank_integer>,  // 0 means freeze, 4-32 means LoRA rank
      "GroupName2": <rank_integer>,
      // ... one entry per feature group
    }},
    "cross_attention": {{
      "update": <boolean>,  // Whether to update cross-attention layers
      "rank": <integer>     // LoRA rank for cross-attention (0 if update=false)
    }},
    "learning_rate": <float>,  // e.g., 1e-5
    "noise_injection": <boolean>,  // Whether to inject noise during training
    "regularization": {{
      "ortho_weight": <float>,  // Weight for orthogonal constraint (0.1-1.0)
      "consist_weight": <float>  // Weight for semantic consistency (0.5-1.0)
    }}
  }}
}}

[Important Notes]:
- Rank values must be integers: 0 (freeze), 4, 8, 16, or 32
- At least one group should have rank > 0 (don't freeze everything)
- Groups with salience < 0.01 can be frozen (rank=0)
- Learning rate should be in range [1e-6, 1e-4]
- Provide ONLY the raw JSON string. Do not include markdown formatting or conversational filler.
"""

        try:
            # 调用LLM API
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a specialized AI that outputs structured technical configurations in JSON format for machine learning model fine-tuning."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                stream=False,
                response_format={'type': 'json_object'},
                temperature=0.3  # 较低温度以保证决策的稳定性
            )
            
            result_content = response.choices[0].message.content
            llm_result = json.loads(result_content)
            
            # 验证和规范化输出
            config = llm_result.get('config', {})
            diagnosis = llm_result.get('diagnosis', 'No diagnosis provided.')
            
            # 确保所有特征组都在blocks配置中
            blocks_config = config.get('blocks', {})
            for group_name in group_names:
                if group_name not in blocks_config:
                    blocks_config[group_name] = 0  # 默认冻结
            
            # 验证rank值（确保是Python原生int类型）
            for group_name, rank in blocks_config.items():
                # 确保是数值类型（包括NumPy类型）
                if not isinstance(rank, (int, float, np.integer, np.floating)):
                    blocks_config[group_name] = 0
                else:
                    rank_int = int(rank)  # 转换为Python原生int
                    if rank_int < 0:
                        blocks_config[group_name] = 0
                    elif rank_int not in [0, 4, 8, 16, 32]:
                        # 规范化到最接近的有效值
                        if rank_int < 4:
                            blocks_config[group_name] = 0
                        elif rank_int < 8:
                            blocks_config[group_name] = 4
                        elif rank_int < 16:
                            blocks_config[group_name] = 8
                        elif rank_int < 32:
                            blocks_config[group_name] = 16
                        else:
                            blocks_config[group_name] = 32
                    else:
                        blocks_config[group_name] = rank_int  # 使用Python原生int
            
            # 验证cross_attention配置
            cross_attn = config.get('cross_attention', {})
            if not isinstance(cross_attn, dict):
                cross_attn = {'update': False, 'rank': 0}
            if 'update' not in cross_attn:
                cross_attn['update'] = False
            else:
                # 确保是Python原生bool类型（不是NumPy bool_）
                cross_attn['update'] = bool(cross_attn['update'])
            if 'rank' not in cross_attn:
                cross_attn['rank'] = 0 if not cross_attn['update'] else 8
            else:
                # 确保是Python原生int类型
                cross_attn['rank'] = int(cross_attn['rank'])
            
            # 验证学习率
            lr = config.get('learning_rate', 1e-5)
            if not isinstance(lr, (int, float, np.integer, np.floating)) or float(lr) < 1e-6 or float(lr) > 1e-4:
                lr = 1e-5
            else:
                # 确保是Python原生float类型
                lr = float(lr)
            
            # 验证正则化权重
            reg = config.get('regularization', {})
            if not isinstance(reg, dict):
                reg = {'ortho_weight': 1.0, 'consist_weight': 1.0}
            if 'ortho_weight' not in reg:
                reg['ortho_weight'] = 1.0
            else:
                # 确保是Python原生float类型
                reg['ortho_weight'] = float(reg['ortho_weight'])
            if 'consist_weight' not in reg:
                reg['consist_weight'] = 1.0
            else:
                # 确保是Python原生float类型
                reg['consist_weight'] = float(reg['consist_weight'])
            
            # 验证noise_injection
            noise = config.get('noise_injection', False)
            if not isinstance(noise, (bool, np.bool_)):
                noise = False
            else:
                # 确保是Python原生bool类型（不是NumPy bool_）
                noise = bool(noise)
            
            # 构建最终配置（确保所有值都是Python原生类型）
            final_config = {
                'blocks': {k: int(v) for k, v in blocks_config.items()},  # 确保所有rank都是Python int
                'cross_attention': {
                    'update': bool(cross_attn['update']),  # 确保是Python bool
                    'rank': int(cross_attn['rank'])  # 确保是Python int
                },
                'learning_rate': float(lr),  # 确保是Python float
                'noise_injection': bool(noise),  # 确保是Python bool
                'regularization': {
                    'ortho_weight': float(reg['ortho_weight']),  # 确保是Python float
                    'consist_weight': float(reg['consist_weight'])  # 确保是Python float
                }
            }
            
            print(f"[LLM Decision] Diagnosis: {diagnosis}")
            try:
                print(f"[LLM Decision] Config: {json.dumps(final_config, indent=2)}")
            except TypeError as e:
                print(f"[LLM Decision] Config (non-JSON): {final_config}")
                print(f"Warning: Could not serialize config to JSON: {e}")
            
            return {
                'diagnosis': str(diagnosis),  # 确保是Python原生str
                'config': final_config  # 已经确保所有值都是Python原生类型
            }
            
        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse LLM JSON response: {e}")
            print(f"Raw response: {result_content[:500] if 'result_content' in locals() else 'N/A'}")
            print("Falling back to mock decision.")
            return self._mock_llm_decision(CD, LC, DUE, salience, interaction_matrix, feature_groups)
        
        except Exception as e:
            print(f"Error calling LLM API: {e}")
            print("Falling back to mock decision.")
            return self._mock_llm_decision(CD, LC, DUE, salience, interaction_matrix, feature_groups)
    
    def collaborative_label_drift_cluster(
        self,
        expert_samples,
        expert_labels,
        unlabeled_samples,
        ground_truth_labels=None,
        drift_signature=None,
        k_neighbors=3,
        task_context=None,
    ):
        """
        人机协同标记：专家种子 + LLM 距离感知伪标记 + 模糊变体拒绝。

        Args:
            expert_samples: 专家种子特征 [E, D]
            expert_labels: 专家种子标签 [E]（人类专家标注）
            unlabeled_samples: 待标记样本 [U, D]
            ground_truth_labels: 未标记样本的真值 [U]（用于拒绝样本的专家复核模拟）
            drift_signature: 漂移签名（可选，写入 task context）
            k_neighbors: 近邻数
            task_context: 标记任务语义说明

        Returns:
            dict:
                - accepted_samples, accepted_labels: LLM 成功伪标记的样本
                - rejected_samples, rejected_labels: 拒绝后由专家复核的样本
                - stats: 标记统计
        """
        device = expert_samples.device
        num_unlabeled = len(unlabeled_samples)

        if num_unlabeled == 0:
            return {
                'accepted_samples': torch.empty(0, expert_samples.shape[1], device=device),
                'accepted_labels': torch.empty(0, device=device),
                'rejected_samples': torch.empty(0, expert_samples.shape[1], device=device),
                'rejected_labels': torch.empty(0, device=device),
                'stats': {
                    'expert_seed_count': len(expert_samples),
                    'llm_labeled_count': 0,
                    'rejected_count': 0,
                    'expert_verified_count': 0,
                    'total_drift_samples': len(expert_samples),
                },
            }

        if ground_truth_labels is not None and ground_truth_labels.dim() == 0:
            ground_truth_labels = ground_truth_labels.unsqueeze(0)

        distance_info = compute_distance_aware_info(
            expert_samples, expert_labels, unlabeled_samples, k=k_neighbors
        )

        if task_context is None:
            cd = drift_signature.get('CD', 0.0) if drift_signature else 0.0
            lc = drift_signature.get('LC', 0.0) if drift_signature else 0.0
            due = drift_signature.get('DUE', 0.0) if drift_signature else 0.0
            task_context = (
                "Binary network intrusion detection: 0=benign/normal, 1=attack/anomaly. "
                f"Active drift cluster context: CD={cd:.4f}, LC={lc:.4f}, DUE={due:.4f}."
            )

        if self.llm_backend == 'mock' or self.client is None:
            llm_result = _mock_collaborative_labeling(distance_info, k_neighbors=k_neighbors)
        else:
            try:
                prompt = _format_collaborative_labeling_prompt(
                    expert_samples, expert_labels, unlabeled_samples, distance_info, task_context
                )
                response = self.client.chat.completions.create(
                    model=self.llm_model,
                    messages=[
                        {
                            'role': 'system',
                            'content': (
                                'You are a specialized AI for human-AI collaborative labeling '
                                'in network intrusion detection. Output structured JSON only.'
                            ),
                        },
                        {'role': 'user', 'content': prompt},
                    ],
                    stream=False,
                    response_format={'type': 'json_object'},
                    temperature=0.2,
                )
                llm_result = json.loads(response.choices[0].message.content)
            except Exception as e:
                print(f"Error in LLM collaborative labeling: {e}. Falling back to distance-aware rules.")
                llm_result = _mock_collaborative_labeling(distance_info, k_neighbors=k_neighbors)

        accepted_indices = []
        accepted_labels_list = []
        rejected_indices = []
        rejected_labels_list = []

        for decision in llm_result.get('labeling_decisions', []):
            sample_id = decision.get('sample_id', '')
            if not sample_id.startswith('unlabeled_'):
                continue
            u_idx = int(sample_id.split('_')[-1])
            if u_idx < 0 or u_idx >= num_unlabeled:
                continue

            if decision.get('decision') == 'label' and decision.get('suggested_label') is not None:
                accepted_indices.append(u_idx)
                accepted_labels_list.append(float(decision['suggested_label']))
            else:
                rejected_indices.append(u_idx)
                if ground_truth_labels is not None:
                    rejected_labels_list.append(float(ground_truth_labels[u_idx].item()))

        accepted_samples = unlabeled_samples[accepted_indices] if accepted_indices else torch.empty(
            0, unlabeled_samples.shape[1], device=device
        )
        accepted_labels = torch.tensor(accepted_labels_list, device=device, dtype=torch.float) if accepted_labels_list else torch.empty(0, device=device)

        rejected_samples = unlabeled_samples[rejected_indices] if rejected_indices else torch.empty(
            0, unlabeled_samples.shape[1], device=device
        )
        rejected_labels = torch.tensor(rejected_labels_list, device=device, dtype=torch.float) if rejected_labels_list else torch.empty(0, device=device)

        summary = llm_result.get('summary', {})
        stats = {
            'expert_seed_count': len(expert_samples),
            'llm_labeled_count': len(accepted_indices),
            'rejected_count': len(rejected_indices),
            'expert_verified_count': len(rejected_indices) if ground_truth_labels is not None else 0,
            'total_drift_samples': len(expert_samples) + num_unlabeled,
            'overall_confidence': summary.get('overall_confidence', 0.0),
        }

        print(f"  Collaborative labeling: seeds={stats['expert_seed_count']}, "
              f"LLM-labeled={stats['llm_labeled_count']}, "
              f"rejected→expert={stats['rejected_count']}")

        return {
            'accepted_samples': accepted_samples,
            'accepted_labels': accepted_labels,
            'rejected_samples': rejected_samples,
            'rejected_labels': rejected_labels,
            'stats': stats,
        }


def apply_targeted_lora_v2(model, drift_signature, agent_config, feature_groups, args):
    """
    应用定向LoRA微调（Aletheia 2.0版本）
    根据智能体的配置，对特定特征组对应的层应用LoRA
    支持动态的LLM生成的分组名称
    """
    # 首先检查模型中Linear层的实际名称
    # PEFT库使用模块名称的最后一部分进行匹配（如'0', 'fc1'等）
    all_linear_modules = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 提取模块名称的最后一部分作为target_modules
            module_name = name.split('.')[-1]
            all_linear_modules.append(module_name)
    
    # 去重，获取所有唯一的模块名称
    unique_module_names = list(set(all_linear_modules))
    
    if not unique_module_names:
        # 如果找不到，使用默认名称
        unique_module_names = ['0', '2', '3']
        print(f"Warning: Could not find Linear modules. Using default names: {unique_module_names}")
    else:
        print(f"Found Linear modules: {unique_module_names}")
    
    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False
    
    # 收集需要应用LoRA的层
    blocks_to_update = []
    block_config = agent_config['config']['blocks']
    
    for group_name, rank in block_config.items():
        if rank > 0:  # Rank > 0 表示需要微调
            blocks_to_update.append((group_name, rank))
    
    # 如果Cross-Attention需要更新
    update_cross_attention = agent_config['config']['cross_attention']['update']
    
    # 应用LoRA：对所有Linear层应用LoRA，然后通过requires_grad控制哪些层真正参与训练
    try:
        # 使用找到的模块名称
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=unique_module_names,  # 使用实际找到的模块名称
            lora_dropout=args.lora_dropout,
            bias=args.lora_bias,
            task_type=TaskType.FEATURE_EXTRACTION
        )
        
        lora_model = get_peft_model(model, lora_config)

        
        
        # 如果指定了特定blocks需要更新，手动控制哪些层需要训练
        if blocks_to_update or update_cross_attention:
            # 先冻结所有LoRA层
            for name, param in lora_model.named_parameters():
                if 'lora' in name.lower():
                    param.requires_grad = False

            # 解冻classifier层, 1.14 自己修改
            for name, param in lora_model.named_parameters():
                if 'classifier' in name:
                    param.requires_grad = True
            
            # 根据block配置启用特定的LoRA层
            if blocks_to_update:
                # 收集需要启用的层名称模式
                enabled_patterns = []
                for group_name, rank in blocks_to_update:
                    # 将组名转换为可能的层名称模式（简化处理）
                    # 实际应该根据模型结构精确匹配，这里使用模糊匹配
                    group_pattern = group_name.replace('_', '').lower()
                    enabled_patterns.append(group_pattern)
                
                # 启用匹配的LoRA层
                for name, param in lora_model.named_parameters():
                    if 'lora' in name.lower():
                        name_lower = name.replace('_', '').lower()
                        for pattern in enabled_patterns:
                            if pattern in name_lower:
                                param.requires_grad = True
                                break
            
            # 如果Cross-Attention需要更新
            if update_cross_attention:
                for name, param in lora_model.named_parameters():
                    if 'lora' in name.lower() and ('crossattention' in name.lower() or 'cross_attention' in name.lower()):
                        param.requires_grad = True
            
            print(f"LoRA applied to {len(blocks_to_update)} blocks (with selective layer training).")
        else:
            # 如果没有指定特定blocks，使用所有LoRA层
            print("LoRA applied to all Linear layers (no specific blocks selected).")
        
        lora_model.print_trainable_parameters()
        return lora_model
        
    except Exception as e:
        print(f"Warning: LoRA application failed: {e}")
        print("Attempting fallback: applying LoRA to all Linear layers without selective control...")
        
        # 后备方案：直接在所有Linear层上应用LoRA，不进行选择性控制
        try:
            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=unique_module_names,
                lora_dropout=args.lora_dropout,
                bias=args.lora_bias,
                task_type=TaskType.FEATURE_EXTRACTION
            )
            
            lora_model = get_peft_model(model, lora_config)
            print("LoRA applied using fallback configuration (all Linear layers trainable).")
            lora_model.print_trainable_parameters()
            return lora_model
        except Exception as e2:
            print(f"Error: Failed to apply LoRA: {e2}")
            print("Returning original model without LoRA.")
            # 返回原始模型，但至少确保参数可以训练
            for param in model.parameters():
                param.requires_grad = True
            return model
    
    return lora_model


def compute_orthogonal_loss(new_weights, old_weights):
    """
    正交约束损失：确保LoRA学习的方向与旧权重空间正交
    L_ortho = ||W_new^T W_old||_F^2
    """
    if new_weights is None or old_weights is None:
        return torch.tensor(0.0)
    
    # 计算Frobenius范数
    ortho_loss = torch.norm(torch.matmul(new_weights.t(), old_weights), p='fro') ** 2
    return ortho_loss


def compute_consistency_loss(model, archive_samples, archive_labels, device):
    """
    语义一致性约束：使用KL散度约束模型对Archive样本的预测分布
    """
    model.eval()
    with torch.no_grad():
        _, _, old_predictions = model(archive_samples)
        old_probs = old_predictions.squeeze()
    
    # 使用二分类的KL散度
    # 简化：使用MSE作为一致性损失
    target_probs = archive_labels.float()
    consistency_loss = F.mse_loss(old_probs, target_probs)
    
    return consistency_loss


def compute_total_loss_v2(predictions, labels, model, archive_samples, archive_labels,
                           old_weights_dict, agent_config, device):
    """
    计算总损失（包含任务损失、正交约束、语义一致性约束）
    """
    # 1. 任务损失
    criterion = nn.BCELoss()
    task_loss = criterion(predictions.squeeze(), labels.float())
    
    # 2. 正交约束
    ortho_weight = agent_config['config']['regularization']['ortho_weight']
    ortho_loss = torch.tensor(0.0).to(device)
    
    # 简化：对LoRA权重应用正交约束（需要从模型中提取）
    # 这里简化处理，实际需要遍历LoRA层
    
    # 3. 语义一致性约束
    consist_weight = agent_config['config']['regularization']['consist_weight']
    # if archive_samples is not None and len(archive_samples) > 0:
    #     consistency_loss = compute_consistency_loss(
    #         model, archive_samples, archive_labels, device
    #     )
    #     print(f"calculate consistency loss: {consistency_loss}")
    # else:
    #     consistency_loss = torch.tensor(0.0).to(device)
    #     print(f"no archive samples, consistency loss is 0")
    
    # TODO: 测试，一致性约束设为0，看情况
    consistency_loss = torch.tensor(0.0).to(device)

    # 总损失
    total_loss = (task_loss + 
                  ortho_weight * ortho_loss + 
                  consist_weight * consistency_loss)
    
    return total_loss, {
        'task_loss': task_loss.item(),
        'ortho_loss': ortho_loss.item() if isinstance(ortho_loss, torch.Tensor) else 0.0,
        'consistency_loss': consistency_loss.item() if isinstance(consistency_loss, torch.Tensor) else 0.0
    }


# ==============================================================================
# 5. 辅助函数
# ==============================================================================

def setup_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    print(f"Random seed set to: {seed}")


# ==============================================================================
# 6. 辅助模型和工具函数
# ==============================================================================

class VAE(nn.Module):
    """辅助VAE模型（用于P(X)监控）"""
    def __init__(self, input_dim, latent_dim=32):
        super(VAE, self).__init__()
        self.encoder_fc1 = nn.Linear(input_dim, 128)
        self.encoder_fc2_mean = nn.Linear(128, latent_dim)
        self.encoder_fc2_logvar = nn.Linear(128, latent_dim)
        self.decoder_fc1 = nn.Linear(latent_dim, 128)
        self.decoder_fc2 = nn.Linear(128, input_dim)
        self.relu = nn.ReLU()

    def encode(self, x):
        h1 = self.relu(self.encoder_fc1(x))
        return self.encoder_fc2_mean(h1), self.encoder_fc2_logvar(h1)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h3 = self.relu(self.decoder_fc1(z))
        return torch.sigmoid(self.decoder_fc2(h3))

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, x.shape[-1]))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss_function(recon_x, x, mu, logvar):
    """VAE损失函数"""
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, x.shape[-1]), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD


def score_detail(y_test, y_test_pred, if_print=True):
    """计算分类性能指标"""
    acc = accuracy_score(y_test, y_test_pred)
    precision = precision_score(y_test, y_test_pred, zero_division=0)
    recall = recall_score(y_test, y_test_pred, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_test_pred)

    if if_print:
        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)

    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist()
    }


def evaluate_classifier(model, data_loader, device):
    """评估分类器性能"""
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for data, labels in data_loader:
            inputs, labels = data.to(device), labels.to(device)
            _, _, classifications = model(inputs)
            preds = (classifications.squeeze() > 0.5).float()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    return score_detail(all_labels, all_preds, if_print=False)


class KnowledgeArchive:
    """知识档案室：存储和检索历史漂移记录"""
    def __init__(self, archive_path, similarity_threshold=0.95, w_attr=0.7, w_centroid=0.3):
        self.archive_path = archive_path
        self.similarity_threshold = similarity_threshold
        self.w_attr = w_attr
        self.w_centroid = w_centroid

        if os.path.exists(self.archive_path):
            print(f"Cleaning up existing archive at: {self.archive_path}")
            # 使用 shutil.rmtree 彻底删除文件夹及其下的所有子文件和文件夹
            shutil.rmtree(self.archive_path)
        os.makedirs(self.archive_path)
        print(f"KnowledgeArchive initialized at path: {self.archive_path}")

    def store(self, samples_to_archive, labels, drift_signature):
        """将知识存入档案室"""
        drift_id = str(uuid.uuid4())
        print(f"Archiving knowledge for drift event: {drift_id}")

        signature_path = os.path.join(self.archive_path, f"{drift_id}_signature.json")
        # 确保向量都转换为list以便JSON序列化
        drift_signature['attribution_vector'] = drift_signature['attribution_vector'].tolist()
        drift_signature['centroid_vector'] = drift_signature['centroid_vector'].tolist()
        with open(signature_path, 'w', encoding='utf-8') as f:
            json.dump(drift_signature, f, indent=4)

        # 使用 detach() 确保张量不在计算图中，才能转换为 numpy
        archive_data = pd.DataFrame(samples_to_archive.detach().cpu().numpy())
        archive_data['label'] = labels.detach().cpu().numpy()
        archive_data_path = os.path.join(self.archive_path, f"{drift_id}_samples.csv")
        archive_data.to_csv(archive_data_path, index=False)

        print(f"Archive for {drift_id} saved successfully.")
        return drift_id

    def find_similar_drift(self, new_attribution_vector, new_centroid_vector):
        """使用混合相似度查找相似的历史漂移"""
        print("Checking archive for similar historical drifts using HYBRID similarity...")
        signature_files = [f for f in os.listdir(self.archive_path) if f.endswith('_signature.json')]
        if not signature_files:
            print("Archive is empty.")
            return False, None

        best_match_id = None
        max_similarity = -1.0
        new_attr_reshaped = new_attribution_vector.reshape(1, -1)

        for sig_file in signature_files:
            try:
                with open(os.path.join(self.archive_path, sig_file), 'r', encoding='utf-8') as f:
                    historical_signature = json.load(f)

                if 'centroid_vector' not in historical_signature:
                    continue

                # 1. 计算归因相似度 (Cosine Similarity)
                historical_attr = np.array(historical_signature['attribution_vector']).reshape(1, -1)
                sim_attr = cosine_similarity(new_attr_reshaped, historical_attr)[0][0]

                # 2. 计算质心相似度 (基于欧氏距离)
                historical_centroid = np.array(historical_signature['centroid_vector'])
                dist_centroid = np.linalg.norm(new_centroid_vector - historical_centroid)
                sim_centroid = 1 / (1 + dist_centroid)  # 将距离转换为0-1之间的相似度

                # 3. 计算混合相似度
                final_similarity = self.w_attr * sim_attr + self.w_centroid * sim_centroid

                if final_similarity > max_similarity:
                    max_similarity = final_similarity
                    best_match_id = sig_file.replace('_signature.json', '')
            except Exception as e:
                print(f"Warning: Could not process archive file {sig_file}. Error: {e}")
                continue

        if max_similarity > self.similarity_threshold:
            print(f"Found a recurring drift! Best match with {best_match_id} (Hybrid Similarity: {max_similarity:.4f})")
            return True, best_match_id
        else:
            print(f"No recurring drift found. (Highest hybrid similarity: {max_similarity:.4f})")
            return False, None

    def retrieve(self, matched_drift_id):
        """根据ID，从档案室加载历史样本"""
        print(f"Retrieving knowledge for drift event: {matched_drift_id}")
        samples_path = os.path.join(self.archive_path, f"{matched_drift_id}_samples.csv")

        if not os.path.exists(samples_path):
            print(f"Warning: Samples file not found for {matched_drift_id}. Returning empty tensors.")
            return torch.Tensor(), torch.Tensor()
        try:
            df = pd.read_csv(samples_path)
            labels = torch.FloatTensor(df['label'].values)
            features = torch.FloatTensor(df.drop('label', axis=1).values)
            print(f"Successfully retrieved {len(features)} samples from archive.")
            return features, labels
        except Exception as e:
            print(f"Error retrieving knowledge for {matched_drift_id}. Error: {e}")
            return torch.Tensor(), torch.Tensor()

