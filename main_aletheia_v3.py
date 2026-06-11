#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   main_aletheia_v3.py
@Contact :   hanxueying@iie.ac.cn
@License :   (C)Copyright 2017-2018, Liugroup-NLPR-CASIA

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
2025/01/XX        xueying      3.0        Aletheia 3.0: 批次级别漂移检测（按批次整体判别并直接更新）
'''

import torch
import torch.nn as nn
import numpy as np
import argparse
import warnings
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd

# 导入Aletheia 2.0模块（完全自包含）
from utils_aletheia_v3 import (
    AletheiaV2_IDS_Model,
    fast_path_detection,
    diagnostic_path_gradient,
    generate_drift_signature,
    generate_drift_signature_batch,
    CognitiveControlAgent,
    SteadyBuffer,
    apply_targeted_lora_v2,
    compute_total_loss_v2,
    setup_seed,
    evaluate_classifier,
    KnowledgeArchive,
    compute_due_uncertainty,
    compute_prediction_entropy,
    compute_logical_consistency
)

# 导入LLM特征分组模块
from feature_grouping import get_feature_grouping

warnings.filterwarnings('ignore')


def load_llm_feature_groups(config_path, train_csv_path, force_regenerate=False):
    """
    加载LLM生成的特征分组配置
    如果配置文件不存在或force_regenerate=True，则调用LLM重新生成
    """
    if force_regenerate or not os.path.exists(config_path):
        print("Generating feature groups using LLM...")
        config = get_feature_grouping(train_csv_path)
        if isinstance(config, str):  # 错误信息
            raise ValueError(f"LLM grouping failed: {config}")
        
        # 保存配置
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4)
        print(f"Feature grouping config saved to {config_path}")
    else:
        print(f"Loading feature grouping config from {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    
    return config


def convert_llm_groups_to_dict(llm_config, feature_names):
    """
    将LLM生成的分组配置转换为模型需要的格式
    Returns:
        feature_groups_dict: Dict[str, List[int]] - 组名到特征索引列表的映射
        block_metadata: Dict[str, Dict] - 组名到元数据的映射（用于后续的Rank分配等）
    """
    feature_groups_dict = {}
    block_metadata = {}
    
    # 创建特征名到索引的映射
    feature_to_index = {name: idx for idx, name in enumerate(feature_names)}
    
    for block in llm_config.get('feature_blocks', []):
        block_name = block['block_name']
        features = block['features']
        
        # 找到这些特征在feature_names中的索引
        indices = []
        for feat_name in features:
            if feat_name in feature_to_index:
                # 精确匹配：直接添加索引
                indices.append(feature_to_index[feat_name])
            else:
                matched_indices = []
                for idx, full_name in enumerate(feature_names):
                    if (feat_name in full_name and 
                        (full_name.startswith(feat_name + '_') or full_name == feat_name)):
                        matched_indices.append(idx)
                
                if matched_indices:
                    indices.extend(matched_indices)
                else:
                    print(f"Warning: Feature '{feat_name}' not found in feature list")
        
        if len(indices) > 0:
            feature_groups_dict[block_name] = indices
            block_metadata[block_name] = {
                'semantic_logic': block.get('semantic_logic', ''),
                'drift_sensitivity': block.get('drift_sensitivity', 'Medium'),
                'initial_rank_priority': block.get('initial_rank_priority', 'Medium')
            }
    
    return feature_groups_dict, block_metadata


def load_data_from_csv(train_path, eval_path, update_path):
    """
    从CSV文件加载数据
    假设CSV文件包含特征列和标签列（标签列名为'label'）
    train.csv: 用于初始训练
    eval.csv: 用于评估
    update.csv: 用于在线流处理
    """
    print(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path, low_memory=False)
    
    print(f"Loading evaluation data from {eval_path}")
    eval_df = pd.read_csv(eval_path, low_memory=False)
    
    print(f"Loading update data from {update_path}")
    update_df = pd.read_csv(update_path, low_memory=False)
    
    # 校验：检查标签列是否存在
    if 'label' not in train_df.columns:
        raise ValueError("'label' column not found in training data")
    if 'label' not in eval_df.columns:
        raise ValueError("'label' column not found in evaluation data")
    if 'label' not in update_df.columns:
        raise ValueError("'label' column not found in update data")
    
    y_train = train_df['label'].astype(float).values
    y_eval = eval_df['label'].astype(float).values
    y_update = update_df['label'].astype(float).values
    
    # 提取特征列（排除标签和非特征列）
    exclude_cols = ['label', 'sub_label', 'id', 'expiration_id',
                    'src_ip', 'src_mac', 'src_oui', 'src_port',
                    'dst_ip', 'dst_mac', 'dst_oui', 'dst_port',
                    'protocol', 'ip_version', 'vlan_id', 'tunnel_id',
                    'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
                    'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
                    'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
                    'splt_direction', 'splt_ps', 'splt_piat_ms',
                    'application_name', 'application_category_name', 'application_is_guessed',
                    'application_confidence', 'requested_server_name', 'client_fingerprint', 'server_fingerprint',
                    'user_agent', 'content_type', 'readable_start_time', 'readable_end_time']
    
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    x_train = train_df[feature_cols].values
    x_eval = eval_df[feature_cols].values
    x_update = update_df[feature_cols].values
    
    # 处理分类特征（One-Hot编码）
    # 检查是否有object类型的列
    categorical_cols = train_df[feature_cols].select_dtypes(include=['object']).columns.tolist()
    if len(categorical_cols) > 0:
        print(f"Found {len(categorical_cols)} categorical columns, applying One-Hot encoding...")
        # 合并所有数据以确保One-Hot编码一致性
        full_df = pd.concat([train_df[feature_cols], eval_df[feature_cols], update_df[feature_cols]], ignore_index=True)
        full_df_encoded = pd.get_dummies(full_df, columns=categorical_cols)
        
        train_size = len(train_df)
        eval_size = len(eval_df)
        x_train = full_df_encoded[:train_size].values
        x_eval = full_df_encoded[train_size:train_size+eval_size].values
        x_update = full_df_encoded[train_size+eval_size:].values
        
        feature_names = full_df_encoded.columns.tolist()
    else:
        feature_names = feature_cols
    
    return (x_train, y_train, x_eval, y_eval, x_update, y_update, feature_names)


def process_cluster_update(
    cluster_id, cluster_data, model, memory_buffer_x, memory_buffer_y,
    baseline_grad, baseline_grad_mean, feature_groups_dict, knowledge_archive,
    control_agent, steady_buffer, args, device, eval_test_loader, update_test_loader,
    performance_log, log_filename, drift_buffer, batch_num=None,
    collaborative_labeling_stats_ref=None,
    total_recurring_drifts_ref=None
):
    """
    处理单个聚类的完整更新流程（重构后的通用函数）
    
    Args:
        cluster_id: 聚类ID
        cluster_data: 聚类数据字典，包含 'samples', 'labels', 'gradients', 'count'
        model: 当前模型
        memory_buffer_x, memory_buffer_y: 记忆库（会被修改）
        baseline_grad, baseline_grad_mean: 基准梯度（会被修改）
        feature_groups_dict: 特征组字典
        knowledge_archive: 知识档案室
        control_agent: 控制智能体
        steady_buffer: 稳态缓冲区
        args: 参数对象
        device: 计算设备
        eval_test_loader, update_test_loader: 评估数据加载器
        performance_log: 性能日志列表（会被修改）
        log_filename: 日志文件名
        drift_buffer: 漂移缓冲区（会被修改）
        batch_num: 批次号（用于日志，可选）
        collaborative_labeling_stats_ref: 人机协同标记统计的引用（dict，会被修改）
        total_recurring_drifts_ref: 总重复漂移数的引用（列表，会被修改）
    
    Returns:
        dict: 包含更新后的状态
            - 'model': 更新后的模型
            - 'memory_buffer_x': 更新后的记忆库X
            - 'memory_buffer_y': 更新后的记忆库Y
            - 'baseline_grad': 更新后的基准梯度
            - 'baseline_grad_mean': 更新后的基准梯度均值
            - 'performance_log': 更新后的性能日志
            - 'success': 是否成功处理
    """
    try:
        # 1. 聚合诊断：生成漂移签名
        print("--- Aggregated Drift Signature Generation ---")
        
        aggregated_samples = cluster_data['samples']  # [N, feature_dim]
        aggregated_labels = cluster_data['labels']  # [N]
        aggregated_gradients = cluster_data['gradients']  # [N, feature_dim]
        
        # 生成聚合漂移签名
        aggregated_labels_for_signature = aggregated_labels if args.use_ground_truth_labels else None
        # v3：纯批次级漂移签名生成（不做样本级筛选）
        drift_signature = generate_drift_signature_batch(
            model=model,
            data=aggregated_samples,
            baseline_data=memory_buffer_x,
            baseline_grad=baseline_grad,
            feature_groups=feature_groups_dict,
            device=device,
            labels=aggregated_labels_for_signature
        )
        
        # 如果漂移签名为None，跳过这个聚类
        if drift_signature is None:
            print(f"  Warning: Failed to generate drift signature for {cluster_id}. Adding to memory only.")
            # 即使失败，也添加到记忆库
            if aggregated_labels.dim() == 0:
                aggregated_labels = aggregated_labels.unsqueeze(0)
            memory_buffer_x = torch.cat([memory_buffer_x, aggregated_samples])
            memory_buffer_y = torch.cat([memory_buffer_y, aggregated_labels])
            if drift_buffer is not None:
                drift_buffer.remove_cluster(cluster_id)
            return {
                'model': model,
                'memory_buffer_x': memory_buffer_x,
                'memory_buffer_y': memory_buffer_y,
                'baseline_grad': baseline_grad,
                'baseline_grad_mean': baseline_grad_mean,
                'performance_log': performance_log,
                'success': False
            }
        
        print(f"  Aggregated Drift Signature: CD={drift_signature['CD']:.4f}, "
              f"LC={drift_signature['LC']:.4f}, DUE={drift_signature['DUE']:.4f}")
        
        # 2. 人机协同标记 (Human-AI Collaborative Labeling)
        update_point_prefix = f'batch_{batch_num}_' if batch_num is not None else 'final_cleanup_'
        print("--- Human-AI Collaborative Labeling ---")

        num_samples_in_cluster = len(aggregated_samples)
        if aggregated_labels.dim() == 0:
            aggregated_labels = aggregated_labels.unsqueeze(0)

        # Step 1: 专家种子标注 — 抽取少量锚点种子，由专家即时标注（实验中用 GT 模拟）
        num_expert_seeds = max(1, int(num_samples_in_cluster * args.active_learning_ratio))
        num_expert_seeds = min(num_expert_seeds, num_samples_in_cluster)
        seed_indices = torch.randperm(num_samples_in_cluster, device=device)[:num_expert_seeds]
        remaining_mask = torch.ones(num_samples_in_cluster, dtype=torch.bool, device=device)
        remaining_mask[seed_indices] = False
        remaining_indices = torch.where(remaining_mask)[0]

        expert_samples = aggregated_samples[seed_indices]
        expert_labels = aggregated_labels[seed_indices]
        unlabeled_samples = aggregated_samples[remaining_indices]
        unlabeled_ground_truth = aggregated_labels[remaining_indices]

        print(f"  Step 1 Expert Seed Annotation: {num_expert_seeds}/{num_samples_in_cluster} anchor seeds")

        # Step 2 & 3: LLM 距离感知伪标记 + 模糊变体拒绝
        labeling_result = control_agent.collaborative_label_drift_cluster(
            expert_samples=expert_samples,
            expert_labels=expert_labels,
            unlabeled_samples=unlabeled_samples,
            ground_truth_labels=unlabeled_ground_truth,
            drift_signature=drift_signature,
        )

        accepted_samples = labeling_result['accepted_samples']
        accepted_labels = labeling_result['accepted_labels']
        rejected_samples = labeling_result['rejected_samples']
        rejected_labels = labeling_result['rejected_labels']
        labeling_stats = labeling_result['stats']

        print(f"  Step 2 Distance-Aware Pseudo-Labeling: {labeling_stats['llm_labeled_count']} samples accepted")
        print(f"  Step 3 Ambiguous Variant Rejection: {labeling_stats['rejected_count']} samples returned to expert")

        # Step 4: 构建漂移簇标记结果 D_drift = D_expert ∪ D_pseudo ∪ D_expert_verified
        drift_parts_x = [expert_samples]
        drift_parts_y = [expert_labels.float()]
        if len(accepted_samples) > 0:
            drift_parts_x.append(accepted_samples)
            drift_parts_y.append(accepted_labels)
        if len(rejected_samples) > 0 and len(rejected_labels) > 0:
            drift_parts_x.append(rejected_samples)
            drift_parts_y.append(rejected_labels)

        final_new_samples_x = torch.cat(drift_parts_x, dim=0)
        final_new_samples_y = torch.cat(drift_parts_y, dim=0)
        label_usage_mode = 'human_ai_collaborative'

        if collaborative_labeling_stats_ref is not None:
            for key in ['expert_seed_count', 'llm_labeled_count', 'rejected_count', 'expert_verified_count', 'total_drift_samples']:
                collaborative_labeling_stats_ref[key] = collaborative_labeling_stats_ref.get(key, 0) + labeling_stats.get(key, 0)
            collaborative_labeling_stats_ref['update_events'] = collaborative_labeling_stats_ref.get('update_events', 0) + 1
        
        # 3. 控制平面的LLM驱动更新
        print("--- LLM-Driven Control ---")
        
        # RAG检索：查找相似历史漂移
        attribution_vector = np.array(drift_signature['attribution_scores'])
        centroid_vector = aggregated_samples.mean(dim=0).detach().cpu().numpy()
        
        is_recurring, matched_id = knowledge_archive.find_similar_drift(
            attribution_vector, centroid_vector
        )
        
        if is_recurring:
            print(f"  Recurring drift detected! Matched ID: {matched_id}")
            drift_type = 'recurring'
            if total_recurring_drifts_ref is not None:
                total_recurring_drifts_ref[0] += 1
        else:
            print(f"  New drift pattern detected.")
            drift_type = 'new'
        
        # 智能体生成微调配置
        agent_config = control_agent.diagnose_and_configure(
            drift_signature, feature_groups_dict
        )
        print(f"  Agent Diagnosis: {agent_config['diagnosis']}")
        print(f"  Agent Config: {agent_config['config']}")
        
        # 保存LLM诊断结果
        llm_diagnosis = agent_config['diagnosis']
        llm_config_json = json.dumps(agent_config['config'])
        
        # 4. 记忆库更新（写入协同标记后的漂移样本）
        print("--- Memory Buffer Update ---")
        if final_new_samples_y.dim() == 0:
            final_new_samples_y = final_new_samples_y.unsqueeze(0)

        memory_buffer_x = torch.cat([memory_buffer_x, final_new_samples_x])
        memory_buffer_y = torch.cat([memory_buffer_y, final_new_samples_y])

        print(f"  Added {len(final_new_samples_x)} collaboratively labeled samples from {cluster_id} to memory buffer.")

        # 5. 动态自适应数据集 D_update：稳态锚点 + 周期性漂移历史再现
        print("--- Dynamic Adaptive Dataset Construction (D_update) ---")
        archive_samples = None
        archive_labels = None
        
        # Task 2: 历史漂移回放
        if is_recurring and matched_id is not None:
            print(f"  Retrieving historical samples for recurring drift: {matched_id}")
            historical_samples, historical_labels = knowledge_archive.retrieve(matched_id)
            if len(historical_samples) > 0:
                num_historical = min(args.historical_samples_number, len(historical_samples))
                historical_indices = torch.randperm(len(historical_samples), device=device)[:num_historical]
                archive_samples = historical_samples[historical_indices]
                archive_labels = historical_labels[historical_indices]
                print(f"  Retrieved {len(archive_samples)} historical samples for data augmentation")
        
        # Task 3: 从SteadyBuffer抽取稳态样本
        steady_samples, steady_labels = steady_buffer.sample(num_samples=args.steady_samples_number)
        if len(steady_samples) > 0:
            print(f"  Retrieved {len(steady_samples)} steady samples from SteadyBuffer as cognitive anchors")
            if archive_samples is not None:
                archive_samples = torch.cat([archive_samples, steady_samples])
                archive_labels = torch.cat([archive_labels, steady_labels])
            else:
                archive_samples = steady_samples
                archive_labels = steady_labels
        
        # 6. 定向LoRA微调
        print("--- Targeted LoRA Fine-tuning ---")
        lora_model = apply_targeted_lora_v2(
            model, drift_signature, agent_config, feature_groups_dict, args
        )
        
        # 微调前：记录权重
        print("\n--- Pre-training Weight Check ---")
        pre_weight_sum, pre_param_count = compute_model_weight_sum(lora_model, include_lora=False)
        pre_weight_norm = compute_model_weight_norm(lora_model, include_lora=False)
        print(f"Pre-training weight sum (base_model only): {pre_weight_sum:.6f}")
        print(f"Pre-training weight L2 norm (base_model only): {pre_weight_norm:.6f}")
        print(f"Base model parameters: {pre_param_count:,}")
        
        lora_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, lora_model.parameters()),
            lr=1e-3
            # lr=5e-3
        )
        
        # ========== 类别均衡：从steady_buffer采样补充样本 ==========
        print("\n--- Class Balancing: Sampling from SteadyBuffer ---")
        
        # 1. 统计当前memory_buffer的类别分布
        if len(memory_buffer_y) > 0:
            labels_int = memory_buffer_y.long()
            unique_labels, counts = torch.unique(labels_int, return_counts=True)
            label_to_count = {int(label): int(count) for label, count in zip(unique_labels.cpu().numpy(), counts.cpu().numpy())}
            
            print("--- Current Memory Buffer Distribution ---")
            for label in sorted(label_to_count.keys()):
                print(f"  Class {label}: {label_to_count[label]} samples")
            
            # 找出数量最多的类别作为目标均衡数量
            max_count = max(label_to_count.values())
            print(f"\n  Target balanced count per class: {max_count}")
            
            # 2. 从steady_buffer按类别采样
            if len(steady_buffer.samples) > 0:
                # 将steady_buffer的samples和labels转换为tensor以便处理
                # 确保所有samples都在正确的device上并且形状一致
                steady_samples_list = [s.to(device) if s.device != device else s for s in steady_buffer.samples]
                steady_samples_tensor = torch.stack(steady_samples_list)
                
                # 处理labels：确保都是标量tensor
                steady_labels_list = []
                for label in steady_buffer.labels:
                    if isinstance(label, torch.Tensor):
                        label_val = label.squeeze().item() if label.numel() > 0 else float(label.item())
                    else:
                        label_val = float(label)
                    steady_labels_list.append(label_val)
                
                steady_labels_tensor = torch.tensor(steady_labels_list, device=device, dtype=torch.float)
                if steady_labels_tensor.dim() == 0:
                    steady_labels_tensor = steady_labels_tensor.unsqueeze(0)
                
                # 统计steady_buffer的类别分布
                steady_labels_int = steady_labels_tensor.long()
                steady_unique_labels, steady_counts = torch.unique(steady_labels_int, return_counts=True)
                steady_label_to_count = {int(label): int(count) for label, count in zip(steady_unique_labels.cpu().numpy(), steady_counts.cpu().numpy())}
                
                print("\n--- SteadyBuffer Distribution (before sampling) ---")
                for label in sorted(steady_label_to_count.keys()):
                    print(f"  Class {label}: {steady_label_to_count[label]} samples")
                
                # 按类别采样，补充到目标数量
                balanced_samples_list = []
                balanced_labels_list = []
                sampled_stats = {}
                
                for target_label in sorted(label_to_count.keys()):
                    current_count = label_to_count[target_label]
                    needed_count = max_count - current_count
                    
                    if needed_count > 0:
                        # 找到steady_buffer中该类别的所有样本索引
                        label_mask = (steady_labels_int == target_label)
                        available_indices = torch.where(label_mask)[0]
                        
                        if len(available_indices) > 0:
                            # 随机采样，最多采样needed_count个
                            num_to_sample = min(needed_count, len(available_indices))
                            sampled_indices = available_indices[torch.randperm(len(available_indices), device=device)[:num_to_sample]]
                            
                            # 收集采样的样本
                            sampled_samples = steady_samples_tensor[sampled_indices]
                            sampled_labels = steady_labels_tensor[sampled_indices]
                            
                            balanced_samples_list.append(sampled_samples)
                            balanced_labels_list.append(sampled_labels)
                            sampled_stats[target_label] = num_to_sample
                            
                            print(f"  Sampling {num_to_sample} samples of class {target_label} from SteadyBuffer")
                        else:
                            sampled_stats[target_label] = 0
                            print(f"  No samples of class {target_label} available in SteadyBuffer")
                    else:
                        sampled_stats[target_label] = 0
                
                # 合并采样的样本
                if len(balanced_samples_list) > 0:
                    balanced_samples = torch.cat(balanced_samples_list, dim=0)
                    balanced_labels = torch.cat(balanced_labels_list, dim=0)
                    
                    # 添加到memory_buffer
                    memory_buffer_x = torch.cat([memory_buffer_x, balanced_samples])
                    memory_buffer_y = torch.cat([memory_buffer_y, balanced_labels])
                    
                    print(f"\n  Added {len(balanced_samples)} balanced samples from SteadyBuffer to memory buffer")
                    
                    # 打印被采样的steady_buffer样本的分布情况
                    print("\n--- SteadyBuffer Samples Distribution (sampled) ---")
                    for label in sorted(sampled_stats.keys()):
                        print(f"  Class {label}: {sampled_stats[label]} samples sampled")
                else:
                    print("\n  No additional samples needed or available for balancing")
            else:
                print("  SteadyBuffer is empty, skipping class balancing")
            
            # 3. 打印均衡后的memory_buffer类别分布
            labels_int_after = memory_buffer_y.long()
            unique_labels_after, counts_after = torch.unique(labels_int_after, return_counts=True)
            label_to_count_after = {int(label): int(count) for label, count in zip(unique_labels_after.cpu().numpy(), counts_after.cpu().numpy())}
            
            print("\n--- Memory Buffer Distribution (after balancing) ---")
            for label in sorted(label_to_count_after.keys()):
                print(f"  Class {label}: {label_to_count_after[label]} samples")
        else:
            print("  Memory buffer is empty, skipping class balancing")
        
        # ========== 准备训练数据 ==========
        online_train_ds = TensorDataset(memory_buffer_x, memory_buffer_y)
        online_train_loader = DataLoader(online_train_ds, batch_size=args.bs, shuffle=True)
        
        print(f"\n--- LoRA Training ({args.epoch_1} epochs), total samples: {len(online_train_ds)} ---")
        
        lora_model.train()
        
        # 记录每个epoch的loss统计
        epoch_losses = []
        
        for epoch in range(args.epoch_1):
            epoch_total_loss = 0.0
            epoch_task_loss = 0.0
            epoch_ortho_loss = 0.0
            epoch_consist_loss = 0.0
            num_batches = 0
            
            for batch_idx, (data, labels) in enumerate(online_train_loader):
                inputs, labels = data.to(device), labels.to(device)
                lora_optimizer.zero_grad()
                
                _, _, classifications = lora_model(inputs)
                
                # 计算总损失
                total_loss, loss_components = compute_total_loss_v2(
                    predictions=classifications,
                    labels=labels,
                    model=lora_model,
                    archive_samples=archive_samples,
                    archive_labels=archive_labels,
                    old_weights_dict=None,
                    agent_config=agent_config,
                    device=device
                )
                
                total_loss.backward()
                lora_optimizer.step()
                
                # 累加loss用于统计
                epoch_total_loss += total_loss.item()
                if isinstance(loss_components, dict):
                    epoch_task_loss += loss_components.get('task_loss', total_loss.item())
                    epoch_ortho_loss += loss_components.get('ortho_loss', 0.0)
                    epoch_consist_loss += loss_components.get('consist_loss', 0.0)
                num_batches += 1
                
                # 打印每个batch的loss
                if (batch_idx + 1) % max(1, len(online_train_loader) // 4) == 0:
                    print(f"  Epoch {epoch+1}/{args.epoch_1}, Batch {batch_idx+1}/{len(online_train_loader)}, "
                          f"Loss: {total_loss.item():.6f}", end="")
                    if isinstance(loss_components, dict):
                        print(f" (Task: {loss_components.get('task_loss', 0):.6f}, "
                              f"Ortho: {loss_components.get('ortho_loss', 0):.6f}, "
                              f"Consist: {loss_components.get('consist_loss', 0):.6f})")
                    else:
                        print()
            
            # 计算epoch平均loss
            avg_total_loss = epoch_total_loss / num_batches if num_batches > 0 else 0.0
            avg_task_loss = epoch_task_loss / num_batches if num_batches > 0 else 0.0
            avg_ortho_loss = epoch_ortho_loss / num_batches if num_batches > 0 else 0.0
            avg_consist_loss = epoch_consist_loss / num_batches if num_batches > 0 else 0.0
            
            epoch_losses.append({
                'epoch': epoch + 1,
                'total_loss': avg_total_loss,
                'task_loss': avg_task_loss,
                'ortho_loss': avg_ortho_loss,
                'consist_loss': avg_consist_loss
            })
            
            print(f"Epoch {epoch+1}/{args.epoch_1} - Avg Loss: {avg_total_loss:.6f} "
                  f"(Task: {avg_task_loss:.6f}, Ortho: {avg_ortho_loss:.6f}, Consist: {avg_consist_loss:.6f})")
        
        # 合并LoRA权重前的权重检查
        print("\n--- Pre-merge Weight Check ---")
        pre_merge_base_sum, _ = compute_model_weight_sum(lora_model, include_lora=False)
        pre_merge_total_sum, _ = compute_model_weight_sum(lora_model, include_lora=True)
        pre_merge_base_norm = compute_model_weight_norm(lora_model, include_lora=False)
        pre_merge_total_norm = compute_model_weight_norm(lora_model, include_lora=True)
        
        # 合并LoRA权重
        model = lora_model.merge_and_unload()
        print("LoRA adaptation finished. LoRA weights merged into base model.")
        
        # 微调后：记录权重并计算变化量
        print("\n--- Post-training Weight Check ---")
        post_weight_sum, post_param_count = compute_model_weight_sum(model, include_lora=False)
        post_weight_norm = compute_model_weight_norm(model, include_lora=False)
        
        # 计算权重变化
        weight_change_sum = post_weight_sum - pre_merge_total_sum
        weight_change_norm = post_weight_norm - pre_merge_total_norm
        weight_change_percent = (weight_change_sum / abs(pre_merge_total_sum) * 100) if pre_merge_total_sum != 0 else 0.0
        weight_change_from_initial_sum = post_weight_sum - pre_weight_sum
        weight_change_from_initial_norm = post_weight_norm - pre_weight_norm
        weight_change_from_initial_percent = (weight_change_from_initial_sum / abs(pre_weight_sum) * 100) if pre_weight_sum != 0 else 0.0
        
        print(f"\n--- Weight Change Analysis ---")
        print(f"Change from pre-training (base_model only):")
        print(f"  Weight sum change: {weight_change_from_initial_sum:.6f} ({weight_change_from_initial_percent:+.4f}%)")
        print(f"  Weight L2 norm change: {weight_change_from_initial_norm:.6f}")
        print(f"Change from pre-merge (base + LoRA):")
        print(f"  Weight sum change: {weight_change_sum:.6f} ({weight_change_percent:+.4f}%)")
        print(f"  Weight L2 norm change: {weight_change_norm:.6f}")
        
        # 保存loss历史
        if epoch_losses:
            print(f"\n--- Training Loss History ---")
            for loss_record in epoch_losses:
                print(f"Epoch {loss_record['epoch']}: "
                      f"Total={loss_record['total_loss']:.6f}, "
                      f"Task={loss_record['task_loss']:.6f}, "
                      f"Ortho={loss_record['ortho_loss']:.6f}, "
                      f"Consist={loss_record['consist_loss']:.6f}")
        
        # 7. 更新基准梯度
        baseline_samples = memory_buffer_x[:min(1000, len(memory_buffer_x))].to(device)
        with torch.no_grad():
            _, _, baseline_predictions = model(baseline_samples)
            baseline_labels = (baseline_predictions.squeeze() > 0.5).float()
        baseline_grad_batch = diagnostic_path_gradient(model, baseline_samples, baseline_labels, device, per_sample=True)
        baseline_grad_mean = baseline_grad_batch.mean(dim=0)
        baseline_grad = baseline_grad_batch
        
        # 8. 存储漂移记录
        num_to_archive = min(100, len(final_new_samples_x))
        archive_indices = torch.randperm(len(final_new_samples_x))[:num_to_archive]
        archive_samples_for_storage = final_new_samples_x[archive_indices]
        archive_labels_for_storage = final_new_samples_y[archive_indices]
        
        drift_signature_for_archive = {
            'attribution_vector': np.array(drift_signature['attribution_scores']),
            'centroid_vector': aggregated_samples.mean(dim=0).detach().cpu().numpy()
        }
        drift_id = knowledge_archive.store(archive_samples_for_storage, archive_labels_for_storage, drift_signature_for_archive)
        print(f"  Drift stored with ID: {drift_id}")
        
        # v3：按批次直接更新时不需要 DriftBuffer；若传入则兼容删除
        if drift_buffer is not None:
            drift_buffer.remove_cluster(cluster_id)
            print(f"  Removed {cluster_id} from drift buffer after update.")
        
        # 9. 性能评估
        print("--- Evaluating Model after Update ---")
        model.eval()
        
        # 计算聚合样本的平均指标
        with torch.no_grad():
            _, _, aggregated_predictions = model(aggregated_samples)
            aggregated_entropy = compute_prediction_entropy(model, aggregated_samples, device)
            aggregated_due = compute_due_uncertainty(model, aggregated_samples, device)
        
        aggregated_entropy_mean = aggregated_entropy.mean().item() if aggregated_entropy.dim() > 0 else aggregated_entropy.item()
        aggregated_due_mean = aggregated_due.mean().item() if isinstance(aggregated_due, torch.Tensor) and aggregated_due.dim() > 0 else float(aggregated_due)
        
        # 评估 eval.csv
        print(f"  Evaluating on eval.csv after {cluster_id} update...")
        post_drift_metrics_eval = evaluate_classifier(model, eval_test_loader, device)
        post_drift_metrics_eval['update_point'] = f'{update_point_prefix}{cluster_id}'
        post_drift_metrics_eval['drift_type'] = drift_type
        post_drift_metrics_eval['dataset'] = 'eval'
        post_drift_metrics_eval['CD'] = drift_signature['CD']
        post_drift_metrics_eval['LC'] = drift_signature['LC']
        post_drift_metrics_eval['DUE'] = drift_signature['DUE']
        post_drift_metrics_eval['entropy'] = aggregated_entropy_mean
        post_drift_metrics_eval['drift_ratio'] = drift_signature.get('drift_ratio', 1.0)
        post_drift_metrics_eval['drift_sample_count'] = len(aggregated_samples)
        post_drift_metrics_eval['total_sample_count'] = len(aggregated_samples)
        post_drift_metrics_eval['cluster_id'] = cluster_id
        post_drift_metrics_eval['llm_diagnosis'] = llm_diagnosis
        post_drift_metrics_eval['llm_config'] = llm_config_json
        post_drift_metrics_eval['label_usage_mode'] = label_usage_mode
        post_drift_metrics_eval['expert_seed_count'] = labeling_stats['expert_seed_count']
        post_drift_metrics_eval['llm_labeled_count'] = labeling_stats['llm_labeled_count']
        post_drift_metrics_eval['rejected_count'] = labeling_stats['rejected_count']
        if is_recurring:
            post_drift_metrics_eval['matched_drift_id'] = matched_id
        
        # 添加权重变化信息
        post_drift_metrics_eval['pre_weight_sum'] = pre_weight_sum
        post_drift_metrics_eval['post_weight_sum'] = post_weight_sum
        post_drift_metrics_eval['weight_change_sum'] = weight_change_from_initial_sum
        post_drift_metrics_eval['weight_change_percent'] = weight_change_from_initial_percent
        post_drift_metrics_eval['pre_weight_norm'] = pre_weight_norm
        post_drift_metrics_eval['post_weight_norm'] = post_weight_norm
        post_drift_metrics_eval['weight_change_norm'] = weight_change_from_initial_norm
        
        # 添加训练loss历史
        if epoch_losses:
            post_drift_metrics_eval['training_loss_history'] = json.dumps(epoch_losses)
            post_drift_metrics_eval['final_epoch_loss'] = epoch_losses[-1]['total_loss'] if epoch_losses else None
            post_drift_metrics_eval['initial_epoch_loss'] = epoch_losses[0]['total_loss'] if epoch_losses else None
        
        performance_log.append(post_drift_metrics_eval)
        
        # 评估 update.csv
        print(f"  Evaluating on update.csv after {cluster_id} update...")
        post_drift_metrics_update = evaluate_classifier(model, update_test_loader, device)
        post_drift_metrics_update['update_point'] = f'{update_point_prefix}{cluster_id}'
        post_drift_metrics_update['drift_type'] = drift_type
        post_drift_metrics_update['dataset'] = 'update'
        post_drift_metrics_update['CD'] = drift_signature['CD']
        post_drift_metrics_update['LC'] = drift_signature['LC']
        post_drift_metrics_update['DUE'] = drift_signature['DUE']
        post_drift_metrics_update['entropy'] = aggregated_entropy_mean
        post_drift_metrics_update['drift_ratio'] = drift_signature.get('drift_ratio', 1.0)
        post_drift_metrics_update['drift_sample_count'] = len(aggregated_samples)
        post_drift_metrics_update['total_sample_count'] = len(aggregated_samples)
        post_drift_metrics_update['cluster_id'] = cluster_id
        post_drift_metrics_update['llm_diagnosis'] = llm_diagnosis
        post_drift_metrics_update['llm_config'] = llm_config_json
        post_drift_metrics_update['label_usage_mode'] = label_usage_mode
        post_drift_metrics_update['expert_seed_count'] = labeling_stats['expert_seed_count']
        post_drift_metrics_update['llm_labeled_count'] = labeling_stats['llm_labeled_count']
        post_drift_metrics_update['rejected_count'] = labeling_stats['rejected_count']
        if is_recurring:
            post_drift_metrics_update['matched_drift_id'] = matched_id
        
        # 添加权重变化信息
        post_drift_metrics_update['pre_weight_sum'] = pre_weight_sum
        post_drift_metrics_update['post_weight_sum'] = post_weight_sum
        post_drift_metrics_update['weight_change_sum'] = weight_change_from_initial_sum
        post_drift_metrics_update['weight_change_percent'] = weight_change_from_initial_percent
        post_drift_metrics_update['pre_weight_norm'] = pre_weight_norm
        post_drift_metrics_update['post_weight_norm'] = post_weight_norm
        post_drift_metrics_update['weight_change_norm'] = weight_change_from_initial_norm
        
        # 添加训练loss历史
        if epoch_losses:
            post_drift_metrics_update['training_loss_history'] = json.dumps(epoch_losses)
            post_drift_metrics_update['final_epoch_loss'] = epoch_losses[-1]['total_loss'] if epoch_losses else None
            post_drift_metrics_update['initial_epoch_loss'] = epoch_losses[0]['total_loss'] if epoch_losses else None
        
        performance_log.append(post_drift_metrics_update)
        
        save_performance_log(performance_log, log_filename)
        
        return {
            'model': model,
            'memory_buffer_x': memory_buffer_x,
            'memory_buffer_y': memory_buffer_y,
            'baseline_grad': baseline_grad,
            'baseline_grad_mean': baseline_grad_mean,
            'performance_log': performance_log,
            'success': True
        }
    except Exception as e:
        print(f"Error processing cluster {cluster_id}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'model': model,
            'memory_buffer_x': memory_buffer_x,
            'memory_buffer_y': memory_buffer_y,
            'baseline_grad': baseline_grad,
            'baseline_grad_mean': baseline_grad_mean,
            'performance_log': performance_log,
            'success': False
        }


def save_performance_log(log_list, file_path):
    """保存性能日志"""
    if not log_list:
        return
    try:
        log_df = pd.DataFrame(log_list)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        log_df.to_csv(file_path, index=False)
        print(f"Performance log saved to {file_path}")
    except Exception as e:
        print(f"Error saving performance log: {e}")


def compute_model_weight_sum(model, include_lora=True):
    """
    计算模型所有权重的总和（用于权重变化检查）
    兼容PEFT包装的模型和普通模型
    
    Args:
        model: PyTorch模型（可能是PEFT包装的）
        include_lora: 如果为True，包括LoRA参数（仅对PEFT模型有效）
    """
    total_sum = 0.0
    param_count = 0
    
    # 检查是否是PEFT模型
    if hasattr(model, 'base_model'):
        # PEFT包装的模型：访问base_model中的所有参数
        base_model = model.base_model
        if hasattr(base_model, 'model'):
            base_model = base_model.model
        
        # 计算base_model的参数
        for name, param in base_model.named_parameters():
            if param.data is not None:
                total_sum += param.data.sum().item()
                param_count += param.numel()
        
        # 如果包括LoRA参数，也计算LoRA的参数
        if include_lora:
            for name, param in model.named_parameters():
                if 'lora' in name.lower() and param.data is not None:
                    total_sum += param.data.sum().item()
                    param_count += param.numel()
    else:
        # 普通模型，直接访问所有参数
        for name, param in model.named_parameters():
            if param.data is not None:
                total_sum += param.data.sum().item()
                param_count += param.numel()
    
    return total_sum, param_count


def compute_model_weight_norm(model, include_lora=True):
    """
    计算模型权重的L2范数（用于权重变化检查）
    兼容PEFT包装的模型和普通模型
    
    Args:
        model: PyTorch模型（可能是PEFT包装的）
        include_lora: 如果为True，包括LoRA参数（仅对PEFT模型有效）
    """
    total_norm = 0.0
    
    # 检查是否是PEFT模型
    if hasattr(model, 'base_model'):
        # PEFT包装的模型
        base_model = model.base_model
        if hasattr(base_model, 'model'):
            base_model = base_model.model
        
        # 计算base_model的参数范数
        for name, param in base_model.named_parameters():
            if param.data is not None:
                param_norm = param.data.norm(2).item()
                total_norm += param_norm ** 2
        
        # 如果包括LoRA参数，也计算LoRA的参数范数
        if include_lora:
            for name, param in model.named_parameters():
                if 'lora' in name.lower() and param.data is not None:
                    param_norm = param.data.norm(2).item()
                    total_norm += param_norm ** 2
    else:
        # 普通模型
        for name, param in model.named_parameters():
            if param.data is not None:
                param_norm = param.data.norm(2).item()
                total_norm += param_norm ** 2
    
    total_norm = total_norm ** (1. / 2)
    return total_norm


def main(args):
    """
    Aletheia 2.0 主执行函数（完全自包含版本）
    """
    # ==================== 1. 环境与参数设置 ====================
    setup_seed(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Label usage mode: Human-AI Collaborative Labeling "
          f"(expert seed ratio={args.active_learning_ratio})")
    
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 数据集路径：如果通过参数指定则使用参数，否则使用默认路径
    if hasattr(args, 'data_dir') and args.data_dir:
        data_dir = args.data_dir
    else:
        data_dir = os.path.join(script_dir, 'data')
    
    knowledge_archive_dir = os.path.join(script_dir, 'knowledge_archive')
    log_dir = os.path.join(script_dir, 'log')
    
    performance_log = []
    
    # 创建知识档案室
    knowledge_archive = KnowledgeArchive(
        archive_path=os.path.join(knowledge_archive_dir, args.prefix),
        similarity_threshold=args.similarity_threshold
    )
    
    # 创建认知控制智能体
    control_agent = CognitiveControlAgent(
        llm_backend=args.llm_backend,
        api_key=args.llm_api_key if hasattr(args, 'llm_api_key') else None
    )
    
    log_filename = args.result_path
    print(f'Log file path: {log_filename}')
    
    # ==================== 2. 数据加载与预处理 ====================
    # 数据集路径：支持通过参数指定完整路径，或使用默认文件名
    if hasattr(args, 'train_path') and args.train_path:
        train_path = args.train_path
    else:
        train_path = os.path.join(data_dir, 'train.csv')
    
    if hasattr(args, 'eval_path') and args.eval_path:
        eval_path = args.eval_path
    else:
        eval_path = os.path.join(data_dir, 'eval.csv')
    
    if hasattr(args, 'update_path') and args.update_path:
        update_path = args.update_path
    else:
        update_path = os.path.join(data_dir, 'update.csv')
    
    # 校验文件是否存在
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data file not found: {train_path}")
    if not os.path.exists(eval_path):
        raise FileNotFoundError(f"Evaluation data file not found: {eval_path}")
    if not os.path.exists(update_path):
        raise FileNotFoundError(f"Update data file not found: {update_path}")
    
    # 加载数据：train用于初始训练，update用于在线流，eval用于评估
    x_train_raw, y_train_raw, x_eval_raw, y_eval_raw, x_update_raw, y_update_raw, feature_names = load_data_from_csv(
        train_path, eval_path, update_path
    )
    
    input_dim = x_train_raw.shape[1]
    print(f"Dataset loaded. Input dimension: {input_dim}, Feature count: {len(feature_names)}")
    
    # ==================== 3. LLM特征分组 ====================
    config_path = os.path.join(script_dir, 'feature_blocks_config.json')
    llm_config = load_llm_feature_groups(config_path, train_path, force_regenerate=args.regenerate_groups)
    
    feature_groups_dict, block_metadata = convert_llm_groups_to_dict(llm_config, feature_names)
    print(f"Feature groups created: {list(feature_groups_dict.keys())}")
    for block_name, indices in feature_groups_dict.items():
        print(f"  - {block_name}: {len(indices)} features")
    
    # ==================== 4. 数据归一化 ====================
    print("Applying MinMaxScaler...")
    scaler = MinMaxScaler()
    # 使用train数据拟合scaler，然后transform所有数据
    x_train_scaled = scaler.fit_transform(x_train_raw)
    x_eval_scaled = scaler.transform(x_eval_raw)
    x_update_scaled = scaler.transform(x_update_raw)
    
    x_train, y_train = torch.FloatTensor(x_train_scaled), torch.FloatTensor(y_train_raw)
    x_eval, y_eval = torch.FloatTensor(x_eval_scaled), torch.FloatTensor(y_eval_raw)
    x_update, y_update = torch.FloatTensor(x_update_scaled), torch.FloatTensor(y_update_raw)
    
    # ==================== 5. 数据集准备 ====================
    # train.csv: 用于初始训练（不参与在线流）
    # update.csv: 用于在线流处理
    # eval.csv: 用于评估
    
    # 准备评估数据加载器（用于初始和最终评估）
    eval_test_ds = TensorDataset(x_eval.to(device), y_eval.to(device))
    eval_test_loader = DataLoader(eval_test_ds, batch_size=args.bs, shuffle=False)
    
    update_test_ds = TensorDataset(x_update.to(device), y_update.to(device))
    update_test_loader = DataLoader(update_test_ds, batch_size=args.bs, shuffle=False)
    
    # 在线数据流：只使用update.csv
    online_x_stream = x_update.to(device)
    online_y_stream = y_update.to(device)
    
    print(f"Initial training data size (train.csv): {x_train.shape[0]}")
    print(f"Online stream data size (update.csv): {online_x_stream.shape[0]}")
    print(f"Evaluation data size (eval.csv): {x_eval.shape[0]}")
    
    # ==================== 6. 初始模型训练 ====================
    print("\n--- Phase 1: Initial Model Training ---")
    
    # 6.1 主IDS模型（Aletheia 2.0架构）
    model = AletheiaV2_IDS_Model(
        input_dim=input_dim,
        feature_groups=feature_groups_dict,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        redundancy_factor=args.redundancy_factor
    ).to(device)
    
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_ds = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True)
    
    # 初始训练前的权重检查
    print("\n--- Pre-initial-training Weight Check ---")
    initial_pre_weight_sum, initial_pre_param_count = compute_model_weight_sum(model, include_lora=False)
    initial_pre_weight_norm = compute_model_weight_norm(model, include_lora=False)
    print(f"Pre-training weight sum: {initial_pre_weight_sum:.6f}")
    print(f"Pre-training weight L2 norm: {initial_pre_weight_norm:.6f}")
    print(f"Total parameters: {initial_pre_param_count:,}")
    
    print(f"\n--- Initial Model Training ({args.epochs} epochs) ---")
    model.train()
    
    # 记录每个epoch的loss
    initial_epoch_losses = []
    
    for epoch in range(args.epochs):
        epoch_total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (data, labels) in enumerate(train_loader):
            inputs, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            _, _, classifications = model(inputs)
            loss = criterion(classifications.squeeze(), labels)
            loss.backward()
            optimizer.step()
            
            epoch_total_loss += loss.item()
            num_batches += 1
            
            # 打印每个batch的loss（每25%的batch打印一次）
            if (batch_idx + 1) % max(1, len(train_loader) // 4) == 0:
                print(f"  Epoch {epoch+1}/{args.epochs}, Batch {batch_idx+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.6f}")
        
        # 计算epoch平均loss
        avg_loss = epoch_total_loss / num_batches if num_batches > 0 else 0.0
        initial_epoch_losses.append({
            'epoch': epoch + 1,
            'loss': avg_loss
        })
        
        print(f"Epoch {epoch+1}/{args.epochs} - Avg Loss: {avg_loss:.6f}")
    
    print(f"\nMain IDS model (Aletheia 2.0) trained. {args.epochs} epochs completed.")
    
    # 初始训练后的权重检查
    print("\n--- Post-initial-training Weight Check ---")
    initial_post_weight_sum, initial_post_param_count = compute_model_weight_sum(model, include_lora=False)
    initial_post_weight_norm = compute_model_weight_norm(model, include_lora=False)
    print(f"Post-training weight sum: {initial_post_weight_sum:.6f}")
    print(f"Post-training weight L2 norm: {initial_post_weight_norm:.6f}")
    print(f"Total parameters: {initial_post_param_count:,}")
    
    initial_weight_change_sum = initial_post_weight_sum - initial_pre_weight_sum
    initial_weight_change_norm = initial_post_weight_norm - initial_pre_weight_norm
    initial_weight_change_percent = (initial_weight_change_sum / abs(initial_pre_weight_sum) * 100) if initial_pre_weight_sum != 0 else 0.0
    
    print(f"\n--- Initial Training Weight Change Analysis ---")
    print(f"Weight sum change: {initial_weight_change_sum:.6f} ({initial_weight_change_percent:+.4f}%)")
    print(f"Weight L2 norm change: {initial_weight_change_norm:.6f}")
    
    # 打印初始训练的loss历史
    if initial_epoch_losses:
        print(f"\n--- Initial Training Loss History ---")
        for loss_record in initial_epoch_losses:
            print(f"Epoch {loss_record['epoch']}: Loss={loss_record['loss']:.6f}")
    
    # 初始评估：同时评估 eval.csv 和 update.csv
    print("\n--- Evaluating Initial Model ---")
    model.eval()
    
    # 评估 eval.csv
    print("Evaluating on eval.csv...")
    initial_metrics_eval = evaluate_classifier(model, eval_test_loader, device)
    initial_metrics_eval['update_point'] = 'initial'
    initial_metrics_eval['drift_type'] = 'initial_train'
    initial_metrics_eval['dataset'] = 'eval'
    
    # 添加初始训练的权重变化和loss信息
    initial_metrics_eval['pre_weight_sum'] = initial_pre_weight_sum
    initial_metrics_eval['post_weight_sum'] = initial_post_weight_sum
    initial_metrics_eval['weight_change_sum'] = initial_weight_change_sum
    initial_metrics_eval['weight_change_percent'] = initial_weight_change_percent
    initial_metrics_eval['pre_weight_norm'] = initial_pre_weight_norm
    initial_metrics_eval['post_weight_norm'] = initial_post_weight_norm
    initial_metrics_eval['weight_change_norm'] = initial_weight_change_norm
    if initial_epoch_losses:
        initial_metrics_eval['training_loss_history'] = json.dumps(initial_epoch_losses)
        initial_metrics_eval['final_epoch_loss'] = initial_epoch_losses[-1]['loss'] if initial_epoch_losses else None
        initial_metrics_eval['initial_epoch_loss'] = initial_epoch_losses[0]['loss'] if initial_epoch_losses else None
    
    performance_log.append(initial_metrics_eval)
    
    # 评估 update.csv
    print("Evaluating on update.csv...")
    initial_metrics_update = evaluate_classifier(model, update_test_loader, device)
    initial_metrics_update['update_point'] = 'initial'
    initial_metrics_update['drift_type'] = 'initial_train'
    initial_metrics_update['dataset'] = 'update'
    
    # 添加初始训练的权重变化和loss信息
    initial_metrics_update['pre_weight_sum'] = initial_pre_weight_sum
    initial_metrics_update['post_weight_sum'] = initial_post_weight_sum
    initial_metrics_update['weight_change_sum'] = initial_weight_change_sum
    initial_metrics_update['weight_change_percent'] = initial_weight_change_percent
    initial_metrics_update['pre_weight_norm'] = initial_pre_weight_norm
    initial_metrics_update['post_weight_norm'] = initial_post_weight_norm
    initial_metrics_update['weight_change_norm'] = initial_weight_change_norm
    if initial_epoch_losses:
        initial_metrics_update['training_loss_history'] = json.dumps(initial_epoch_losses)
        initial_metrics_update['final_epoch_loss'] = initial_epoch_losses[-1]['loss'] if initial_epoch_losses else None
        initial_metrics_update['initial_epoch_loss'] = initial_epoch_losses[0]['loss'] if initial_epoch_losses else None
    
    performance_log.append(initial_metrics_update)
    
    save_performance_log(performance_log, log_filename)
    
    # ==================== 7. 建立基准梯度 ====================
    print("\n--- Establishing Baseline Gradients ---")
    model.eval()
    baseline_samples = x_train[:min(1000, len(x_train))].to(device)
    with torch.no_grad():
        _, _, baseline_predictions = model(baseline_samples)
        baseline_labels = (baseline_predictions.squeeze() > 0.5).float()
    
    # 建立baseline时计算每个样本的梯度
    baseline_grad_batch = diagnostic_path_gradient(model, baseline_samples, baseline_labels, device, per_sample=True)
    baseline_grad_mean = baseline_grad_batch.mean(dim=0)  # [feature_dim] - 用于单样本LC计算
    baseline_grad = baseline_grad_batch  # 保存完整梯度用于后续使用
    print(f"Baseline gradients established: {baseline_grad_batch.shape[0]} samples, mean gradient shape: {baseline_grad_mean.shape}")
    
    # ==================== 8. 在线持续学习循环（批次级别漂移检测） ====================
    print("\n" + "=" * 20 + " Phase 2: Online Continual Learning (Batch-Level Drift Detection) " + "=" * 20)
    # 记忆库初始化为空（在线学习过程中动态添加样本）
    memory_buffer_x = torch.empty(0, input_dim).to(device)
    memory_buffer_y = torch.empty(0).to(device)

    # 记忆库初始化为训练数据的一部分
    # memory_buffer_x = x_train.clone().to(device)
    # memory_buffer_y = y_train.clone().to(device)
    
    archive_samples = None
    archive_labels = None
    
    # Task 3: 初始化稳态样本缓冲区（用于存储高置信度稳态样本作为认知锚点）
    steady_buffer = SteadyBuffer(
        max_size=1000,
        lc_threshold=0.95,  # LC > 0.95 且 DUE < 0.02 的样本被认为是稳态样本
        due_threshold=0.02,
        device=device
    )
    print(f"SteadyBuffer initialized: max_size=1000, lc_threshold=0.95, due_threshold=0.02")
    
    # 初始化漂移批次统计计数器
    total_drift_batches = 0
    total_processed_samples = 0
    total_recurring_drifts = 0  # 统计重复漂移的数量
    total_steady_samples = 0  # 统计稳态样本数量
    
    # 人机协同标记统计
    collaborative_labeling_stats = {
        'expert_seed_count': 0,
        'llm_labeled_count': 0,
        'rejected_count': 0,
        'expert_verified_count': 0,
        'total_drift_samples': 0,
        'update_events': 0,
    }
    
    # 批次级别阈值（默认沿用args中的阈值；LC用新的batch阈值参数）
    batch_drift_entropy_threshold = args.entropy_threshold
    batch_drift_due_threshold = args.due_threshold
    batch_drift_lc_threshold = getattr(args, 'batch_drift_lc_threshold', 0.7)

    for i in range(0, online_x_stream.shape[0], args.sample_interval):
        batch_num = i // args.sample_interval + 1
        print(f"\n===== Processing Online Batch {batch_num} =====")

        # 8.1 获取新数据块
        new_data_x = online_x_stream[i:i + args.sample_interval].to(device)
        new_data_y = online_y_stream[i:i + args.sample_interval].to(device)
        if len(new_data_x) == 0:
            continue

        total_processed_samples += len(new_data_x)

        print(f"--- Batch-Level Drift Detection (batch size: {len(new_data_x)}) ---")
        model.eval()

        # 批次预测、不确定性（用于 batch mean）
        with torch.no_grad():
            _, _, predictions = model(new_data_x)
            probs = predictions.squeeze()
            entropy_each = compute_prediction_entropy(model, new_data_x, device)
            due_each = compute_due_uncertainty(model, new_data_x, device)

        batch_mean_entropy = entropy_each.mean().item() if isinstance(entropy_each, torch.Tensor) and entropy_each.numel() > 0 else float(entropy_each)
        batch_mean_due = due_each.mean().item() if isinstance(due_each, torch.Tensor) and due_each.numel() > 0 else float(due_each)

        # 梯度：仍然按样本算，但用于 batch mean grad（并用于把稳态样本入库）
        if args.use_ground_truth_labels:
            labels_for_gradient = new_data_y
        else:
            labels_for_gradient = (probs > 0.5).float()

        current_grad_per_sample = diagnostic_path_gradient(
            model, new_data_x, labels_for_gradient, device, per_sample=True
        )
        batch_mean_grad = current_grad_per_sample.mean(dim=0)
        batch_LC = compute_logical_consistency(
            batch_mean_grad.unsqueeze(0),
            baseline_grad_mean.unsqueeze(0)
        )

        print(f"  Batch metrics: MeanEntropy={batch_mean_entropy:.4f}, MeanDUE={batch_mean_due:.4f}, LC={batch_LC:.4f}")

        batch_drift = (batch_mean_entropy > batch_drift_entropy_threshold) or \
                      (batch_mean_due > batch_drift_due_threshold) or \
                      (batch_LC < batch_drift_lc_threshold)

        # Task 3: 稳态样本存储（仍然按样本筛选，但不做样本级漂移判别）
        if isinstance(due_each, torch.Tensor) and due_each.numel() == len(new_data_x):
            due_for_steady = due_each
        else:
            due_for_steady = torch.full((len(new_data_x),), float(batch_mean_due), device=device)

        for sample_idx in range(len(new_data_x)):
            sample_x = new_data_x[sample_idx:sample_idx+1]
            sample_grad = current_grad_per_sample[sample_idx]
            sample_due = due_for_steady[sample_idx].item()
            sample_LC = compute_logical_consistency(sample_grad.unsqueeze(0), baseline_grad_mean.unsqueeze(0))
            if (sample_LC > 0.95) and (sample_due < 0.02):
                with torch.no_grad():
                    _, _, steady_pred = model(sample_x)
                    steady_label = (steady_pred.squeeze() > 0.5).float()
                steady_buffer.add_sample(sample_x.squeeze(0), steady_label)
                total_steady_samples += 1

        if not batch_drift:
            print(f"  Batch {batch_num} is stable. Skip update.")
            continue

        total_drift_batches += 1
        print(f"  Batch {batch_num} DRIFT detected -> triggering update.")

        # 将整个 batch 直接作为一次 update 的 cluster_data
        cluster_id = f"batch_{batch_num}"
        cluster_data = {
            'samples': new_data_x,
            'labels': new_data_y,
            'gradients': current_grad_per_sample,
            'count': len(new_data_x)
        }

        total_recurring_ref = [total_recurring_drifts]

        # v3 不使用 DriftBuffer 聚类，但为了复用 process_cluster_update 的接口，传一个 None
        result = process_cluster_update(
            cluster_id=cluster_id,
            cluster_data=cluster_data,
            model=model,
            memory_buffer_x=memory_buffer_x,
            memory_buffer_y=memory_buffer_y,
            baseline_grad=baseline_grad,
            baseline_grad_mean=baseline_grad_mean,
            feature_groups_dict=feature_groups_dict,
            knowledge_archive=knowledge_archive,
            control_agent=control_agent,
            steady_buffer=steady_buffer,
            args=args,
            device=device,
            eval_test_loader=eval_test_loader,
            update_test_loader=update_test_loader,
            performance_log=performance_log,
            log_filename=log_filename,
            drift_buffer=None,
            batch_num=batch_num,
            collaborative_labeling_stats_ref=collaborative_labeling_stats,
            total_recurring_drifts_ref=total_recurring_ref
        )

        model = result['model']
        memory_buffer_x = result['memory_buffer_x']
        memory_buffer_y = result['memory_buffer_y']
        baseline_grad = result['baseline_grad']
        baseline_grad_mean = result['baseline_grad_mean']
        performance_log = result['performance_log']

        total_recurring_drifts = total_recurring_ref[0]
    
    # ==================== 8.6. 打印漂移检测统计信息 ====================
    print("\n" + "=" * 20 + " Drift Detection Statistics " + "=" * 20)
    total_update_samples = online_x_stream.shape[0]
    total_batches = (total_update_samples + args.sample_interval - 1) // args.sample_interval
    drift_batch_ratio = (total_drift_batches / total_batches * 100) if total_batches > 0 else 0.0
    
    print(f"Total samples in update dataset: {total_update_samples:,}")
    print(f"Total batches processed: {total_batches:,}")
    print(f"Total drift batches detected: {total_drift_batches:,}")
    print(f"Drift batch ratio: {drift_batch_ratio:.2f}% ({total_drift_batches:,}/{total_batches:,})")
    print(f"Total processed samples: {total_processed_samples:,}")
    print(f"Total recurring drifts detected: {total_recurring_drifts:,}")
    
    if collaborative_labeling_stats['update_events'] > 0:
        print(f"\n--- Human-AI Collaborative Labeling Statistics ---")
        print(f"Update events: {collaborative_labeling_stats['update_events']:,}")
        print(f"Expert seed samples: {collaborative_labeling_stats['expert_seed_count']:,}")
        print(f"LLM pseudo-labeled samples: {collaborative_labeling_stats['llm_labeled_count']:,}")
        print(f"Rejected → expert verified: {collaborative_labeling_stats['rejected_count']:,}")
        total_labeled = (
            collaborative_labeling_stats['expert_seed_count']
            + collaborative_labeling_stats['llm_labeled_count']
            + collaborative_labeling_stats['expert_verified_count']
        )
        if collaborative_labeling_stats['total_drift_samples'] > 0:
            llm_ratio = collaborative_labeling_stats['llm_labeled_count'] / collaborative_labeling_stats['total_drift_samples'] * 100
            reject_ratio = collaborative_labeling_stats['rejected_count'] / collaborative_labeling_stats['total_drift_samples'] * 100
            print(f"LLM labeling ratio: {llm_ratio:.2f}% | Rejection ratio: {reject_ratio:.2f}%")
        print(f"Total collaboratively labeled samples: {total_labeled:,}")

    if total_processed_samples != total_update_samples:
        print(f"  Note: Processed samples ({total_processed_samples:,}) != Total samples ({total_update_samples:,})")
        print(f"        This may be due to sample_interval ({args.sample_interval}) not dividing evenly.")
    
    # ==================== 9. 最终性能评估 ====================
    print("\n--- Final Evaluation on eval.csv and update.csv ---")
    model.eval()
    
    # 最终评估 eval.csv
    print(f"Final evaluation on eval.csv ({len(x_eval)} samples)...")
    final_metrics_eval = evaluate_classifier(model, eval_test_loader, device)
    final_metrics_eval['update_point'] = 'final'
    final_metrics_eval['drift_type'] = 'final'
    final_metrics_eval['dataset'] = 'eval'
    performance_log.append(final_metrics_eval)
    print("Final Performance Metrics (eval.csv):", final_metrics_eval)
    
    # 最终评估 update.csv
    print(f"Final evaluation on update.csv ({len(x_update)} samples)...")
    final_metrics_update = evaluate_classifier(model, update_test_loader, device)
    final_metrics_update['update_point'] = 'final'
    final_metrics_update['drift_type'] = 'final'
    final_metrics_update['dataset'] = 'update'
    performance_log.append(final_metrics_update)
    print("Final Performance Metrics (update.csv):", final_metrics_update)
    
    save_performance_log(performance_log, log_filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Aletheia 3.0 Framework for IDS (Batch-level drift detection)')
    
    # 数据相关参数
    parser.add_argument("--regenerate_groups", action='store_true', help="Force regenerate LLM feature groups")
    parser.add_argument("--data_dir", type=str, default='D:\PycharmProject\SSF-Strategic-Selection-and-Forgetting-main/aletheia_v2/data/traffic1_cross_ids_v2', 
                        help="Directory containing train.csv, eval.csv, update.csv (default: aletheia_v2/data/)")
    parser.add_argument("--train_path", type=str, default=None, 
                        help="Full path to training data CSV file (overrides --data_dir/train.csv)")
    parser.add_argument("--eval_path", type=str, default=None, 
                        help="Full path to evaluation data CSV file (overrides --data_dir/eval.csv)")
    parser.add_argument("--update_path", type=str, default=None, 
                        help="Full path to update data CSV file (overrides --data_dir/update.csv)")
    
    # 训练超参数
    parser.add_argument("--epochs", type=int, default=20, help="Initial training epochs")
    parser.add_argument("--epoch_1", type=int, default=20, help="Online LoRA retraining epochs")
    parser.add_argument("--percent", type=float, default=0.2, help="Initial training data percentage")
    parser.add_argument("--bs", type=int, default=1024, help="Batch size")
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate')
    
    # Aletheia 2.0 架构参数
    parser.add_argument("--embed_dim", type=int, default=64, help="Feature group embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Classifier hidden dimension")
    parser.add_argument("--redundancy_factor", type=float, default=2.0, help="Redundancy factor for residual blocks")
    
    # 检测参数
    parser.add_argument("--sample_interval", type=int, default=1024, help="Online learning batch size")
    parser.add_argument("--entropy_threshold", type=float, default=0.5, help="Entropy threshold for fast path")
    parser.add_argument("--due_threshold", type=float, default=0.1, help="DUE uncertainty threshold")
    parser.add_argument("--active_learning_ratio", type=float, default=0.1,
                        help="Expert seed ratio for human-AI collaborative labeling (fraction of drift cluster annotated by expert)")
    parser.add_argument("--use_ground_truth_labels", action='store_true',
                        help="Use ground truth labels for batch gradient computation during fast-path detection")
    
    # v3 批次级别漂移阈值
    parser.add_argument("--batch_drift_lc_threshold", type=float, default=0.7,
                        help="LC threshold for batch-level drift detection (lower => more sensitive)")

    # MemoryBuffer 参数
    parser.add_argument("--historical_samples_number", type=int, default=50, help="Number of historical samples to sample from KnowledgeArchive")
    parser.add_argument("--steady_samples_number", type=int, default=50, help="Number of steady samples to sample from SteadyBuffer")
    
    # LoRA参数
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.1)
    parser.add_argument('--lora_bias', type=str, default='none')
    
    # RAG参数
    parser.add_argument("--similarity_threshold", type=float, default=0.95, help="Similarity threshold for RAG")
    
    # LLM参数
    parser.add_argument("--llm_backend", type=str, default='mock',
                        help="LLM backend: mock, qwen-7b, qwen-32b, gpt-4o, deepseek-r1 (also supports openai, deepseek)")
    parser.add_argument("--llm_api_key", type=str, default=None, help="LLM API key")
    
    # 环境设置
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", type=str, default="0", help="CUDA device number")
    
    args = parser.parse_args()
    
    # 生成结果路径（相对于脚本目录）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    args.prefix = f'aletheia_v3_ite{args.epochs}_le{args.epoch_1}_per{args.percent}_' \
                  f'si{args.sample_interval}_ed{args.embed_dim}_hd{args.hidden_dim}_rf{args.redundancy_factor}_' \
                  f'hai{args.active_learning_ratio}'
    
    log_dir = os.path.join(script_dir, 'log')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    args.result_path = os.path.join(log_dir, f'{args.prefix}.csv')
    
    main(args)
