#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   feature_grouping.py
@Contact :   hanxueying@iie.ac.cn
@License :   (C)Copyright 2017-2018, Liugroup-NLPR-CASIA

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
2026/1/8 21:08   xueying      1.0        使用LLM给特征分组
'''

import sys
import io
import pandas as pd
import json
import os
from openai import OpenAI

# 只在需要时设置编码，避免在导入时干扰异常处理
# 如果遇到编码问题，可以在函数内部处理

# 告诉系统，这些地址绝对不要走 VPN 隧道
os.environ['NO_PROXY'] = 'api.deepseek.com,127.0.0.1,localhost'


# 1. API Client Configuration
client = OpenAI(
    api_key='xxx',
    base_url="https://api.deepseek.com"
)


def get_feature_grouping(csv_path):
    # 2. Extract and Filter Feature Names
    try:
        # Read only the header to save memory
        df_sample = pd.read_csv(csv_path, nrows=0)
        all_columns = df_sample.columns.tolist()
    except Exception as e:
        return f"Error reading CSV: {e}"

    # Filter out non-feature columns (leakage, timestamps, IDs)
    exclude_keywords = ['label', 'sub_label', 'id', 'expiration_id',
                        'src_ip', 'src_mac', 'src_oui', 'src_port',
                        'dst_ip', 'dst_mac', 'dst_oui', 'dst_port',
                        'protocol', 'ip_version', 'vlan_id', 'tunnel_id',
                        'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
                        'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
                        'dst2src_first_seen_ms', 'dst2src_last_seen_ms', 'splt_direction', 'splt_ps', 'splt_piat_ms',
                        'application_name', 'application_category_name', 'application_is_guessed',
                        'application_confidence', 'requested_server_name', 'client_fingerprint', 'server_fingerprint',
                        'user_agent', 'content_type', 'readable_start_time', 'readable_end_time']

    features = [
        col for col in all_columns
        if not any(key.lower() in col.lower() for key in exclude_keywords)
    ]

    # 3. Refined English Prompt for Aletheia 2.0
    prompt = f"""
As an expert in Deep Learning Architecture and Network Security, your task is to logically partition the following NIDS feature set into 4-7 semantic "Blocks". 
This partitioning will serve as the physical foundation for a Block-wise LoRA dynamic fine-tuning architecture.

[Input Feature List]:
{features}

[Grouping Principles]:
1. High Intra-block Cohesion: Group features that share similar physical meanings (e.g., flow volume, protocol states, temporal statistics).
2. Adversarial Robustness: Separate "Statistical Features" (easy to spoof) from "Protocol Invariants" (hard to spoof).
3. Functional Independence: Ensure that each block represents a distinct dimension of network behavior.

[Output Requirement]:
Return a valid JSON object strictly following this structure:
{{
  "feature_blocks": [
    {{
      "block_name": "String (e.g., Traffic_Volume_Block)",
      "features": ["feature_a", "feature_b"],
      "semantic_logic": "Brief explanation of the group's role in threat detection",
      "drift_sensitivity": "High/Medium/Low (Expected frequency of drift during evasion attacks)",
      "initial_rank_priority": "High/Medium/Low (Suggested parameter capacity for this block)"
    }}
  ]
}}

Provide ONLY the raw JSON string. Do not include markdown formatting or conversational filler.
"""

    print(prompt)

    # 4. LLM Call
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system",
                 "content": "You are a specialized AI that outputs structured technical configurations in JSON format."},
                {"role": "user", "content": prompt},
            ],
            stream=False,
            # If the model supports JSON mode, ensure it's enabled:
            response_format={'type': 'json_object'}
        )

        result_content = response.choices[0].message.content
        return json.loads(result_content)
    except Exception as e:
        return f"LLM Integration Error: {e}"


# --- Execution ---
if __name__ == "__main__":
    # 强制重定向标准输出，使用 utf-8 编码，防止 GBK 报错
    # 只在直接运行脚本时执行，避免导入时干扰异常处理
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    
    # 使用相对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(script_dir, "data", "train.csv")

    if os.path.exists(csv_file):
        print(f"Analyzing features from {csv_file}...")
        config = get_feature_grouping(csv_file)

        # Display the result
        print(json.dumps(config, indent=4))

        # Save for Aletheia 2.0 Control Plane
        config_path = os.path.join(script_dir, "feature_blocks_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
        print(f"\nSuccess: 'feature_blocks_config.json' has been generated at {config_path}.")
    else:
        print(f"File not found: {csv_file}")