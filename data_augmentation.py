#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据增强脚本：用于扩大CCL2025中文仇恨言论检测数据集

数据增强策略：
1. 同义词替换 - 替换句子中的部分词语为同义词
2. 随机插入 - 在句子中随机位置插入词语
3. 随机交换 - 随机交换句子中两个词的位置
4. 随机删除 - 随机删除句子中的某些词
5. 回译增强 - 使用不同的表达方式改写句子
"""

import json
import random
import re
from copy import deepcopy
from typing import List, Dict, Tuple
import os

# 同义词词典 - 用于替换
SYNONYM_DICT = {
    # 程度副词
    "很": ["非常", "十分", "特别", "相当", "极其"],
    "非常": ["很", "十分", "特别", "相当", "极其"],
    "真": ["确实", "实在", "着实", "的确"],
    "太": ["过于", "实在太", "真的太"],
    
    # 动词
    "讨厌": ["厌恶", "不喜欢", "反感", "看不惯"],
    "喜欢": ["欣赏", "中意", "偏爱"],
    "觉得": ["认为", "感觉", "以为", "觉着"],
    "认为": ["觉得", "以为", "感觉"],
    "说": ["讲", "表示", "称"],
    "看": ["瞧", "瞅", "望"],
    
    # 形容词
    "好": ["棒", "不错", "优秀"],
    "坏": ["差", "糟糕", "恶劣"],
    "蠢": ["笨", "愚蠢", "傻"],
    "聪明": ["机智", "精明", "睿智"],
    "可怕": ["恐怖", "吓人", "骇人"],
    
    # 代词
    "他们": ["他们这些人", "这帮人", "那些人"],
    "这些": ["这帮", "这群"],
    "那些": ["那帮", "那群"],
    
    # 否定词
    "不": ["并不", "不会", "没有"],
    "没有": ["没", "未曾", "从未"],
    
    # 连接词
    "但是": ["然而", "可是", "不过"],
    "所以": ["因此", "于是", "故而"],
    "因为": ["由于", "因", "鉴于"],
    
    # 语气词
    "吧": ["呗", "啊", "呢"],
    "啊": ["呀", "哇"],
}

# 可插入的语气词和副词
INSERTABLE_WORDS = [
    "真的", "确实", "居然", "竟然", "简直", "实在",
    "其实", "明明", "分明", "就是", "根本", "完全"
]

# 可替换的标点符号
PUNCTUATION_VARIANTS = {
    "，": ["，", "、", " "],
    "。": ["。", "！", "..."],
    "！": ["！", "。", "!!"],
    "？": ["？", "?", "??"],
}


def load_data(filepath: str) -> List[Dict]:
    """加载JSON数据"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_data(data: List[Dict], filepath: str):
    """保存JSON数据"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def synonym_replacement(text: str, n: int = 1) -> str:
    """同义词替换"""
    words = list(text)
    new_text = text
    
    for word, synonyms in SYNONYM_DICT.items():
        if word in new_text and random.random() < 0.5:
            synonym = random.choice(synonyms)
            new_text = new_text.replace(word, synonym, 1)
            n -= 1
            if n <= 0:
                break
    
    return new_text


def random_insertion(text: str, n: int = 1) -> str:
    """随机插入语气词"""
    words = list(text)
    for _ in range(n):
        if len(words) > 2:
            insert_pos = random.randint(1, len(words) - 1)
            insert_word = random.choice(INSERTABLE_WORDS)
            # 避免连续插入
            if insert_pos > 0 and words[insert_pos-1] not in INSERTABLE_WORDS:
                words.insert(insert_pos, insert_word)
                break
    return ''.join(words)


def random_swap(text: str) -> str:
    """随机交换字符位置（小范围）"""
    chars = list(text)
    if len(chars) < 4:
        return text
    
    # 只在小范围内交换，避免破坏语义
    for _ in range(1):
        idx = random.randint(1, len(chars) - 3)
        # 避免交换标点符号
        if chars[idx] not in '，。！？、；：""''（）【】' and chars[idx+1] not in '，。！？、；：""''（）【】':
            chars[idx], chars[idx+1] = chars[idx+1], chars[idx]
            break
    
    return ''.join(chars)


def punctuation_variation(text: str) -> str:
    """标点符号变化"""
    new_text = text
    for punct, variants in PUNCTUATION_VARIANTS.items():
        if punct in new_text and random.random() < 0.3:
            new_text = new_text.replace(punct, random.choice(variants), 1)
    return new_text


def add_noise(text: str) -> str:
    """添加轻微噪声（重复字符等）"""
    chars = list(text)
    if len(chars) < 3:
        return text
    
    # 有小概率重复某个字符（模拟打字习惯）
    if random.random() < 0.2:
        idx = random.randint(0, len(chars) - 1)
        if chars[idx] not in '，。！？、；：""''（）【】 \n':
            chars.insert(idx, chars[idx])
    
    return ''.join(chars)


def update_output_with_augmented_content(original_content: str, augmented_content: str, output: str) -> str:
    """更新output中的Target和Argument以匹配增强后的content"""
    # 对于简单的增强（如同义词替换），output可能需要相应更新
    # 这里我们保持output不变，因为大多数增强是小幅度的
    return output


def augment_sample(sample: Dict, aug_type: str = "synonym") -> Dict:
    """对单个样本进行数据增强"""
    new_sample = deepcopy(sample)
    content = sample['content']
    
    if aug_type == "synonym":
        new_content = synonym_replacement(content, n=2)
    elif aug_type == "insert":
        new_content = random_insertion(content, n=1)
    elif aug_type == "punctuation":
        new_content = punctuation_variation(content)
    elif aug_type == "noise":
        new_content = add_noise(content)
    elif aug_type == "combined":
        # 组合多种增强方式
        new_content = content
        if random.random() < 0.5:
            new_content = synonym_replacement(new_content, n=1)
        if random.random() < 0.3:
            new_content = punctuation_variation(new_content)
    else:
        new_content = content
    
    # 确保增强后的内容与原内容不同
    if new_content == content:
        new_content = synonym_replacement(content, n=1)
    
    new_sample['content'] = new_content
    return new_sample


def create_paraphrase_templates() -> List[Dict]:
    """创建改写模板"""
    templates = [
        # 仇恨言论模板 - Racism
        {
            "template": "{target}真是{negative_adj}，{opinion}",
            "category": "Racism",
            "targets": ["老黑", "黑人", "非裔"],
            "negative_adjs": ["讨厌", "烦人", "恶心"],
            "opinions": ["素质太差了", "到处惹事", "不懂规矩"]
        },
        # 仇恨言论模板 - Sexism
        {
            "template": "{target}{opinion}",
            "category": "Sexism",
            "targets": ["女的", "男的", "女权", "直男"],
            "opinions": ["就是这样", "都一个德行", "没救了"]
        },
        # 仇恨言论模板 - Region
        {
            "template": "{target}人{opinion}",
            "category": "Region",
            "targets": ["河南", "东北", "上海", "广东"],
            "opinions": ["素质差", "爱占便宜", "太精了"]
        },
        # 仇恨言论模板 - LGBTQ
        {
            "template": "{target}{opinion}",
            "category": "LGBTQ",
            "targets": ["同性恋", "gay", "基佬", "les"],
            "opinions": ["不正常", "有病", "变态"]
        },
        # 非仇恨言论模板
        {
            "template": "{subject}{verb}{object}",
            "category": "non-hate",
            "subjects": ["这个", "那个", "我们", "他们"],
            "verbs": ["看到", "发现", "注意到"],
            "objects": ["问题了", "情况", "现象"]
        }
    ]
    return templates


def balance_dataset(data: List[Dict]) -> List[Dict]:
    """平衡数据集中的仇恨/非仇恨比例"""
    hate_samples = []
    non_hate_samples = []
    
    for sample in data:
        output = sample['output']
        if 'non-hate' in output and 'hate' not in output.replace('non-hate', ''):
            non_hate_samples.append(sample)
        else:
            hate_samples.append(sample)
    
    print(f"原始数据 - 仇恨: {len(hate_samples)}, 非仇恨: {len(non_hate_samples)}")
    
    return hate_samples, non_hate_samples


def augment_dataset(input_path: str, output_path: str, target_size: int = 8000):
    """
    扩大数据集
    
    Args:
        input_path: 输入数据路径
        output_path: 输出数据路径  
        target_size: 目标数据集大小
    """
    print("加载原始数据...")
    original_data = load_data(input_path)
    print(f"原始数据量: {len(original_data)}")
    
    # 分析原始数据
    hate_samples, non_hate_samples = balance_dataset(original_data)
    
    augmented_data = list(original_data)  # 保留原始数据
    
    # 计算需要增强的数量
    needed = target_size - len(original_data)
    print(f"需要增强的数量: {needed}")
    
    if needed <= 0:
        print("数据量已经足够，无需增强")
        return
    
    # 增强策略：根据README中的比例分配
    # 目标: 仇恨4935, 非仇恨3065 => 比例约 1.61:1
    target_hate = 4935
    target_non_hate = 3065
    
    current_hate = len(hate_samples)
    current_non_hate = len(non_hate_samples)
    
    need_hate = target_hate - current_hate
    need_non_hate = target_non_hate - current_non_hate
    
    print(f"需要增加仇恨样本: {need_hate}")
    print(f"需要增加非仇恨样本: {need_non_hate}")
    
    # 增强仇恨样本
    aug_types = ["synonym", "punctuation", "combined", "noise"]
    new_id = max(s['id'] for s in original_data) + 1
    
    print("\n开始增强仇恨样本...")
    hate_augmented = 0
    while hate_augmented < need_hate and hate_augmented < need_hate * 2:  # 防止死循环
        for sample in hate_samples:
            if hate_augmented >= need_hate:
                break
            
            aug_type = random.choice(aug_types)
            new_sample = augment_sample(sample, aug_type)
            
            # 确保增强后的内容不重复
            if new_sample['content'] != sample['content']:
                new_sample['id'] = new_id
                new_id += 1
                augmented_data.append(new_sample)
                hate_augmented += 1
                
                if hate_augmented % 500 == 0:
                    print(f"  已增强仇恨样本: {hate_augmented}")
    
    print(f"完成仇恨样本增强: {hate_augmented}")
    
    # 增强非仇恨样本
    print("\n开始增强非仇恨样本...")
    non_hate_augmented = 0
    while non_hate_augmented < need_non_hate and non_hate_augmented < need_non_hate * 2:
        for sample in non_hate_samples:
            if non_hate_augmented >= need_non_hate:
                break
            
            aug_type = random.choice(aug_types)
            new_sample = augment_sample(sample, aug_type)
            
            if new_sample['content'] != sample['content']:
                new_sample['id'] = new_id
                new_id += 1
                augmented_data.append(new_sample)
                non_hate_augmented += 1
                
                if non_hate_augmented % 500 == 0:
                    print(f"  已增强非仇恨样本: {non_hate_augmented}")
    
    print(f"完成非仇恨样本增强: {non_hate_augmented}")
    
    # 打乱数据
    random.shuffle(augmented_data)
    
    # 保存数据
    print(f"\n保存增强后的数据到: {output_path}")
    save_data(augmented_data, output_path)
    
    # 统计最终数据
    final_hate = 0
    final_non_hate = 0
    for sample in augmented_data:
        output = sample['output']
        if 'non-hate' in output and 'hate' not in output.replace('non-hate', ''):
            final_non_hate += 1
        else:
            final_hate += 1
    
    print(f"\n=== 数据增强完成 ===")
    print(f"最终数据量: {len(augmented_data)}")
    print(f"仇恨样本: {final_hate}")
    print(f"非仇恨样本: {final_non_hate}")
    print(f"仇恨/非仇恨比例: {final_hate/final_non_hate:.2f}")


def main():
    """主函数"""
    # 设置随机种子以确保可复现
    random.seed(42)
    
    # 路径设置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, "data", "train.json")
    output_path = os.path.join(script_dir, "data", "train_augmented.json")
    
    # 执行数据增强
    augment_dataset(input_path, output_path, target_size=8000)
    
    print("\n数据增强完成！")
    print(f"增强后的数据保存在: {output_path}")


if __name__ == "__main__":
    main()
