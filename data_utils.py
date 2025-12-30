"""
数据处理工具模块
用于处理CCL2025中文仇恨言论四元组抽取任务的数据
"""

import json
import re
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Optional
import jieba

# 导入预训练词汇表
from pretrained_vocab import build_pretrained_vocab, get_pretrained_chars


# 目标群体标签
TARGET_GROUPS = ['non-hate', 'Racism', 'Sexism', 'Region', 'LGBTQ', 'others']
# 是否仇恨标签
HATEFUL_LABELS = ['non-hate', 'hate']


def parse_output(output_str: str) -> List[Tuple[str, str, str, str]]:
    """
    解析输出字符串为四元组列表
    格式: Target | Argument | Targeted Group | Hateful [SEP] ... [END]
    """
    quads = []
    # 移除[END]并按[SEP]分割
    output_str = output_str.replace('[END]', '').strip()
    parts = output_str.split('[SEP]')
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        elements = [e.strip() for e in part.split('|')]
        if len(elements) >= 4:
            target = elements[0]
            argument = elements[1]
            group = elements[2]
            hateful = elements[3]
            quads.append((target, argument, group, hateful))
    
    return quads


def format_output(quads: List[Tuple[str, str, str, str]]) -> str:
    """
    将四元组列表格式化为输出字符串
    """
    if not quads:
        return "NULL | NULL | non-hate | non-hate [END]"
    
    parts = []
    for target, argument, group, hateful in quads:
        parts.append(f"{target} | {argument} | {group} | {hateful}")
    
    return " [SEP] ".join(parts) + " [END]"


class Vocabulary:
    """词汇表类，用于管理字符/词到索引的映射"""
    
    def __init__(self, min_freq: int = 1, use_pretrained: bool = True):
        self.min_freq = min_freq
        self.use_pretrained = use_pretrained
        
        if use_pretrained:
            # 使用预训练词汇表初始化
            self.char2idx, self.idx2char = build_pretrained_vocab()
            print(f"✅ 加载预训练词汇表，包含 {len(self.char2idx)} 个字符")
        else:
            self.char2idx = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3}
            self.idx2char = {0: '<PAD>', 1: '<UNK>', 2: '<BOS>', 3: '<EOS>'}
        
        self.char_freq = Counter()
        
    def build(self, texts: List[str], use_char: bool = True):
        """构建词汇表（在预训练基础上扩展）"""
        for text in texts:
            if use_char:
                tokens = list(text)
            else:
                tokens = list(jieba.cut(text))
            self.char_freq.update(tokens)
        
        # 添加训练数据中出现但预训练词汇表中没有的字符
        new_chars = 0
        for char, freq in self.char_freq.items():
            if freq >= self.min_freq and char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char
                new_chars += 1
        
        if new_chars > 0:
            print(f"📝 从训练数据中新增 {new_chars} 个字符，总词汇量: {len(self.char2idx)}")
    
    def encode(self, text: str, max_len: int = 128, use_char: bool = True) -> List[int]:
        """将文本编码为索引序列"""
        if use_char:
            tokens = list(text)
        else:
            tokens = list(jieba.cut(text))
        
        indices = [self.char2idx.get(t, self.char2idx['<UNK>']) for t in tokens]
        
        # 截断或填充
        if len(indices) > max_len:
            indices = indices[:max_len]
        else:
            indices = indices + [self.char2idx['<PAD>']] * (max_len - len(indices))
        
        return indices
    
    def decode(self, indices: List[int]) -> str:
        """将索引序列解码为文本"""
        chars = []
        for idx in indices:
            if idx == self.char2idx['<PAD>']:
                break
            if idx in self.idx2char:
                chars.append(self.idx2char[idx])
        return ''.join(chars)
    
    def __len__(self):
        return len(self.char2idx)
    
    def save(self, path: str):
        """保存词汇表"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'char2idx': self.char2idx,
                'idx2char': {str(k): v for k, v in self.idx2char.items()}
            }, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """加载词汇表"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        vocab = cls(use_pretrained=False)  # 加载时不使用预训练，直接用保存的
        vocab.char2idx = data['char2idx']
        vocab.idx2char = {int(k): v for k, v in data['idx2char'].items()}
        print(f"✅ 加载词汇表，包含 {len(vocab.char2idx)} 个字符")
        return vocab


class LabelEncoder:
    """标签编码器"""
    
    def __init__(self):
        # 目标群体标签（支持多标签，用逗号分隔的组合）
        self.group_labels = ['non-hate', 'Racism', 'Sexism', 'Region', 'LGBTQ', 'others']
        self.group2idx = {g: i for i, g in enumerate(self.group_labels)}
        self.idx2group = {i: g for i, g in enumerate(self.group_labels)}
        
        # 是否仇恨标签
        self.hateful_labels = ['non-hate', 'hate']
        self.hateful2idx = {h: i for i, h in enumerate(self.hateful_labels)}
        self.idx2hateful = {i: h for i, h in enumerate(self.hateful_labels)}
    
    def encode_group(self, group_str: str) -> List[int]:
        """将目标群体编码为多标签向量"""
        labels = np.zeros(len(self.group_labels), dtype=np.float32)
        groups = [g.strip() for g in group_str.split(',')]
        for g in groups:
            if g in self.group2idx:
                labels[self.group2idx[g]] = 1.0
        return labels.tolist()
    
    def decode_group(self, labels: np.ndarray, threshold: float = 0.5) -> str:
        """将多标签向量解码为目标群体字符串"""
        groups = []
        for i, v in enumerate(labels):
            if v > threshold:
                groups.append(self.idx2group[i])
        if not groups:
            return 'non-hate'
        return ', '.join(groups)
    
    def encode_hateful(self, hateful: str) -> int:
        """将是否仇恨编码为索引"""
        return self.hateful2idx.get(hateful, 0)
    
    def decode_hateful(self, idx: int) -> str:
        """将索引解码为是否仇恨标签"""
        return self.idx2hateful.get(idx, 'non-hate')


class HateSpeechDataset(Dataset):
    """仇恨言论数据集"""
    
    def __init__(
        self, 
        data_path: str, 
        vocab: Vocabulary,
        label_encoder: LabelEncoder,
        max_len: int = 128,
        max_span_len: int = 32,
        is_test: bool = False
    ):
        self.vocab = vocab
        self.label_encoder = label_encoder
        self.max_len = max_len
        self.max_span_len = max_span_len
        self.is_test = is_test
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # 处理数据
        self.samples = self._process_data()
    
    def _process_data(self):
        """处理数据，将每条样本展开为多个四元组样本"""
        samples = []
        
        for item in self.data:
            content = item['content']
            item_id = item['id']
            
            if self.is_test:
                # 测试集没有output
                samples.append({
                    'id': item_id,
                    'content': content,
                    'content_ids': self.vocab.encode(content, self.max_len),
                })
            else:
                # 训练集有output，解析四元组
                output = item['output']
                quads = parse_output(output)
                
                for target, argument, group, hateful in quads:
                    samples.append({
                        'id': item_id,
                        'content': content,
                        'content_ids': self.vocab.encode(content, self.max_len),
                        'target': target,
                        'target_ids': self.vocab.encode(target, self.max_span_len),
                        'argument': argument,
                        'argument_ids': self.vocab.encode(argument, self.max_span_len),
                        'group': group,
                        'group_labels': self.label_encoder.encode_group(group),
                        'hateful': hateful,
                        'hateful_label': self.label_encoder.encode_hateful(hateful),
                        'raw_output': output
                    })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        if self.is_test:
            return {
                'id': sample['id'],
                'content': sample['content'],
                'content_ids': torch.tensor(sample['content_ids'], dtype=torch.long),
            }
        
        return {
            'id': sample['id'],
            'content': sample['content'],
            'content_ids': torch.tensor(sample['content_ids'], dtype=torch.long),
            'target': sample['target'],
            'target_ids': torch.tensor(sample['target_ids'], dtype=torch.long),
            'argument': sample['argument'],
            'argument_ids': torch.tensor(sample['argument_ids'], dtype=torch.long),
            'group_labels': torch.tensor(sample['group_labels'], dtype=torch.float),
            'hateful_label': torch.tensor(sample['hateful_label'], dtype=torch.long),
        }


def create_vocab_and_encoder(train_path: str, min_freq: int = 1, use_pretrained: bool = True) -> Tuple[Vocabulary, LabelEncoder]:
    """创建词汇表和标签编码器"""
    with open(train_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    
    # 收集所有文本
    texts = []
    for item in train_data:
        texts.append(item['content'])
        if 'output' in item:
            quads = parse_output(item['output'])
            for target, argument, _, _ in quads:
                texts.append(target)
                texts.append(argument)
    
    # 构建词汇表（默认启用预训练字符集）
    vocab = Vocabulary(min_freq=min_freq, use_pretrained=use_pretrained)
    vocab.build(texts)
    
    # 创建标签编码器
    label_encoder = LabelEncoder()
    
    return vocab, label_encoder


def get_data_loaders(
    train_path: str,
    test_path: str,
    vocab: Vocabulary,
    label_encoder: LabelEncoder,
    batch_size: int = 32,
    max_len: int = 128,
    val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """创建数据加载器"""
    
    # 训练数据集
    full_train_dataset = HateSpeechDataset(
        train_path, vocab, label_encoder, max_len, is_test=False
    )
    
    # 划分训练集和验证集
    n_val = int(len(full_train_dataset) * val_split)
    n_train = len(full_train_dataset) - n_val
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train_dataset, [n_train, n_val]
    )
    
    # 测试数据集
    test_dataset = HateSpeechDataset(
        test_path, vocab, label_encoder, max_len, is_test=True
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=0
    )
    
    return train_loader, val_loader, test_loader


# 为端到端生成准备的数据集
class Seq2SeqDataset(Dataset):
    """序列到序列数据集，用于端到端生成"""
    
    def __init__(
        self, 
        data_path: str, 
        vocab: Vocabulary,
        max_input_len: int = 128,
        max_output_len: int = 128,
        is_test: bool = False
    ):
        self.vocab = vocab
        self.max_input_len = max_input_len
        self.max_output_len = max_output_len
        self.is_test = is_test
        
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        content = item['content']
        
        input_ids = self.vocab.encode(content, self.max_input_len)
        
        if self.is_test:
            return {
                'id': item['id'],
                'content': content,
                'input_ids': torch.tensor(input_ids, dtype=torch.long),
            }
        
        output = item['output']
        output_ids = self.vocab.encode(output, self.max_output_len)
        
        return {
            'id': item['id'],
            'content': content,
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'output': output,
            'output_ids': torch.tensor(output_ids, dtype=torch.long),
        }


if __name__ == '__main__':
    # 测试数据处理
    train_path = 'data/train.json'
    test_path = 'data/test1.json'
    
    # 创建词汇表
    vocab, label_encoder = create_vocab_and_encoder(train_path)
    print(f"词汇表大小: {len(vocab)}")
    print(f"目标群体标签: {label_encoder.group_labels}")
    print(f"是否仇恨标签: {label_encoder.hateful_labels}")
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = get_data_loaders(
        train_path, test_path, vocab, label_encoder, batch_size=4
    )
    
    print(f"\n训练集样本数: {len(train_loader.dataset)}")
    print(f"验证集样本数: {len(val_loader.dataset)}")
    print(f"测试集样本数: {len(test_loader.dataset)}")
    
    # 查看一个样本
    batch = next(iter(train_loader))
    print(f"\n批次内容ID形状: {batch['content_ids'].shape}")
    print(f"批次目标ID形状: {batch['target_ids'].shape}")
    print(f"批次群体标签形状: {batch['group_labels'].shape}")
