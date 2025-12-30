"""
半监督学习模块
实现Self-Training + Pseudo Labeling方法
利用无标签数据提升模型性能
"""

import os
import json
import copy
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from tqdm import tqdm
from typing import List, Dict, Optional, Tuple
import numpy as np

from data_utils import Vocabulary, Seq2SeqDataset, parse_output
from model import Seq2SeqMLPModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class UnlabeledDataset(Dataset):
    """无标签数据集"""
    
    def __init__(self, data_path: str, vocab: Vocabulary, max_len: int = 256):
        self.vocab = vocab
        self.max_len = max_len
        self.data = []
        
        with open(data_path, 'r', encoding='utf-8-sig') as f:  # utf-8-sig 自动处理BOM
            content = f.read().strip()
        
        # 跳过空文件
        if not content:
            logger.warning(f"文件为空: {data_path}")
            return
        
        try:
            # 尝试解析为JSON数组
            if content.startswith('['):
                items = json.loads(content)
                for item in items:
                    self.data.append({
                        'id': item.get('id', len(self.data)),
                        'content': item['content']
                    })
            else:
                # JSON Lines格式 (每行一个JSON对象)
                for line_num, line in enumerate(content.split('\n'), 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        self.data.append({
                            'id': item.get('id', len(self.data)),
                            'content': item['content']
                        })
                    except json.JSONDecodeError as e:
                        logger.warning(f"第{line_num}行解析失败: {e}")
                        continue
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败: {e}")
            logger.error(f"文件开头内容: {content[:100]!r}")
            raise
        
        logger.info(f"加载无标签数据: {len(self.data)} 条")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        content = item['content']
        
        # 编码
        input_ids = self.vocab.encode(content, max_len=self.max_len)
        
        return {
            'id': item['id'],
            'content': content,
            'input_ids': torch.tensor(input_ids, dtype=torch.long)
        }


class PseudoLabelDataset(Dataset):
    """伪标签数据集"""
    
    def __init__(self, pseudo_labels: List[Dict], vocab: Vocabulary, 
                 max_input_len: int = 256, max_output_len: int = 128):
        self.vocab = vocab
        self.max_input_len = max_input_len
        self.max_output_len = max_output_len
        self.data = pseudo_labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        input_ids = self.vocab.encode(item['content'], max_len=self.max_input_len)
        output_ids = self.vocab.encode(item['output'], max_len=self.max_output_len)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'output_ids': torch.tensor(output_ids, dtype=torch.long),
            'confidence': item.get('confidence', 1.0)
        }


class SemiSupervisedTrainer:
    """
    半监督学习训练器
    
    实现方法:
    1. Self-Training: 用当前模型对无标签数据生成伪标签
    2. Confidence Filtering: 只保留高置信度的伪标签
    3. Curriculum Learning: 逐步降低置信度阈值
    4. Consistency Regularization: 对数据增强后的样本保持一致性
    """
    
    def __init__(
        self,
        model: nn.Module,
        vocab: Vocabulary,
        labeled_loader: DataLoader,
        unlabeled_dataset: UnlabeledDataset,
        device: str = 'cuda',
        confidence_threshold: float = 0.7,
        pseudo_label_ratio: float = 0.5,  # 伪标签数据占比
        temperature: float = 0.8,  # 生成温度
    ):
        self.model = model.to(device)
        self.vocab = vocab
        self.labeled_loader = labeled_loader
        self.unlabeled_dataset = unlabeled_dataset
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.pseudo_label_ratio = pseudo_label_ratio
        self.temperature = temperature
        
        self.teacher_model = None  # 用于Mean Teacher方法
        
    def compute_sequence_confidence(
        self, 
        logits: torch.Tensor, 
        generated_ids: torch.Tensor,
        method: str = 'min_prob'
    ) -> torch.Tensor:
        """
        计算生成序列的置信度
        
        Args:
            logits: (batch, seq_len, vocab_size)
            generated_ids: (batch, seq_len)
            method: 计算方法
                - 'min_prob': 最小token概率
                - 'avg_prob': 平均token概率  
                - 'entropy': 熵 (越低越confident)
        """
        probs = F.softmax(logits, dim=-1)
        batch_size, seq_len, _ = probs.shape
        
        # 收集生成token的概率
        token_probs = probs.gather(2, generated_ids.unsqueeze(-1)).squeeze(-1)
        
        # 创建mask (忽略padding和特殊token)
        pad_idx = self.vocab.char2idx.get('<PAD>', 0)
        eos_idx = self.vocab.char2idx.get('<EOS>', 3)
        mask = (generated_ids != pad_idx).float()
        
        if method == 'min_prob':
            # 最小概率作为置信度 (最不确定的token)
            token_probs = token_probs.masked_fill(mask == 0, 1.0)
            confidence = token_probs.min(dim=1).values
            
        elif method == 'avg_prob':
            # 平均概率
            confidence = (token_probs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            
        elif method == 'entropy':
            # 熵 (转换为置信度: 1 - normalized_entropy)
            entropy = -(probs * (probs + 1e-10).log()).sum(dim=-1)
            max_entropy = np.log(probs.shape[-1])
            normalized_entropy = entropy / max_entropy
            avg_entropy = (normalized_entropy * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            confidence = 1 - avg_entropy
        
        return confidence
    
    @torch.no_grad()
    def generate_pseudo_labels(
        self,
        batch_size: int = 16,
        max_length: int = 128,
    ) -> List[Dict]:
        """为无标签数据生成伪标签"""
        self.model.eval()
        
        unlabeled_loader = DataLoader(
            self.unlabeled_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=0
        )
        
        pseudo_labels = []
        
        for batch in tqdm(unlabeled_loader, desc="生成伪标签"):
            input_ids = batch['input_ids'].to(self.device)
            contents = batch['content']
            ids = batch['id']
            
            # 生成序列
            generated = self.model.generate(
                input_ids,
                max_length=max_length,
                temperature=self.temperature,
                do_sample=False,  # 使用greedy decoding获得最可能的输出
            )
            
            # 计算置信度
            attention_mask = (input_ids != self.vocab.char2idx.get('<PAD>', 0)).float()
            encoder_output, _ = self.model.encoder(input_ids, attention_mask)
            src_padding_mask = (attention_mask == 0)
            
            # 获取完整logits用于计算置信度
            logits = self.model.decoder(generated[:, :-1], encoder_output, src_padding_mask)
            confidence = self.compute_sequence_confidence(logits, generated[:, 1:], method='avg_prob')
            
            # 解码并过滤
            for i in range(len(contents)):
                output_text = self.vocab.decode(generated[i].cpu().tolist())
                conf = confidence[i].item()
                
                # 验证输出格式是否有效
                if self._is_valid_output(output_text) and conf >= self.confidence_threshold:
                    pseudo_labels.append({
                        'id': ids[i].item() if torch.is_tensor(ids[i]) else ids[i],
                        'content': contents[i],
                        'output': output_text,
                        'confidence': conf
                    })
        
        logger.info(f"生成伪标签: {len(pseudo_labels)}/{len(self.unlabeled_dataset)} "
                   f"(阈值: {self.confidence_threshold:.2f})")
        
        return pseudo_labels
    
    def _is_valid_output(self, output: str) -> bool:
        """检查输出格式是否有效"""
        # 移除特殊标记 (兼容两种格式)
        for token in ['[BOS]', '[END]', '[PAD]', '<BOS>', '<EOS>', '<PAD>', '<UNK>']:
            output = output.replace(token, '')
        output = output.strip()
        
        if not output:
            return False
        
        # 检查是否包含必要的分隔符
        if '[SEP]' not in output and '|' not in output:
            return False
        
        # 检查是否包含有效的Group标签
        valid_groups = ['地域', '性别', '种族', '性倾向/LGBTQ', '残障', '其他']
        has_valid_group = any(g in output for g in valid_groups)
        
        return has_valid_group
    
    def train_with_pseudo_labels(
        self,
        pseudo_labels: List[Dict],
        num_epochs: int = 5,
        lr: float = 1e-4,
        batch_size: int = 32,
        labeled_weight: float = 1.0,
        pseudo_weight: float = 0.5,
    ):
        """使用伪标签数据训练"""
        self.model.train()
        
        # 创建伪标签数据集
        pseudo_dataset = PseudoLabelDataset(
            pseudo_labels, 
            self.vocab,
            max_input_len=256,
            max_output_len=128
        )
        
        pseudo_loader = DataLoader(
            pseudo_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        
        logger.info(f"开始半监督训练: 有标签={len(self.labeled_loader.dataset)}, "
                   f"伪标签={len(pseudo_dataset)}")
        
        for epoch in range(1, num_epochs + 1):
            total_loss = 0
            num_batches = 0
            
            # 交替训练有标签和伪标签数据
            labeled_iter = iter(self.labeled_loader)
            pseudo_iter = iter(pseudo_loader)
            
            pbar = tqdm(range(max(len(self.labeled_loader), len(pseudo_loader))), 
                       desc=f"Epoch {epoch}")
            
            for _ in pbar:
                # 有标签数据
                try:
                    labeled_batch = next(labeled_iter)
                except StopIteration:
                    labeled_iter = iter(self.labeled_loader)
                    labeled_batch = next(labeled_iter)
                
                input_ids = labeled_batch['input_ids'].to(self.device)
                output_ids = labeled_batch['output_ids'].to(self.device)
                
                decoder_input = output_ids[:, :-1]
                labels = output_ids[:, 1:]
                
                outputs = self.model(input_ids, decoder_input, labels)
                labeled_loss = outputs['loss'] * labeled_weight
                
                # 伪标签数据
                try:
                    pseudo_batch = next(pseudo_iter)
                except StopIteration:
                    pseudo_iter = iter(pseudo_loader)
                    pseudo_batch = next(pseudo_iter)
                
                p_input_ids = pseudo_batch['input_ids'].to(self.device)
                p_output_ids = pseudo_batch['output_ids'].to(self.device)
                p_confidence = pseudo_batch['confidence'].to(self.device)
                
                p_decoder_input = p_output_ids[:, :-1]
                p_labels = p_output_ids[:, 1:]
                
                p_outputs = self.model(p_input_ids, p_decoder_input, p_labels)
                # 按置信度加权
                pseudo_loss = p_outputs['loss'] * pseudo_weight * p_confidence.mean()
                
                # 总损失
                loss = labeled_loss + pseudo_loss
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'labeled': f'{labeled_loss.item():.4f}',
                    'pseudo': f'{pseudo_loss.item():.4f}'
                })
            
            avg_loss = total_loss / num_batches
            logger.info(f"Epoch {epoch} - Avg Loss: {avg_loss:.4f}")
        
        return self.model
    
    def iterative_self_training(
        self,
        num_iterations: int = 3,
        epochs_per_iter: int = 5,
        initial_threshold: float = 0.8,
        final_threshold: float = 0.5,
        save_dir: str = 'checkpoints',
    ):
        """
        迭代式自训练 (Curriculum Self-Training)
        
        逐步降低置信度阈值，让模型逐渐接受更多伪标签数据
        """
        os.makedirs(save_dir, exist_ok=True)
        
        thresholds = np.linspace(initial_threshold, final_threshold, num_iterations)
        
        for i, threshold in enumerate(thresholds):
            logger.info(f"\n{'='*50}")
            logger.info(f"自训练迭代 {i+1}/{num_iterations} - 置信度阈值: {threshold:.2f}")
            logger.info(f"{'='*50}")
            
            self.confidence_threshold = threshold
            
            # 生成伪标签
            pseudo_labels = self.generate_pseudo_labels()
            
            if len(pseudo_labels) < 10:
                logger.warning(f"伪标签数量太少 ({len(pseudo_labels)}), 跳过此迭代")
                continue
            
            # 训练
            self.train_with_pseudo_labels(
                pseudo_labels,
                num_epochs=epochs_per_iter,
                pseudo_weight=0.3 + 0.2 * i,  # 逐渐增加伪标签权重
            )
            
            # 保存检查点
            checkpoint_path = os.path.join(save_dir, f'semi_supervised_iter_{i+1}.pt')
            torch.save({
                'iteration': i + 1,
                'model_state_dict': self.model.state_dict(),
                'threshold': threshold,
                'num_pseudo_labels': len(pseudo_labels),
            }, checkpoint_path)
            logger.info(f"保存检查点: {checkpoint_path}")
        
        return self.model


class ConsistencyRegularization:
    """
    一致性正则化
    对同一输入的不同增强版本，要求输出相似
    """
    
    def __init__(self, model: nn.Module, vocab: Vocabulary, device: str = 'cuda'):
        self.model = model
        self.vocab = vocab
        self.device = device
    
    def augment_text(self, text: str) -> str:
        """简单文本增强"""
        import random
        
        chars = list(text)
        
        # 随机选择一种增强方式
        aug_type = random.choice(['swap', 'delete', 'repeat'])
        
        if aug_type == 'swap' and len(chars) > 2:
            # 交换相邻字符
            idx = random.randint(0, len(chars) - 2)
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        
        elif aug_type == 'delete' and len(chars) > 5:
            # 删除随机字符
            idx = random.randint(0, len(chars) - 1)
            chars.pop(idx)
        
        elif aug_type == 'repeat':
            # 重复随机字符
            idx = random.randint(0, len(chars) - 1)
            chars.insert(idx, chars[idx])
        
        return ''.join(chars)
    
    def consistency_loss(
        self, 
        original_logits: torch.Tensor, 
        augmented_logits: torch.Tensor,
        temperature: float = 2.0
    ) -> torch.Tensor:
        """计算一致性损失 (KL散度)"""
        # 软化概率分布
        original_probs = F.softmax(original_logits / temperature, dim=-1)
        augmented_log_probs = F.log_softmax(augmented_logits / temperature, dim=-1)
        
        # KL散度
        kl_loss = F.kl_div(augmented_log_probs, original_probs, reduction='batchmean')
        
        return kl_loss * (temperature ** 2)


def run_semi_supervised_training(
    model_path: str,
    vocab_path: str,
    labeled_data_path: str,
    unlabeled_data_path: str,
    save_dir: str = 'checkpoints_semi',
    device: str = 'cuda',
    num_iterations: int = 3,
    epochs_per_iter: int = 5,
):
    """运行半监督训练的便捷函数"""
    
    # 加载词汇表和模型
    vocab = Vocabulary.load(vocab_path)
    
    checkpoint = torch.load(model_path, map_location=device)
    model = Seq2SeqMLPModel(
        vocab_size=len(vocab),
        embed_dim=256,
        num_decoder_layers=4,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 创建数据集
    labeled_dataset = Seq2SeqDataset(labeled_data_path, vocab)
    labeled_loader = DataLoader(labeled_dataset, batch_size=32, shuffle=True)
    
    unlabeled_dataset = UnlabeledDataset(unlabeled_data_path, vocab)
    
    # 创建训练器
    trainer = SemiSupervisedTrainer(
        model=model,
        vocab=vocab,
        labeled_loader=labeled_loader,
        unlabeled_dataset=unlabeled_dataset,
        device=device,
    )
    
    # 迭代自训练
    model = trainer.iterative_self_training(
        num_iterations=num_iterations,
        epochs_per_iter=epochs_per_iter,
        save_dir=save_dir,
    )
    
    # 保存最终模型
    final_path = os.path.join(save_dir, 'semi_supervised_final.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
    }, final_path)
    logger.info(f"最终模型已保存: {final_path}")
    
    return model


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='半监督学习训练')
    parser.add_argument('--model_path', type=str, required=True, help='预训练模型路径')
    parser.add_argument('--vocab_path', type=str, required=True, help='词汇表路径')
    parser.add_argument('--labeled_data', type=str, default='data/train.json', help='有标签数据')
    parser.add_argument('--unlabeled_data', type=str, default='data/test1.json', help='无标签数据')
    parser.add_argument('--save_dir', type=str, default='checkpoints_semi', help='保存目录')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--iterations', type=int, default=3, help='自训练迭代次数')
    parser.add_argument('--epochs', type=int, default=5, help='每次迭代的训练轮数')
    
    args = parser.parse_args()
    
    run_semi_supervised_training(
        model_path=args.model_path,
        vocab_path=args.vocab_path,
        labeled_data_path=args.labeled_data,
        unlabeled_data_path=args.unlabeled_data,
        save_dir=args.save_dir,
        device=args.device,
        num_iterations=args.iterations,
        epochs_per_iter=args.epochs,
    )
