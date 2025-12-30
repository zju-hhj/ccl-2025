"""
训练模块
实现仇恨言论四元组抽取模型的训练逻辑
"""

import os
import json
import time
import logging
import argparse
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from data_utils import (
    Vocabulary, LabelEncoder, HateSpeechDataset, Seq2SeqDataset,
    create_vocab_and_encoder, parse_output, format_output
)
from model import HateSpeechMLPModel, Seq2SeqMLPModel


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Trainer:
    """Seq2Seq模型训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        max_grad_norm: float = 1.0,
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.max_grad_norm = max_grad_norm
        # AMP只支持CUDA
        self.use_amp = use_amp and device == 'cuda'
        
        if self.use_amp:
            self.scaler = GradScaler()
        
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            # 移动数据到设备
            input_ids = batch['input_ids'].to(self.device)
            output_ids = batch['output_ids'].to(self.device)
            
            # 创建decoder输入和标签
            decoder_input = output_ids[:, :-1]
            labels = output_ids[:, 1:]
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(input_ids, decoder_input, labels)
                    loss = outputs['loss']
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(input_ids, decoder_input, labels)
                loss = outputs['loss']
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': loss.item(), 'lr': self.optimizer.param_groups[0]['lr']})
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
    
    @torch.no_grad()
    def validate(self) -> float:
        """验证"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc='Validating'):
            input_ids = batch['input_ids'].to(self.device)
            output_ids = batch['output_ids'].to(self.device)
            
            decoder_input = output_ids[:, :-1]
            labels = output_ids[:, 1:]
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(input_ids, decoder_input, labels)
            else:
                outputs = self.model(input_ids, decoder_input, labels)
            
            total_loss += outputs['loss'].item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        return avg_loss
    
    def train(
        self, 
        num_epochs: int, 
        save_dir: str,
        save_every: int = 1,
        early_stopping_patience: int = 5,
    ):
        """完整训练流程"""
        os.makedirs(save_dir, exist_ok=True)
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_loss = self.train_epoch(epoch)
            logger.info(f'Epoch {epoch} - Train Loss: {train_loss:.4f}')
            
            # 验证
            val_loss = self.validate()
            logger.info(f'Epoch {epoch} - Val Loss: {val_loss:.4f}')
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint(os.path.join(save_dir, 'best_model.pt'), epoch)
                logger.info(f'Saved best model with val_loss: {val_loss:.4f}')
            else:
                patience_counter += 1
            
            # 定期保存
            if epoch % save_every == 0:
                self.save_checkpoint(os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt'), epoch)
            
            # 早停
            if patience_counter >= early_stopping_patience:
                logger.info(f'Early stopping at epoch {epoch}')
                break
        
        # 保存训练历史
        self.save_history(os.path.join(save_dir, 'training_history.json'))
    
    def save_checkpoint(self, path: str, epoch: int):
        """保存检查点"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }, path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        return checkpoint['epoch']
    
    def save_history(self, path: str):
        """保存训练历史"""
        with open(path, 'w') as f:
            json.dump({
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss,
            }, f, indent=2)


class MultiTaskTrainer:
    """多任务训练器，用于HateSpeechMLPModel"""
    
    def __init__(
        self,
        model: HateSpeechMLPModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        max_grad_norm: float = 1.0,
        span_loss_weight: float = 1.0,
        class_loss_weight: float = 1.0,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.max_grad_norm = max_grad_norm
        
        # 损失权重
        self.span_loss_weight = span_loss_weight
        self.class_loss_weight = class_loss_weight
        
        # 损失函数
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
    
    def compute_loss(self, outputs: Dict, batch: Dict) -> Dict[str, torch.Tensor]:
        """计算多任务损失"""
        losses = {}
        
        # 分类损失
        group_logits = outputs['group_logits']
        hateful_logits = outputs['hateful_logits']
        
        group_labels = batch['group_labels'].to(self.device)
        hateful_labels = batch['hateful_label'].to(self.device)
        
        losses['group_loss'] = self.bce_loss(group_logits, group_labels)
        losses['hateful_loss'] = self.ce_loss(hateful_logits, hateful_labels)
        
        # 总损失
        losses['total'] = self.class_loss_weight * (losses['group_loss'] + losses['hateful_loss'])
        
        return losses
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_losses = {'total': 0, 'group_loss': 0, 'hateful_loss': 0}
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            content_ids = batch['content_ids'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(content_ids)
            losses = self.compute_loss(outputs, batch)
            
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            for k, v in losses.items():
                total_losses[k] += v.item()
            num_batches += 1
            
            pbar.set_postfix({
                'loss': losses['total'].item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        self.train_losses.append(avg_losses['total'])
        return avg_losses
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证"""
        self.model.eval()
        total_losses = {'total': 0, 'group_loss': 0, 'hateful_loss': 0}
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc='Validating'):
            content_ids = batch['content_ids'].to(self.device)
            
            outputs = self.model(content_ids)
            losses = self.compute_loss(outputs, batch)
            
            for k, v in losses.items():
                total_losses[k] += v.item()
            num_batches += 1
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        self.val_losses.append(avg_losses['total'])
        return avg_losses
    
    def train(
        self, 
        num_epochs: int, 
        save_dir: str,
        save_every: int = 1,
        early_stopping_patience: int = 5,
    ):
        """完整训练流程"""
        os.makedirs(save_dir, exist_ok=True)
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_losses = self.train_epoch(epoch)
            logger.info(f'Epoch {epoch} - Train Loss: {train_losses["total"]:.4f}')
            
            # 验证
            val_losses = self.validate()
            logger.info(f'Epoch {epoch} - Val Loss: {val_losses["total"]:.4f}')
            
            # 保存最佳模型
            if val_losses['total'] < self.best_val_loss:
                self.best_val_loss = val_losses['total']
                patience_counter = 0
                self.save_checkpoint(os.path.join(save_dir, 'best_model.pt'), epoch)
                logger.info(f'Saved best model with val_loss: {val_losses["total"]:.4f}')
            else:
                patience_counter += 1
            
            # 定期保存
            if epoch % save_every == 0:
                self.save_checkpoint(os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt'), epoch)
            
            # 早停
            if patience_counter >= early_stopping_patience:
                logger.info(f'Early stopping at epoch {epoch}')
                break
        
        # 保存训练历史
        self.save_history(os.path.join(save_dir, 'training_history.json'))
    
    def save_checkpoint(self, path: str, epoch: int):
        """保存检查点"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }, path)
    
    def save_history(self, path: str):
        """保存训练历史"""
        with open(path, 'w') as f:
            json.dump({
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss,
            }, f, indent=2)


def train_seq2seq(args):
    """训练Seq2Seq模型"""
    logger.info("开始训练Seq2Seq模型...")
    
    # 设备
    if hasattr(args, 'device') and args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"使用设备: {device}")
    
    # 创建词汇表（默认启用预训练字符集）
    logger.info("构建词汇表...")
    vocab, label_encoder = create_vocab_and_encoder(args.train_path, use_pretrained=True)
    logger.info(f"词汇表大小: {len(vocab)}")
    
    # 保存词汇表
    os.makedirs(args.save_dir, exist_ok=True)
    vocab.save(os.path.join(args.save_dir, 'vocab.json'))
    
    # 创建数据集
    logger.info("加载数据集...")
    train_dataset = Seq2SeqDataset(
        args.train_path, vocab, 
        max_input_len=args.max_len, 
        max_output_len=args.max_len,
        is_test=False
    )
    
    # 划分训练集和验证集
    n_val = int(len(train_dataset) * args.val_split)
    n_train = len(train_dataset) - n_val
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [n_train, n_val]
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"验证集大小: {len(val_dataset)}")
    
    # 创建模型
    logger.info("创建模型...")
    model = Seq2SeqMLPModel(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        max_seq_len=args.max_len,
        dropout=args.dropout,
    )
    
    # 统计参数量
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数量: {num_params:,}")
    
    # 优化器和调度器
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),  # 更适合Transformer的beta值
        eps=1e-9,
    )
    
    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)
    
    # 使用CosineAnnealing + Warmup，比OneCycle更稳定
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))  # 最低保持10%学习率
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_grad_norm=args.max_grad_norm,
        use_amp=args.use_amp,
    )
    
    # 训练
    trainer.train(
        num_epochs=args.epochs,
        save_dir=args.save_dir,
        save_every=args.save_every,
        early_stopping_patience=args.patience,
    )
    
    logger.info("训练完成!")


def train_multitask(args):
    """训练多任务模型"""
    logger.info("开始训练多任务模型...")
    
    # 设备
    if hasattr(args, 'device') and args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"使用设备: {device}")
    
    # 创建词汇表（默认启用预训练字符集）
    logger.info("构建词汇表...")
    vocab, label_encoder = create_vocab_and_encoder(args.train_path, use_pretrained=True)
    logger.info(f"词汇表大小: {len(vocab)}")
    
    # 保存词汇表
    os.makedirs(args.save_dir, exist_ok=True)
    vocab.save(os.path.join(args.save_dir, 'vocab.json'))
    
    # 创建数据集
    logger.info("加载数据集...")
    train_dataset = HateSpeechDataset(
        args.train_path, vocab, label_encoder,
        max_len=args.max_len,
        is_test=False
    )
    
    # 划分训练集和验证集
    n_val = int(len(train_dataset) * args.val_split)
    n_train = len(train_dataset) - n_val
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [n_train, n_val]
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"验证集大小: {len(val_dataset)}")
    
    # 创建模型
    logger.info("创建模型...")
    model = HateSpeechMLPModel(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        max_seq_len=args.max_len,
        dropout=args.dropout,
    )
    
    # 统计参数量
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数量: {num_params:,}")
    
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )
    
    num_training_steps = len(train_loader) * args.epochs
    
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=num_training_steps,
        pct_start=args.warmup_ratio,
    )
    
    # 创建训练器
    trainer = MultiTaskTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_grad_norm=args.max_grad_norm,
    )
    
    # 训练
    trainer.train(
        num_epochs=args.epochs,
        save_dir=args.save_dir,
        save_every=args.save_every,
        early_stopping_patience=args.patience,
    )
    
    logger.info("训练完成!")


def main():
    parser = argparse.ArgumentParser(description='训练仇恨言论检测模型')
    
    # 数据参数
    parser.add_argument('--train_path', type=str, default='data/train.json', help='训练数据路径')
    parser.add_argument('--test_path', type=str, default='data/test1.json', help='测试数据路径')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='模型保存目录')
    parser.add_argument('--val_split', type=float, default=0.1, help='验证集比例')
    
    # 模型参数
    parser.add_argument('--model_type', type=str, default='seq2seq', 
                        choices=['seq2seq', 'multitask'], help='模型类型')
    parser.add_argument('--embed_dim', type=int, default=256, help='嵌入维度')
    parser.add_argument('--hidden_dim', type=int, default=512, help='隐藏层维度')
    parser.add_argument('--num_layers', type=int, default=4, help='层数')
    parser.add_argument('--max_len', type=int, default=128, help='最大序列长度')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout率')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='权重衰减')
    parser.add_argument('--warmup_ratio', type=float, default=0.1, help='预热比例')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='梯度裁剪')
    parser.add_argument('--patience', type=int, default=5, help='早停耐心值')
    parser.add_argument('--save_every', type=int, default=5, help='保存间隔')
    parser.add_argument('--use_amp', action='store_true', help='使用混合精度训练')
    
    args = parser.parse_args()
    
    if args.model_type == 'seq2seq':
        train_seq2seq(args)
    else:
        train_multitask(args)


if __name__ == '__main__':
    main()
