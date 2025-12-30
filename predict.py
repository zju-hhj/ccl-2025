"""
推理预测模块
用于加载训练好的模型并对测试数据进行预测
"""

import os
import json
import argparse
from tqdm import tqdm
from typing import List, Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_utils import (
    Vocabulary, LabelEncoder, Seq2SeqDataset, HateSpeechDataset,
    parse_output, format_output
)
from model import Seq2SeqMLPModel, HateSpeechMLPModel


class Seq2SeqPredictor:
    """Seq2Seq模型预测器"""
    
    def __init__(
        self,
        model_path: str,
        vocab_path: str,
        device: str = 'cuda',
        max_len: int = 128,
    ):
        self.device = device
        self.max_len = max_len
        
        # 加载词汇表
        self.vocab = Vocabulary.load(vocab_path)
        
        # 加载模型
        checkpoint = torch.load(model_path, map_location=device)
        
        self.model = Seq2SeqMLPModel(
            vocab_size=len(self.vocab),
            max_seq_len=max_len,
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
    
    @torch.no_grad()
    def predict(
        self, 
        text: str, 
        max_output_len: int = 128,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> str:
        """对单条文本进行预测"""
        # 编码输入
        input_ids = self.vocab.encode(text, self.max_len)
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        # 生成
        generated_ids = self.model.generate(
            input_ids, 
            max_length=max_output_len,
            temperature=temperature,
            do_sample=do_sample,
        )
        
        # 解码输出
        output = self.vocab.decode(generated_ids[0].tolist())
        
        # 后处理：确保格式正确
        output = self._post_process(output)
        
        return output
    
    def _post_process(self, output: str) -> str:
        """后处理输出，确保格式正确"""
        # 移除特殊标记
        output = output.replace('<BOS>', '').replace('<EOS>', '').strip()
        
        # 确保以[END]结尾
        if not output.endswith('[END]'):
            output = output + ' [END]'
        
        # 如果输出为空或无效，返回默认值
        if '|' not in output:
            return 'NULL | NULL | non-hate | non-hate [END]'
        
        return output
    
    def predict_batch(
        self, 
        texts: List[str], 
        max_output_len: int = 128,
    ) -> List[str]:
        """批量预测"""
        results = []
        for text in tqdm(texts, desc='Predicting'):
            result = self.predict(text, max_output_len)
            results.append(result)
        return results
    
    def predict_file(
        self,
        input_path: str,
        output_path: str,
        max_output_len: int = 128,
    ):
        """对文件进行预测"""
        # 加载测试数据
        with open(input_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        results = []
        for item in tqdm(test_data, desc='Predicting'):
            content = item['content']
            output = self.predict(content, max_output_len)
            results.append({
                'id': item['id'],
                'content': content,
                'output': output
            })
        
        # 保存结果
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"预测结果已保存到: {output_path}")
        return results


class GreedyBeamSearchDecoder:
    """贪婪束搜索解码器"""
    
    def __init__(
        self,
        model: Seq2SeqMLPModel,
        vocab: Vocabulary,
        device: str = 'cuda',
    ):
        self.model = model
        self.vocab = vocab
        self.device = device
    
    @torch.no_grad()
    def decode(
        self,
        input_ids: torch.Tensor,
        max_length: int = 128,
        beam_size: int = 3,
        length_penalty: float = 1.0,
    ) -> List[Tuple[str, float]]:
        """束搜索解码"""
        self.model.eval()
        batch_size = input_ids.size(0)
        
        # 编码
        encoder_output = self.model.encode(input_ids)
        
        # 初始化束
        bos_id = self.vocab.char2idx['<BOS>']
        eos_id = self.vocab.char2idx.get('<EOS>', -1)
        pad_id = self.vocab.char2idx['<PAD>']
        
        # 每个样本的束
        beams = [[{
            'tokens': [bos_id],
            'score': 0.0,
            'finished': False,
        }] for _ in range(batch_size)]
        
        for step in range(max_length - 1):
            new_beams = [[] for _ in range(batch_size)]
            
            for b in range(batch_size):
                for beam in beams[b]:
                    if beam['finished']:
                        new_beams[b].append(beam)
                        continue
                    
                    # 当前序列
                    current_tokens = torch.tensor(
                        [beam['tokens']], dtype=torch.long, device=self.device
                    )
                    
                    # 解码一步
                    logits = self.model.decode(
                        current_tokens, 
                        encoder_output[b:b+1]
                    )
                    probs = F.log_softmax(logits[:, -1, :], dim=-1)
                    
                    # 获取top-k
                    topk_probs, topk_ids = probs.topk(beam_size)
                    
                    for i in range(beam_size):
                        new_token = topk_ids[0, i].item()
                        new_score = beam['score'] + topk_probs[0, i].item()
                        
                        new_beam = {
                            'tokens': beam['tokens'] + [new_token],
                            'score': new_score,
                            'finished': (new_token == eos_id or new_token == pad_id),
                        }
                        new_beams[b].append(new_beam)
            
            # 保留top-k束
            for b in range(batch_size):
                # 按分数排序（考虑长度惩罚）
                new_beams[b].sort(
                    key=lambda x: x['score'] / (len(x['tokens']) ** length_penalty),
                    reverse=True
                )
                beams[b] = new_beams[b][:beam_size]
            
            # 检查是否所有束都已完成
            all_finished = all(
                all(beam['finished'] for beam in beams[b])
                for b in range(batch_size)
            )
            if all_finished:
                break
        
        # 返回每个样本的最佳结果
        results = []
        for b in range(batch_size):
            best_beam = beams[b][0]
            output = self.vocab.decode(best_beam['tokens'])
            score = best_beam['score'] / (len(best_beam['tokens']) ** length_penalty)
            results.append((output, score))
        
        return results


class MultiTaskPredictor:
    """多任务模型预测器"""
    
    def __init__(
        self,
        model_path: str,
        vocab_path: str,
        device: str = 'cuda',
        max_len: int = 128,
    ):
        self.device = device
        self.max_len = max_len
        
        # 加载词汇表
        self.vocab = Vocabulary.load(vocab_path)
        self.label_encoder = LabelEncoder()
        
        # 加载模型
        checkpoint = torch.load(model_path, map_location=device)
        
        self.model = HateSpeechMLPModel(
            vocab_size=len(self.vocab),
            max_seq_len=max_len,
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
    
    @torch.no_grad()
    def predict(self, text: str) -> Dict:
        """对单条文本进行预测"""
        # 编码输入
        input_ids = self.vocab.encode(text, self.max_len)
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        # 前向传播
        outputs = self.model(input_ids)
        
        # 获取分类结果
        group_probs = torch.sigmoid(outputs['group_logits'][0]).cpu().numpy()
        hateful_pred = outputs['hateful_logits'][0].argmax().item()
        
        # 解码
        group = self.label_encoder.decode_group(group_probs)
        hateful = self.label_encoder.decode_hateful(hateful_pred)
        
        return {
            'group': group,
            'hateful': hateful,
            'group_probs': group_probs.tolist(),
        }
    
    def predict_file(
        self,
        input_path: str,
        output_path: str,
    ):
        """对文件进行预测"""
        # 加载测试数据
        with open(input_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        results = []
        for item in tqdm(test_data, desc='Predicting'):
            content = item['content']
            pred = self.predict(content)
            
            # 由于多任务模型不直接预测Target和Argument，
            # 这里使用简化的方式构造输出
            # 实际应用中可能需要更复杂的后处理
            output = f"NULL | NULL | {pred['group']} | {pred['hateful']} [END]"
            
            results.append({
                'id': item['id'],
                'content': content,
                'output': output
            })
        
        # 保存结果
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"预测结果已保存到: {output_path}")
        return results


def predict_with_ensemble(
    model_paths: List[str],
    vocab_path: str,
    input_path: str,
    output_path: str,
    device: str = 'cuda',
):
    """集成多个模型进行预测"""
    # 加载所有模型
    predictors = []
    for model_path in model_paths:
        predictor = Seq2SeqPredictor(model_path, vocab_path, device)
        predictors.append(predictor)
    
    # 加载测试数据
    with open(input_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    results = []
    for item in tqdm(test_data, desc='Ensemble Predicting'):
        content = item['content']
        
        # 收集所有模型的预测
        predictions = []
        for predictor in predictors:
            pred = predictor.predict(content)
            predictions.append(pred)
        
        # 简单投票：选择出现最多的输出
        from collections import Counter
        output_counter = Counter(predictions)
        best_output = output_counter.most_common(1)[0][0]
        
        results.append({
            'id': item['id'],
            'content': content,
            'output': best_output
        })
    
    # 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"集成预测结果已保存到: {output_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description='预测仇恨言论四元组')
    
    parser.add_argument('--model_path', type=str, required=True, help='模型路径')
    parser.add_argument('--vocab_path', type=str, required=True, help='词汇表路径')
    parser.add_argument('--input_path', type=str, required=True, help='输入文件路径')
    parser.add_argument('--output_path', type=str, required=True, help='输出文件路径')
    parser.add_argument('--model_type', type=str, default='seq2seq',
                        choices=['seq2seq', 'multitask'], help='模型类型')
    parser.add_argument('--max_len', type=int, default=128, help='最大序列长度')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    
    args = parser.parse_args()
    
    if args.model_type == 'seq2seq':
        predictor = Seq2SeqPredictor(
            args.model_path, args.vocab_path, args.device, args.max_len
        )
    else:
        predictor = MultiTaskPredictor(
            args.model_path, args.vocab_path, args.device, args.max_len
        )
    
    predictor.predict_file(args.input_path, args.output_path)


if __name__ == '__main__':
    main()
