"""
评测模块
实现CCL2025仇恨言论检测任务的评测指标：硬匹配F1和软匹配F1
"""

import json
import argparse
from typing import List, Dict, Tuple
from collections import defaultdict
from difflib import SequenceMatcher


def parse_output(output_str: str) -> List[Tuple[str, str, str, str]]:
    """
    解析输出字符串为四元组列表
    格式: Target | Argument | Targeted Group | Hateful [SEP] ... [END]
    
    Returns:
        List of (target, argument, group, hateful) tuples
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


def compute_string_similarity(s1: str, s2: str) -> float:
    """
    计算两个字符串的相似度
    使用difflib的SequenceMatcher，与官方评测一致
    
    公式: Similarity = M * 2 / (len_pred + len_gold)
    其中M为最长公共子序列长度
    """
    matcher = SequenceMatcher(None, s1, s2)
    return matcher.ratio()


def hard_match(pred_quad: Tuple, gold_quad: Tuple) -> bool:
    """
    硬匹配：四个元素完全一致
    """
    return pred_quad == gold_quad


def soft_match(pred_quad: Tuple, gold_quad: Tuple, threshold: float = 0.5) -> bool:
    """
    软匹配：
    - Targeted Group 和 Hateful 完全一致
    - Target 和 Argument 的字符串相似度 > 50%
    """
    pred_target, pred_argument, pred_group, pred_hateful = pred_quad
    gold_target, gold_argument, gold_group, gold_hateful = gold_quad
    
    # 检查 Group 和 Hateful 是否一致
    if pred_group != gold_group or pred_hateful != gold_hateful:
        return False
    
    # 检查 Target 和 Argument 的相似度
    target_sim = compute_string_similarity(pred_target, gold_target)
    argument_sim = compute_string_similarity(pred_argument, gold_argument)
    
    return target_sim > threshold and argument_sim > threshold


def compute_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """
    计算精确率、召回率和F1分数
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_predictions(
    predictions: List[Dict],
    gold_labels: List[Dict],
    soft_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    评估预测结果
    
    Args:
        predictions: 预测结果列表，每项包含 'id', 'content', 'output'
        gold_labels: 标准答案列表，每项包含 'id', 'content', 'output'
        soft_threshold: 软匹配的相似度阈值
    
    Returns:
        包含各项评测指标的字典
    """
    # 创建id到输出的映射
    pred_dict = {item['id']: item['output'] for item in predictions}
    gold_dict = {item['id']: item['output'] for item in gold_labels}
    
    # 统计量
    hard_tp, hard_fp, hard_fn = 0, 0, 0
    soft_tp, soft_fp, soft_fn = 0, 0, 0
    
    # 按样本统计
    sample_hard_correct = 0
    sample_soft_correct = 0
    total_samples = len(gold_dict)
    
    for sample_id, gold_output in gold_dict.items():
        if sample_id not in pred_dict:
            # 没有预测
            gold_quads = parse_output(gold_output)
            hard_fn += len(gold_quads)
            soft_fn += len(gold_quads)
            continue
        
        pred_output = pred_dict[sample_id]
        pred_quads = parse_output(pred_output)
        gold_quads = parse_output(gold_output)
        
        # 硬匹配评估
        hard_matched_gold = set()
        hard_matched_pred = set()
        
        for i, pred_quad in enumerate(pred_quads):
            for j, gold_quad in enumerate(gold_quads):
                if j in hard_matched_gold:
                    continue
                if hard_match(pred_quad, gold_quad):
                    hard_matched_gold.add(j)
                    hard_matched_pred.add(i)
                    hard_tp += 1
                    break
        
        hard_fp += len(pred_quads) - len(hard_matched_pred)
        hard_fn += len(gold_quads) - len(hard_matched_gold)
        
        # 软匹配评估
        soft_matched_gold = set()
        soft_matched_pred = set()
        
        for i, pred_quad in enumerate(pred_quads):
            for j, gold_quad in enumerate(gold_quads):
                if j in soft_matched_gold:
                    continue
                if soft_match(pred_quad, gold_quad, soft_threshold):
                    soft_matched_gold.add(j)
                    soft_matched_pred.add(i)
                    soft_tp += 1
                    break
        
        soft_fp += len(pred_quads) - len(soft_matched_pred)
        soft_fn += len(gold_quads) - len(soft_matched_gold)
        
        # 样本级别统计
        if len(hard_matched_gold) == len(gold_quads) and len(hard_matched_pred) == len(pred_quads):
            sample_hard_correct += 1
        if len(soft_matched_gold) == len(gold_quads) and len(soft_matched_pred) == len(pred_quads):
            sample_soft_correct += 1
    
    # 计算F1分数
    hard_precision, hard_recall, hard_f1 = compute_f1(hard_tp, hard_fp, hard_fn)
    soft_precision, soft_recall, soft_f1 = compute_f1(soft_tp, soft_fp, soft_fn)
    
    # 平均F1
    avg_f1 = (hard_f1 + soft_f1) / 2
    
    return {
        'hard_precision': hard_precision,
        'hard_recall': hard_recall,
        'hard_f1': hard_f1,
        'soft_precision': soft_precision,
        'soft_recall': soft_recall,
        'soft_f1': soft_f1,
        'avg_f1': avg_f1,
        'sample_hard_accuracy': sample_hard_correct / total_samples if total_samples > 0 else 0,
        'sample_soft_accuracy': sample_soft_correct / total_samples if total_samples > 0 else 0,
        'total_samples': total_samples,
        'hard_tp': hard_tp,
        'hard_fp': hard_fp,
        'hard_fn': hard_fn,
        'soft_tp': soft_tp,
        'soft_fp': soft_fp,
        'soft_fn': soft_fn,
    }


def evaluate_by_group(
    predictions: List[Dict],
    gold_labels: List[Dict],
) -> Dict[str, Dict[str, float]]:
    """
    按目标群体分组评估
    """
    # 按群体分组
    group_stats = defaultdict(lambda: {'hard_tp': 0, 'hard_fp': 0, 'hard_fn': 0,
                                        'soft_tp': 0, 'soft_fp': 0, 'soft_fn': 0})
    
    pred_dict = {item['id']: item['output'] for item in predictions}
    gold_dict = {item['id']: item['output'] for item in gold_labels}
    
    for sample_id, gold_output in gold_dict.items():
        if sample_id not in pred_dict:
            gold_quads = parse_output(gold_output)
            for _, _, group, _ in gold_quads:
                group_stats[group]['hard_fn'] += 1
                group_stats[group]['soft_fn'] += 1
            continue
        
        pred_output = pred_dict[sample_id]
        pred_quads = parse_output(pred_output)
        gold_quads = parse_output(gold_output)
        
        # 按群体统计
        for i, pred_quad in enumerate(pred_quads):
            _, _, pred_group, _ = pred_quad
            matched = False
            for j, gold_quad in enumerate(gold_quads):
                if hard_match(pred_quad, gold_quad):
                    group_stats[pred_group]['hard_tp'] += 1
                    matched = True
                    break
            if not matched:
                group_stats[pred_group]['hard_fp'] += 1
        
        for j, gold_quad in enumerate(gold_quads):
            _, _, gold_group, _ = gold_quad
            matched = False
            for i, pred_quad in enumerate(pred_quads):
                if hard_match(pred_quad, gold_quad):
                    matched = True
                    break
            if not matched:
                group_stats[gold_group]['hard_fn'] += 1
    
    # 计算每个群体的F1
    results = {}
    for group, stats in group_stats.items():
        p, r, f1 = compute_f1(stats['hard_tp'], stats['hard_fp'], stats['hard_fn'])
        results[group] = {
            'precision': p,
            'recall': r,
            'f1': f1,
            'tp': stats['hard_tp'],
            'fp': stats['hard_fp'],
            'fn': stats['hard_fn'],
        }
    
    return results


def print_evaluation_results(results: Dict[str, float]):
    """打印评测结果"""
    print("\n" + "=" * 60)
    print("评测结果")
    print("=" * 60)
    
    print("\n【硬匹配】")
    print(f"  精确率 (Precision): {results['hard_precision']:.4f}")
    print(f"  召回率 (Recall):    {results['hard_recall']:.4f}")
    print(f"  F1分数:             {results['hard_f1']:.4f}")
    
    print("\n【软匹配】")
    print(f"  精确率 (Precision): {results['soft_precision']:.4f}")
    print(f"  召回率 (Recall):    {results['soft_recall']:.4f}")
    print(f"  F1分数:             {results['soft_f1']:.4f}")
    
    print("\n【最终得分】")
    print(f"  平均F1分数:         {results['avg_f1']:.4f}")
    
    print("\n【统计信息】")
    print(f"  总样本数: {results['total_samples']}")
    print(f"  硬匹配 - TP: {results['hard_tp']}, FP: {results['hard_fp']}, FN: {results['hard_fn']}")
    print(f"  软匹配 - TP: {results['soft_tp']}, FP: {results['soft_fp']}, FN: {results['soft_fn']}")
    print(f"  样本级硬匹配准确率: {results['sample_hard_accuracy']:.4f}")
    print(f"  样本级软匹配准确率: {results['sample_soft_accuracy']:.4f}")
    
    print("=" * 60)


def evaluate_file(pred_path: str, gold_path: str, output_path: str = None):
    """
    从文件加载并评测
    
    Args:
        pred_path: 预测结果文件路径
        gold_path: 标准答案文件路径
        output_path: 评测结果保存路径（可选）
    """
    # 加载数据
    with open(pred_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    
    with open(gold_path, 'r', encoding='utf-8') as f:
        gold_labels = json.load(f)
    
    # 评测
    results = evaluate_predictions(predictions, gold_labels)
    
    # 打印结果
    print_evaluation_results(results)
    
    # 按群体评估
    group_results = evaluate_by_group(predictions, gold_labels)
    print("\n【按目标群体评估】")
    for group, stats in sorted(group_results.items()):
        print(f"  {group}: P={stats['precision']:.4f}, R={stats['recall']:.4f}, F1={stats['f1']:.4f}")
    
    # 保存结果
    if output_path:
        all_results = {
            'overall': results,
            'by_group': group_results,
        }
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\n评测结果已保存到: {output_path}")
    
    return results


def cross_validation_evaluate(
    data_path: str,
    n_folds: int = 5,
) -> Dict[str, float]:
    """
    交叉验证评估（用于开发阶段）
    """
    import random
    
    # 加载数据
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 打乱数据
    random.shuffle(data)
    
    # 分折
    fold_size = len(data) // n_folds
    all_results = []
    
    for fold in range(n_folds):
        # 划分验证集
        start_idx = fold * fold_size
        end_idx = start_idx + fold_size if fold < n_folds - 1 else len(data)
        
        val_data = data[start_idx:end_idx]
        train_data = data[:start_idx] + data[end_idx:]
        
        # 这里只是模拟，实际需要训练模型
        # 假设预测结果就是标准答案（完美预测的上界）
        results = evaluate_predictions(val_data, val_data)
        all_results.append(results)
        
        print(f"Fold {fold + 1}: Hard F1={results['hard_f1']:.4f}, Soft F1={results['soft_f1']:.4f}")
    
    # 平均结果
    avg_results = {}
    for key in all_results[0].keys():
        if isinstance(all_results[0][key], (int, float)):
            avg_results[key] = sum(r[key] for r in all_results) / n_folds
    
    print(f"\n平均结果: Hard F1={avg_results['hard_f1']:.4f}, Soft F1={avg_results['soft_f1']:.4f}")
    
    return avg_results


# 错误分析工具
def analyze_errors(
    predictions: List[Dict],
    gold_labels: List[Dict],
    output_path: str = None,
) -> Dict:
    """
    错误分析
    """
    pred_dict = {item['id']: item for item in predictions}
    gold_dict = {item['id']: item for item in gold_labels}
    
    errors = {
        'missing_quads': [],  # 漏检的四元组
        'extra_quads': [],    # 多检的四元组
        'wrong_group': [],    # 群体分类错误
        'wrong_hateful': [],  # 仇恨分类错误
        'span_mismatch': [],  # Span不匹配
    }
    
    for sample_id, gold_item in gold_dict.items():
        if sample_id not in pred_dict:
            errors['missing_quads'].append({
                'id': sample_id,
                'content': gold_item['content'],
                'gold': gold_item['output'],
                'pred': None,
            })
            continue
        
        pred_item = pred_dict[sample_id]
        pred_quads = parse_output(pred_item['output'])
        gold_quads = parse_output(gold_item['output'])
        
        # 检查匹配情况
        matched_gold = set()
        matched_pred = set()
        
        for i, pred_quad in enumerate(pred_quads):
            pred_target, pred_argument, pred_group, pred_hateful = pred_quad
            
            for j, gold_quad in enumerate(gold_quads):
                if j in matched_gold:
                    continue
                
                gold_target, gold_argument, gold_group, gold_hateful = gold_quad
                
                # 检查各种错误类型
                target_sim = compute_string_similarity(pred_target, gold_target)
                argument_sim = compute_string_similarity(pred_argument, gold_argument)
                
                if target_sim > 0.5 and argument_sim > 0.5:
                    # Span基本匹配
                    if pred_group != gold_group:
                        errors['wrong_group'].append({
                            'id': sample_id,
                            'content': gold_item['content'],
                            'pred_quad': pred_quad,
                            'gold_quad': gold_quad,
                        })
                    if pred_hateful != gold_hateful:
                        errors['wrong_hateful'].append({
                            'id': sample_id,
                            'content': gold_item['content'],
                            'pred_quad': pred_quad,
                            'gold_quad': gold_quad,
                        })
                    matched_gold.add(j)
                    matched_pred.add(i)
                    break
        
        # 未匹配的
        for i, pred_quad in enumerate(pred_quads):
            if i not in matched_pred:
                errors['extra_quads'].append({
                    'id': sample_id,
                    'content': pred_item['content'],
                    'pred_quad': pred_quad,
                })
        
        for j, gold_quad in enumerate(gold_quads):
            if j not in matched_gold:
                errors['missing_quads'].append({
                    'id': sample_id,
                    'content': gold_item['content'],
                    'gold_quad': gold_quad,
                })
    
    # 统计
    summary = {
        'total_missing': len(errors['missing_quads']),
        'total_extra': len(errors['extra_quads']),
        'total_wrong_group': len(errors['wrong_group']),
        'total_wrong_hateful': len(errors['wrong_hateful']),
    }
    
    print("\n【错误分析】")
    print(f"  漏检四元组: {summary['total_missing']}")
    print(f"  多检四元组: {summary['total_extra']}")
    print(f"  群体分类错误: {summary['total_wrong_group']}")
    print(f"  仇恨分类错误: {summary['total_wrong_hateful']}")
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({'errors': errors, 'summary': summary}, f, ensure_ascii=False, indent=2)
        print(f"  错误分析结果已保存到: {output_path}")
    
    return errors


def main():
    parser = argparse.ArgumentParser(description='评测仇恨言论四元组抽取结果')
    
    parser.add_argument('--pred_path', type=str, required=True, help='预测结果文件路径')
    parser.add_argument('--gold_path', type=str, required=True, help='标准答案文件路径')
    parser.add_argument('--output_path', type=str, default=None, help='评测结果保存路径')
    parser.add_argument('--error_analysis', action='store_true', help='是否进行错误分析')
    parser.add_argument('--error_output', type=str, default=None, help='错误分析结果保存路径')
    
    args = parser.parse_args()
    
    # 评测
    results = evaluate_file(args.pred_path, args.gold_path, args.output_path)
    
    # 错误分析
    if args.error_analysis:
        with open(args.pred_path, 'r', encoding='utf-8') as f:
            predictions = json.load(f)
        with open(args.gold_path, 'r', encoding='utf-8') as f:
            gold_labels = json.load(f)
        analyze_errors(predictions, gold_labels, args.error_output)


if __name__ == '__main__':
    main()
