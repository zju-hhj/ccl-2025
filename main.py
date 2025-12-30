#!/usr/bin/env python
"""
CCL2025 细粒度中文仇恨言论识别 - 主入口脚本
基于FastText风格网络的创新方案 - N-gram嵌入 + 层次化池化

网络架构特点:
    - 字符级N-gram嵌入 (unigram, bigram, trigram)
    - 1D卷积提取局部特征
    - 层次化池化 (平均池化 + 最大池化)
    - 轻量级MLP + 交叉注意力解码器

使用方法:
    # 交互式运行（推荐）
    python main.py
    
    # 训练模型
    python main.py train --model_type seq2seq --epochs 50 --device cuda
    
    # 预测
    python main.py predict --model_path checkpoints/best_model.pt --input_path data/test1.json
    
    # 评测
    python main.py evaluate --pred_path predictions.json --gold_path data/train.json
    
    # 完整流程
    python main.py run_all
"""

import os
import sys
import argparse
import json
import torch
import random
import numpy as np
from datetime import datetime


# 颜色定义
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_colored(text, color=Colors.ENDC):
    """打印彩色文本"""
    print(f"{color}{text}{Colors.ENDC}")


def print_banner():
    """打印欢迎横幅"""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   🔥 CCL2025 细粒度中文仇恨言论识别系统 🔥                       ║
║                                                                  ║
║   基于TextCNN + Transformer的序列生成模型                        ║
║                                                                  ║
║   特点: 多尺度卷积 | GPU高度并行 | Transformer解码               ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """
    print_colored(banner, Colors.CYAN)


def get_available_devices():
    """获取可用的计算设备"""
    devices = {'cpu': True}
    
    # 检查CUDA
    if torch.cuda.is_available():
        devices['cuda'] = True
        gpu_name = torch.cuda.get_device_name(0)
        devices['cuda_name'] = gpu_name
    else:
        devices['cuda'] = False
    
    # 检查MPS (Apple Silicon)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        devices['mps'] = True
    else:
        devices['mps'] = False
    
    return devices


def print_device_info():
    """打印设备信息"""
    devices = get_available_devices()
    
    print_colored("\n📱 可用计算设备:", Colors.BOLD)
    print(f"  [1] CPU - 总是可用")
    
    if devices['cuda']:
        print_colored(f"  [2] CUDA (GPU) - ✅ 可用 ({devices.get('cuda_name', 'Unknown')})", Colors.GREEN)
    else:
        print_colored(f"  [2] CUDA (GPU) - ❌ 不可用", Colors.RED)
    
    if devices['mps']:
        print_colored(f"  [3] MPS (Apple Silicon) - ✅ 可用", Colors.GREEN)
    else:
        print_colored(f"  [3] MPS (Apple Silicon) - ❌ 不可用", Colors.RED)
    
    return devices


def select_device(devices=None):
    """交互式选择计算设备"""
    if devices is None:
        devices = get_available_devices()
    
    print_device_info()
    
    while True:
        choice = input("\n请选择计算设备 [1/2/3] (默认自动选择): ").strip()
        
        if choice == '' or choice == '0':
            # 自动选择最佳设备
            if devices['cuda']:
                print_colored("✨ 自动选择: CUDA (GPU)", Colors.GREEN)
                return 'cuda'
            elif devices['mps']:
                print_colored("✨ 自动选择: MPS (Apple Silicon)", Colors.GREEN)
                return 'mps'
            else:
                print_colored("✨ 自动选择: CPU", Colors.YELLOW)
                return 'cpu'
        elif choice == '1':
            return 'cpu'
        elif choice == '2':
            if devices['cuda']:
                return 'cuda'
            else:
                print_colored("⚠️ CUDA不可用，请选择其他设备", Colors.RED)
        elif choice == '3':
            if devices['mps']:
                return 'mps'
            else:
                print_colored("⚠️ MPS不可用，请选择其他设备", Colors.RED)
        else:
            print_colored("⚠️ 无效选择，请重新输入", Colors.RED)


def get_device_from_string(device_str: str) -> str:
    """从字符串获取设备"""
    device_str = device_str.lower().strip()
    
    if device_str in ['auto', '']:
        devices = get_available_devices()
        if devices['cuda']:
            return 'cuda'
        elif devices['mps']:
            return 'mps'
        return 'cpu'
    elif device_str in ['cuda', 'gpu']:
        if torch.cuda.is_available():
            return 'cuda'
        else:
            print_colored("⚠️ CUDA不可用，使用CPU", Colors.YELLOW)
            return 'cpu'
    elif device_str == 'mps':
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        else:
            print_colored("⚠️ MPS不可用，使用CPU", Colors.YELLOW)
            return 'cpu'
    else:
        return 'cpu'


def set_seed(seed: int = 42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(args):
    """训练模型"""
    from train import train_seq2seq, train_multitask
    
    set_seed(args.seed)
    
    # 处理设备
    if hasattr(args, 'device') and args.device:
        args.device = get_device_from_string(args.device)
    else:
        args.device = get_device_from_string('auto')
    
    print_colored(f"\n🚀 使用设备: {args.device.upper()}", Colors.GREEN)
    
    if args.model_type == 'seq2seq':
        train_seq2seq(args)
    else:
        train_multitask(args)


def predict_model(args):
    """使用模型进行预测"""
    from predict import Seq2SeqPredictor, MultiTaskPredictor
    
    # 处理设备
    if hasattr(args, 'device') and args.device:
        device = get_device_from_string(args.device)
    elif hasattr(args, 'cpu') and args.cpu:
        device = 'cpu'
    else:
        device = get_device_from_string('auto')
    
    print_colored(f"\n🔮 使用设备: {device.upper()}", Colors.GREEN)
    
    if args.model_type == 'seq2seq':
        predictor = Seq2SeqPredictor(
            model_path=args.model_path,
            vocab_path=args.vocab_path,
            device=device,
            max_len=args.max_len,
        )
    else:
        predictor = MultiTaskPredictor(
            model_path=args.model_path,
            vocab_path=args.vocab_path,
            device=device,
            max_len=args.max_len,
        )
    
    predictor.predict_file(args.input_path, args.output_path)


def evaluate_model(args):
    """评测模型"""
    from evaluate import evaluate_file, analyze_errors
    
    results = evaluate_file(args.pred_path, args.gold_path, args.result_output)
    
    if args.error_analysis:
        with open(args.pred_path, 'r', encoding='utf-8') as f:
            predictions = json.load(f)
        with open(args.gold_path, 'r', encoding='utf-8') as f:
            gold_labels = json.load(f)
        analyze_errors(predictions, gold_labels, args.error_output)
    
    return results


def run_all(args):
    """运行完整流程：训练 -> 预测 -> 评测"""
    print_colored("=" * 60, Colors.CYAN)
    print_colored("CCL2025 细粒度中文仇恨言论识别 - 完整流程", Colors.BOLD)
    print_colored("=" * 60, Colors.CYAN)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"checkpoints/{args.model_type}_{timestamp}"
    
    # 处理设备
    if hasattr(args, 'device') and args.device:
        device = get_device_from_string(args.device)
    else:
        device = get_device_from_string('auto')
    
    print_colored(f"\n🚀 使用设备: {device.upper()}", Colors.GREEN)
    
    # 1. 训练
    print_colored("\n[1/3] 训练模型...", Colors.YELLOW)
    train_args = argparse.Namespace(
        train_path=args.train_path,
        test_path=args.test_path,
        save_dir=save_dir,
        val_split=args.val_split,
        model_type=args.model_type,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        max_len=args.max_len,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        patience=args.patience,
        save_every=args.save_every,
        use_amp=args.use_amp,
        seed=args.seed,
        device=device,
    )
    train_model(train_args)
    
    # 2. 预测
    print_colored("\n[2/3] 进行预测...", Colors.YELLOW)
    pred_output = f"predictions_{timestamp}.json"
    predict_args = argparse.Namespace(
        model_path=os.path.join(save_dir, 'best_model.pt'),
        vocab_path=os.path.join(save_dir, 'vocab.json'),
        input_path=args.test_path,
        output_path=pred_output,
        model_type=args.model_type,
        max_len=args.max_len,
        device=device,
    )
    predict_model(predict_args)
    
    # 3. 评测（如果有标签）
    if args.gold_path:
        print_colored("\n[3/3] 评测结果...", Colors.YELLOW)
        eval_args = argparse.Namespace(
            pred_path=pred_output,
            gold_path=args.gold_path,
            result_output=f"eval_results_{timestamp}.json",
            error_analysis=True,
            error_output=f"error_analysis_{timestamp}.json",
        )
        results = evaluate_model(eval_args)
        
        print_colored("\n" + "=" * 60, Colors.CYAN)
        print_colored("✅ 完整流程执行完毕!", Colors.GREEN)
        print(f"📁 模型保存位置: {save_dir}")
        print(f"📄 预测结果: {pred_output}")
        print_colored(f"🎯 最终得分 (Avg F1): {results['avg_f1']:.4f}", Colors.BOLD)
        print_colored("=" * 60, Colors.CYAN)
    else:
        print_colored("\n✅ 完整流程执行完毕! (无评测，因为没有提供标准答案)", Colors.GREEN)
        print(f"📁 模型保存位置: {save_dir}")
        print(f"📄 预测结果: {pred_output}")


def quick_test(args):
    """快速测试：使用少量数据验证流程"""
    print_colored("=" * 60, Colors.CYAN)
    print_colored("🧪 快速测试模式 - 验证流程是否正常", Colors.BOLD)
    print_colored("=" * 60, Colors.CYAN)
    
    # 创建小型测试数据
    with open(args.train_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 只使用前100条
    test_data = data[:100]
    test_file = 'data/quick_test.json'
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    # 修改参数进行快速测试
    args.train_path = test_file
    args.epochs = 2
    args.batch_size = 8
    args.gold_path = test_file  # 使用训练数据作为标准答案
    
    run_all(args)
    
    # 清理临时文件
    os.remove(test_file)
    print_colored("\n✅ 快速测试完成!", Colors.GREEN)


def demo(args):
    """演示模式：交互式预测"""
    from predict import Seq2SeqPredictor
    
    if not os.path.exists(args.model_path):
        print_colored(f"❌ 错误: 模型文件不存在 - {args.model_path}", Colors.RED)
        print("请先训练模型: python main.py train")
        return
    
    # 处理设备
    if hasattr(args, 'device') and args.device:
        device = get_device_from_string(args.device)
    elif hasattr(args, 'cpu') and args.cpu:
        device = 'cpu'
    else:
        device = get_device_from_string('auto')
    
    predictor = Seq2SeqPredictor(
        model_path=args.model_path,
        vocab_path=args.vocab_path,
        device=device,
        max_len=args.max_len,
    )
    
    print_colored("=" * 60, Colors.CYAN)
    print_colored("🎮 交互式仇恨言论检测演示", Colors.BOLD)
    print_colored(f"📱 使用设备: {device.upper()}", Colors.GREEN)
    print("输入文本进行检测，输入 'quit' 退出")
    print_colored("=" * 60, Colors.CYAN)
    
    while True:
        text = input("\n📝 请输入文本: ").strip()
        if text.lower() == 'quit':
            print_colored("👋 再见!", Colors.YELLOW)
            break
        if not text:
            continue
        
        result = predictor.predict(text)
        print_colored(f"🔍 检测结果: {result}", Colors.GREEN)


def interactive_menu():
    """交互式主菜单"""
    print_banner()
    print_device_info()
    
    while True:
        print_colored("\n" + "=" * 50, Colors.CYAN)
        print_colored("📋 请选择操作:", Colors.BOLD)
        print("  [1] 🚀 快速测试 (验证环境)")
        print("  [2] 🎯 训练模型")
        print("  [3] 🔮 预测/推理")
        print("  [4] 📊 评测结果")
        print("  [5] ⚡ 完整流程 (训练+预测+评测)")
        print("  [6] 🎮 交互式演示")
        print("  [7] 🔄 半监督学习 (利用无标签数据)")
        print("  [8] ⚙️  查看/选择设备")
        print("  [0] 👋 退出")
        print_colored("=" * 50, Colors.CYAN)
        
        choice = input("\n请输入选项 [0-8]: ").strip()
        
        if choice == '0':
            print_colored("\n👋 感谢使用，再见!", Colors.YELLOW)
            break
        elif choice == '1':
            interactive_quick_test()
        elif choice == '2':
            interactive_train()
        elif choice == '3':
            interactive_predict()
        elif choice == '4':
            interactive_evaluate()
        elif choice == '5':
            interactive_run_all()
        elif choice == '6':
            interactive_demo()
        elif choice == '7':
            interactive_semi_supervised()
        elif choice == '8':
            select_device()
        else:
            print_colored("⚠️ 无效选项，请重新选择", Colors.RED)


def get_input_with_default(prompt: str, default: str) -> str:
    """获取用户输入，支持默认值"""
    user_input = input(f"{prompt} [{default}]: ").strip()
    return user_input if user_input else default


def interactive_quick_test():
    """交互式快速测试"""
    print_colored("\n🧪 快速测试配置", Colors.BOLD)
    
    device = select_device()
    model_type = get_input_with_default("模型类型 (seq2seq/multitask)", "seq2seq")
    
    args = argparse.Namespace(
        train_path='data/train.json',
        test_path='data/test1.json',
        model_type=model_type,
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        max_len=64,
        dropout=0.1,
        batch_size=16,
        epochs=2,
        lr=1e-3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        patience=10,
        save_every=5,
        use_amp=False,
        seed=42,
        device=device,
        val_split=0.1,
        gold_path=None,
    )
    
    quick_test(args)


def interactive_train():
    """交互式训练配置"""
    print_colored("\n🎯 训练配置", Colors.BOLD)
    
    device = select_device()
    
    print_colored("\n📝 请配置训练参数 (直接回车使用默认值):", Colors.YELLOW)
    
    # 网络架构说明
    print_colored("\n🧠 当前网络架构: TextCNN + Transformer", Colors.CYAN)
    print("   ├─ TextCNN编码器 - 多尺度卷积(2,3,4,5-gram)并行提取特征")
    print("   ├─ GPU高度并行 - 卷积操作无时序依赖")
    print("   ├─ Transformer解码器 - 自注意力+交叉注意力")
    print("   └─ Teacher Forcing训练 - 加速收敛")
    
    # 模型类型（任务类型）
    print_colored("\n📋 选择任务类型:", Colors.CYAN)
    print("  [1] seq2seq   - 序列到序列生成 (直接生成四元组，推荐)")
    print("  [2] multitask - 多任务分类 (分别预测各个元素)")
    
    task_choice = get_input_with_default("任务类型 (1=seq2seq, 2=multitask)", "1")
    if task_choice == "2" or task_choice.lower() == "multitask":
        model_type = "multitask"
    else:
        model_type = "seq2seq"
    print_colored(f"  ✅ 已选择: {model_type}", Colors.GREEN)
    
    train_path = get_input_with_default("训练数据路径", "data/train.json")
    save_dir = get_input_with_default("模型保存目录", "checkpoints")
    
    epochs = int(get_input_with_default("训练轮数", "100"))
    batch_size = int(get_input_with_default("批次大小", "32"))
    lr = float(get_input_with_default("学习率 (推荐5e-4)", "0.0005"))
    embed_dim = int(get_input_with_default("嵌入维度", "256"))
    hidden_dim = int(get_input_with_default("隐藏层维度 (FFN维度)", "1024"))
    num_layers = int(get_input_with_default("Decoder层数 (建议4-6)", "4"))
    dropout = float(get_input_with_default("Dropout率", "0.2"))
    
    # 早停设置
    use_early_stop = get_input_with_default("启用早停 (y/n)", "y")
    if use_early_stop.lower() == 'y':
        patience = int(get_input_with_default("早停耐心值 (连续多少轮无改善后停止)", "20"))
    else:
        patience = epochs + 100  # 设置一个很大的值，实际上禁用早停
        print_colored("  已禁用早停，将训练完整轮数", Colors.YELLOW)
    
    use_amp_input = get_input_with_default("使用混合精度训练 (y/n)", "n")
    use_amp = use_amp_input.lower() == 'y'
    
    args = argparse.Namespace(
        train_path=train_path,
        test_path='data/test1.json',
        save_dir=save_dir,
        val_split=0.1,
        model_type=model_type,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        max_len=128,
        dropout=dropout,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        patience=patience,  # 使用用户设置的patience值
        save_every=5,
        use_amp=use_amp,
        seed=42,
        device=device,
    )
    
    print_colored("\n🚀 开始训练...", Colors.GREEN)
    train_model(args)


def interactive_predict():
    """交互式预测配置"""
    print_colored("\n🔮 预测配置", Colors.BOLD)
    
    device = select_device()
    
    model_path = get_input_with_default("模型路径", "checkpoints/best_model.pt")
    vocab_path = get_input_with_default("词汇表路径", "checkpoints/vocab.json")
    input_path = get_input_with_default("输入文件路径", "data/test1.json")
    output_path = get_input_with_default("输出文件路径", "predictions.json")
    model_type = get_input_with_default("模型类型 (seq2seq/multitask)", "seq2seq")
    
    args = argparse.Namespace(
        model_path=model_path,
        vocab_path=vocab_path,
        input_path=input_path,
        output_path=output_path,
        model_type=model_type,
        max_len=128,
        device=device,
    )
    
    print_colored("\n🔮 开始预测...", Colors.GREEN)
    predict_model(args)


def interactive_evaluate():
    """交互式评测配置"""
    print_colored("\n📊 评测配置", Colors.BOLD)
    
    pred_path = get_input_with_default("预测结果路径", "predictions.json")
    gold_path = get_input_with_default("标准答案路径", "data/train.json")
    
    error_analysis_input = get_input_with_default("进行错误分析 (y/n)", "y")
    error_analysis = error_analysis_input.lower() == 'y'
    
    args = argparse.Namespace(
        pred_path=pred_path,
        gold_path=gold_path,
        result_output="eval_results.json",
        error_analysis=error_analysis,
        error_output="error_analysis.json" if error_analysis else None,
    )
    
    print_colored("\n📊 开始评测...", Colors.GREEN)
    evaluate_model(args)


def interactive_run_all():
    """交互式完整流程"""
    print_colored("\n⚡ 完整流程配置", Colors.BOLD)
    
    device = select_device()
    
    print_colored("\n📝 请配置参数 (直接回车使用默认值):", Colors.YELLOW)
    
    model_type = get_input_with_default("模型类型 (seq2seq/multitask)", "seq2seq")
    train_path = get_input_with_default("训练数据路径", "data/train.json")
    test_path = get_input_with_default("测试数据路径", "data/test1.json")
    
    has_gold = get_input_with_default("是否有标准答案用于评测 (y/n)", "n")
    gold_path = None
    if has_gold.lower() == 'y':
        gold_path = get_input_with_default("标准答案路径", "data/train.json")
    
    epochs = int(get_input_with_default("训练轮数", "50"))
    batch_size = int(get_input_with_default("批次大小", "32"))
    
    args = argparse.Namespace(
        train_path=train_path,
        test_path=test_path,
        gold_path=gold_path,
        val_split=0.1,
        model_type=model_type,
        embed_dim=256,
        hidden_dim=512,
        num_layers=4,
        max_len=128,
        dropout=0.1,
        batch_size=batch_size,
        epochs=epochs,
        lr=1e-3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        patience=10,
        save_every=5,
        use_amp=False,
        seed=42,
        device=device,
    )
    
    print_colored("\n⚡ 开始完整流程...", Colors.GREEN)
    run_all(args)


def interactive_semi_supervised():
    """交互式半监督学习配置"""
    print_colored("\n🔄 半监督学习配置", Colors.BOLD)
    
    print_colored("\n📚 半监督学习说明:", Colors.CYAN)
    print("   ├─ Self-Training: 用当前模型对无标签数据生成伪标签")
    print("   ├─ Confidence Filtering: 只保留高置信度的伪标签")
    print("   ├─ Curriculum Learning: 逐步降低置信度阈值")
    print("   └─ 适合数据量有限但有大量无标签数据的场景")
    
    print_colored("\n⚠️ 注意: 需要先有一个训练好的基础模型!", Colors.YELLOW)
    
    model_path = get_input_with_default("基础模型路径", "checkpoints/best_model.pt")
    vocab_path = get_input_with_default("词汇表路径", "checkpoints/vocab.json")
    
    # 检查文件是否存在
    if not os.path.exists(model_path):
        print_colored(f"❌ 模型文件不存在: {model_path}", Colors.RED)
        print_colored("   请先训练一个基础模型 (选项2)", Colors.YELLOW)
        return
    
    if not os.path.exists(vocab_path):
        print_colored(f"❌ 词汇表文件不存在: {vocab_path}", Colors.RED)
        return
    
    labeled_data = get_input_with_default("有标签数据路径", "data/train.json")
    unlabeled_data = get_input_with_default("无标签数据路径", "data/test1.json")
    save_dir = get_input_with_default("保存目录", "checkpoints_semi")
    
    device = select_device()
    
    print_colored("\n📝 半监督学习参数:", Colors.YELLOW)
    num_iterations = int(get_input_with_default("自训练迭代次数", "3"))
    epochs_per_iter = int(get_input_with_default("每次迭代训练轮数", "5"))
    initial_threshold = float(get_input_with_default("初始置信度阈值 (0-1)", "0.8"))
    final_threshold = float(get_input_with_default("最终置信度阈值 (0-1)", "0.5"))
    
    print_colored("\n🔄 开始半监督学习...", Colors.GREEN)
    print(f"   迭代次数: {num_iterations}")
    print(f"   置信度阈值: {initial_threshold} → {final_threshold}")
    
    try:
        from semi_supervised import SemiSupervisedTrainer, UnlabeledDataset
        from data_utils import Vocabulary, Seq2SeqDataset
        from model import Seq2SeqMLPModel
        from torch.utils.data import DataLoader
        
        # 加载词汇表和模型
        vocab = Vocabulary.load(vocab_path)
        
        checkpoint = torch.load(model_path, map_location=device)
        model = Seq2SeqMLPModel(
            vocab_size=len(vocab),
            embed_dim=256,
            num_decoder_layers=4,
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        print_colored(f"✅ 模型加载成功", Colors.GREEN)
        
        # 创建数据集
        labeled_dataset = Seq2SeqDataset(labeled_data, vocab)
        labeled_loader = DataLoader(labeled_dataset, batch_size=32, shuffle=True)
        print_colored(f"✅ 有标签数据: {len(labeled_dataset)} 条", Colors.GREEN)
        
        unlabeled_dataset = UnlabeledDataset(unlabeled_data, vocab)
        print_colored(f"✅ 无标签数据: {len(unlabeled_dataset)} 条", Colors.GREEN)
        
        # 创建训练器
        trainer = SemiSupervisedTrainer(
            model=model,
            vocab=vocab,
            labeled_loader=labeled_loader,
            unlabeled_dataset=unlabeled_dataset,
            device=device,
            confidence_threshold=initial_threshold,
        )
        
        # 迭代自训练
        model = trainer.iterative_self_training(
            num_iterations=num_iterations,
            epochs_per_iter=epochs_per_iter,
            initial_threshold=initial_threshold,
            final_threshold=final_threshold,
            save_dir=save_dir,
        )
        
        # 保存最终模型
        final_path = os.path.join(save_dir, 'semi_supervised_final.pt')
        torch.save({
            'model_state_dict': model.state_dict(),
        }, final_path)
        
        print_colored(f"\n✅ 半监督学习完成!", Colors.GREEN)
        print_colored(f"   最终模型: {final_path}", Colors.CYAN)
        
    except Exception as e:
        print_colored(f"\n❌ 半监督学习失败: {e}", Colors.RED)
        import traceback
        traceback.print_exc()


def interactive_demo():
    """交互式演示"""
    print_colored("\n🎮 演示模式配置", Colors.BOLD)
    
    model_path = get_input_with_default("模型路径", "checkpoints/best_model.pt")
    vocab_path = get_input_with_default("词汇表路径", "checkpoints/vocab.json")
    
    device = select_device()
    
    args = argparse.Namespace(
        model_path=model_path,
        vocab_path=vocab_path,
        max_len=128,
        device=device,
    )
    
    demo(args)


def main():
    parser = argparse.ArgumentParser(
        description='CCL2025 细粒度中文仇恨言论识别 - 基于FastText风格网络 (N-gram + 层次化池化)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 交互式运行（推荐新手）
    python main.py
    
    # 快速测试
    python main.py quick_test --device cuda
    
    # 训练Seq2Seq模型
    python main.py train --model_type seq2seq --epochs 50 --device cuda
    
    # 使用MPS (Apple Silicon)训练
    python main.py train --model_type seq2seq --device mps
    
    # 预测
    python main.py predict --model_path checkpoints/best_model.pt --input_path data/test1.json --device cuda
    
    # 评测
    python main.py evaluate --pred_path predictions.json --gold_path data/train.json
    
    # 完整流程
    python main.py run_all --model_type seq2seq --device auto
    
    # 交互式演示
    python main.py demo --model_path checkpoints/best_model.pt
    
设备选项:
    auto  - 自动选择最佳设备 (推荐)
    cpu   - 使用CPU
    cuda  - 使用NVIDIA GPU
    mps   - 使用Apple Silicon GPU
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 通用设备参数
    device_help = '计算设备: auto(自动), cpu, cuda, mps'
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--train_path', type=str, default='data/train.json')
    train_parser.add_argument('--test_path', type=str, default='data/test1.json')
    train_parser.add_argument('--save_dir', type=str, default='checkpoints')
    train_parser.add_argument('--val_split', type=float, default=0.1)
    train_parser.add_argument('--model_type', type=str, default='seq2seq', choices=['seq2seq', 'multitask'])
    train_parser.add_argument('--embed_dim', type=int, default=256)
    train_parser.add_argument('--hidden_dim', type=int, default=512)
    train_parser.add_argument('--num_layers', type=int, default=4)
    train_parser.add_argument('--max_len', type=int, default=128)
    train_parser.add_argument('--dropout', type=float, default=0.1)
    train_parser.add_argument('--batch_size', type=int, default=32)
    train_parser.add_argument('--epochs', type=int, default=50)
    train_parser.add_argument('--lr', type=float, default=1e-3)
    train_parser.add_argument('--weight_decay', type=float, default=0.01)
    train_parser.add_argument('--warmup_ratio', type=float, default=0.1)
    train_parser.add_argument('--max_grad_norm', type=float, default=1.0)
    train_parser.add_argument('--patience', type=int, default=10, help='早停耐心值，连续多少轮无改善后停止')
    train_parser.add_argument('--save_every', type=int, default=5)
    train_parser.add_argument('--use_amp', action='store_true')
    train_parser.add_argument('--seed', type=int, default=42)
    train_parser.add_argument('--device', type=str, default='auto', help=device_help)
    
    # 预测命令
    predict_parser = subparsers.add_parser('predict', help='使用模型预测')
    predict_parser.add_argument('--model_path', type=str, required=True)
    predict_parser.add_argument('--vocab_path', type=str, default=None)
    predict_parser.add_argument('--input_path', type=str, required=True)
    predict_parser.add_argument('--output_path', type=str, default='predictions.json')
    predict_parser.add_argument('--model_type', type=str, default='seq2seq', choices=['seq2seq', 'multitask'])
    predict_parser.add_argument('--max_len', type=int, default=128)
    predict_parser.add_argument('--device', type=str, default='auto', help=device_help)
    
    # 评测命令
    eval_parser = subparsers.add_parser('evaluate', help='评测预测结果')
    eval_parser.add_argument('--pred_path', type=str, required=True)
    eval_parser.add_argument('--gold_path', type=str, required=True)
    eval_parser.add_argument('--result_output', type=str, default=None)
    eval_parser.add_argument('--error_analysis', action='store_true')
    eval_parser.add_argument('--error_output', type=str, default=None)
    
    # 完整流程命令
    run_all_parser = subparsers.add_parser('run_all', help='运行完整流程')
    run_all_parser.add_argument('--train_path', type=str, default='data/train.json')
    run_all_parser.add_argument('--test_path', type=str, default='data/test1.json')
    run_all_parser.add_argument('--gold_path', type=str, default=None)
    run_all_parser.add_argument('--val_split', type=float, default=0.1)
    run_all_parser.add_argument('--model_type', type=str, default='seq2seq', choices=['seq2seq', 'multitask'])
    run_all_parser.add_argument('--embed_dim', type=int, default=256)
    run_all_parser.add_argument('--hidden_dim', type=int, default=512)
    run_all_parser.add_argument('--num_layers', type=int, default=4)
    run_all_parser.add_argument('--max_len', type=int, default=128)
    run_all_parser.add_argument('--dropout', type=float, default=0.1)
    run_all_parser.add_argument('--batch_size', type=int, default=32)
    run_all_parser.add_argument('--epochs', type=int, default=50)
    run_all_parser.add_argument('--lr', type=float, default=1e-3)
    run_all_parser.add_argument('--weight_decay', type=float, default=0.01)
    run_all_parser.add_argument('--warmup_ratio', type=float, default=0.1)
    run_all_parser.add_argument('--max_grad_norm', type=float, default=1.0)
    run_all_parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    run_all_parser.add_argument('--save_every', type=int, default=5)
    run_all_parser.add_argument('--use_amp', action='store_true')
    run_all_parser.add_argument('--seed', type=int, default=42)
    run_all_parser.add_argument('--device', type=str, default='auto', help=device_help)
    
    # 快速测试命令
    quick_test_parser = subparsers.add_parser('quick_test', help='快速测试')
    quick_test_parser.add_argument('--train_path', type=str, default='data/train.json')
    quick_test_parser.add_argument('--test_path', type=str, default='data/test1.json')
    quick_test_parser.add_argument('--model_type', type=str, default='seq2seq')
    quick_test_parser.add_argument('--embed_dim', type=int, default=128)
    quick_test_parser.add_argument('--hidden_dim', type=int, default=256)
    quick_test_parser.add_argument('--num_layers', type=int, default=2)
    quick_test_parser.add_argument('--max_len', type=int, default=64)
    quick_test_parser.add_argument('--dropout', type=float, default=0.1)
    quick_test_parser.add_argument('--batch_size', type=int, default=16)
    quick_test_parser.add_argument('--epochs', type=int, default=2)
    quick_test_parser.add_argument('--lr', type=float, default=1e-3)
    quick_test_parser.add_argument('--weight_decay', type=float, default=0.01)
    quick_test_parser.add_argument('--warmup_ratio', type=float, default=0.1)
    quick_test_parser.add_argument('--max_grad_norm', type=float, default=1.0)
    quick_test_parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    quick_test_parser.add_argument('--save_every', type=int, default=5)
    quick_test_parser.add_argument('--use_amp', action='store_true')
    quick_test_parser.add_argument('--seed', type=int, default=42)
    quick_test_parser.add_argument('--device', type=str, default='auto', help=device_help)
    quick_test_parser.add_argument('--val_split', type=float, default=0.1)
    quick_test_parser.add_argument('--gold_path', type=str, default=None)
    
    # 演示命令
    demo_parser = subparsers.add_parser('demo', help='交互式演示')
    demo_parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pt')
    demo_parser.add_argument('--vocab_path', type=str, default='checkpoints/vocab.json')
    demo_parser.add_argument('--max_len', type=int, default=128)
    demo_parser.add_argument('--device', type=str, default='auto', help=device_help)
    
    args = parser.parse_args()
    
    # 如果没有命令，进入交互式菜单
    if args.command is None:
        interactive_menu()
        return
    
    # 处理vocab_path
    if hasattr(args, 'vocab_path') and args.vocab_path is None and hasattr(args, 'model_path'):
        # 自动推断vocab路径
        model_dir = os.path.dirname(args.model_path)
        args.vocab_path = os.path.join(model_dir, 'vocab.json')
    
    # 执行命令
    if args.command == 'train':
        train_model(args)
    elif args.command == 'predict':
        predict_model(args)
    elif args.command == 'evaluate':
        evaluate_model(args)
    elif args.command == 'run_all':
        run_all(args)
    elif args.command == 'quick_test':
        quick_test(args)
    elif args.command == 'demo':
        demo(args)


if __name__ == '__main__':
    main()
