"""
预训练中文词汇表
包含常见汉字、标点符号、特殊字符以及仇恨言论领域相关词汇
用于避免未登录词问题（OOV）
"""

# 特殊标记
SPECIAL_TOKENS = ['<PAD>', '<UNK>', '<BOS>', '<EOS>', '[SEP]', '[END]', 'NULL']

# 常用标点符号
PUNCTUATION = list('，。！？、；：“”‘’【】（）《》—…·~@#$%^&*+-=|\\/<>[]{}().,!?;:')

# 数字和英文字母
DIGITS = list('0123456789')
LETTERS = list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')

# 常用汉字（精选高频字，适中规模）
COMMON_CHINESE_CHARS = (
    "的一是不了在人有我他这个们中来上大为和国地到以说时要就出会可也你对生能而子那得于着下自之年过发后作里家" \
    "多去长进成同与还把好当想所部次心意被样至更总没实使工定全者社正明本今新等应现高市通其主表品加知理法" \
    "如内气情事些看小回报打第先动位本给问明行关平从化所但每现以解种面门十月日水火木金土人女力刀口用心外" \
    "目手足天年月上下左右前后里自头身面问题正确错误选择判断填空简答论述分析计算证明推理归纳演绎比较对照综合" \
    "看听说读写想记忆理解分析应用评价创造知道了解认识掌握运用能够会知识技能方法态度习惯感情思想"
)

# 仇恨言论领域专用词汇（字符级覆盖）
HATE_SPEECH_VOCAB = (
    "仇恨歧视偏见攻击辱骂侮辱诽谤诋毁嘲讽讥讽讽刺挖苦贬低羞辱蔑视轻蔑鄙视嫌弃厌恶排斥抵制抗拒反对敌视" \
    "种族性别地域黑同性恋恐同反同双性恋跨性别酷儿变性同志少数民族" \
    "黑人白人黄种人亚洲非洲欧洲美国日本韩国外国老外洋人华人华侨华裔" \
    "男人女人男性女性男生女生男孩女孩先生女士太太小姐大爷大妈老头老太婆爷们娘们" \
    "北方南方东北河南四川广东上海北京本地外地农村城里农民工" \
    "穷人富人穷鬼富豪土豪暴发户乞丐流浪汉难民移民" \
    "老年中年年轻小孩儿童老人青年少年成年人未成年残疾智障" \
    "胖瘦矮丑颜值低傻逼蠢货笨蛋白痴脑残弱智神经病疯子变态恶心垃圾废物渣人败类贱人婊子滚蛋滚开闭嘴去死该死"
)

# 网络用语和拟声
INTERNET_SLANG = (
    "呵呵哈哈嘿嘿嘻嘻哼哼哦噢唉啊喂嗯吧呀哇呢嘛咧啦咯嘞牛逼厉害弱鸡垃圾辣鸡绝绝子YYDS离谱绷不住无语子破防"
)

def get_pretrained_chars():
    """获取预训练字符集合"""
    all_chars = set()
    
    # 添加特殊标记
    for token in SPECIAL_TOKENS:
        all_chars.add(token)
    
    # 添加标点符号
    for char in PUNCTUATION:
        all_chars.add(char)
    
    # 添加数字和字母
    for char in DIGITS:
        all_chars.add(char)
    for char in LETTERS:
        all_chars.add(char)
    
    # 添加常用汉字
    for char in COMMON_CHINESE_CHARS:
        all_chars.add(char)
    
    # 添加仇恨言论领域词汇字符
    for char in HATE_SPEECH_VOCAB:
        all_chars.add(char)
    
    # 添加网络用语字符
    for char in INTERNET_SLANG:
        all_chars.add(char)
    
    return all_chars


def build_pretrained_vocab():
    """构建预训练词汇表（字符级）"""
    char2idx = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3}
    idx2char = {0: '<PAD>', 1: '<UNK>', 2: '<BOS>', 3: '<EOS>'}
    
    # 获取所有预定义字符
    pretrained_chars = get_pretrained_chars()
    
    # 移除已存在的特殊标记（避免重复）
    for tok in ['<PAD>', '<UNK>', '<BOS>', '<EOS>']:
        if tok in pretrained_chars:
            pretrained_chars.remove(tok)
    
    # 添加到词汇表
    for char in sorted(pretrained_chars):
        idx = len(char2idx)
        char2idx[char] = idx
        idx2char[idx] = char
    
    return char2idx, idx2char


def get_vocab_size():
    """获取预训练词汇表大小"""
    char2idx, _ = build_pretrained_vocab()
    return len(char2idx)


if __name__ == '__main__':
    # 简单测试
    char2idx, idx2char = build_pretrained_vocab()
    print(f"预训练词汇表大小: {len(char2idx)}")
    sample = ['的', '是', '仇', '恨', '黑', '人', '女', 'Q']
    print("示例字符存在性:")
    for c in sample:
        print(f"  {c}: {'✓' if c in char2idx else '✗'}")
