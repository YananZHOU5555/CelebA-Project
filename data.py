# data.py - CelebA 数据加载器（无缓存版本）
"""
特性：
1. 每次从磁盘重新加载（无缓存）
2. 路径自动检测
3. 支持调试模式（子集采样）
4. 显示加载进度
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# 导入超参数
from HYPERPARAMETERS import HYPERPARAMETERS, SEED, DEVICE

warnings.filterwarnings("ignore")

# 设定随机种子
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================================
# 1. 路径自动检测
# ============================================================================
def find_celeba_root():
    """自动检测 CelebA 数据集路径"""
    possible_paths = [
        "/root/autodl-tmp/CelebA_Project/data",
        "/root/autodl-tmp/data/CelebA",
        "./data/CelebA",
        "../data/CelebA",
        "./celeba_dataset/CelebA",
        "../celeba_dataset/CelebA",
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✅ 找到 CelebA 数据集: {path}")
            return path
    
    raise FileNotFoundError(
        f"❌ 未找到 CelebA 数据集！\n"
        f"请检查以下路径是否存在:\n" + 
        "\n".join([f"  - {p}" for p in possible_paths])
    )

CELEBA_ROOT = find_celeba_root()

# 智能路径检测
IMG_DIR = os.path.join(CELEBA_ROOT, "Img/img_align_celeba_png.7z/img_align_celeba_png")
if not os.path.exists(IMG_DIR):
    IMG_DIR = os.path.join(CELEBA_ROOT, "img_align_celeba")
if not os.path.exists(IMG_DIR):
    IMG_DIR = os.path.join(CELEBA_ROOT, "Img/img_align_celeba")

ATTR_FILE = os.path.join(CELEBA_ROOT, "Anno/list_attr_celeba.txt")
if not os.path.exists(ATTR_FILE):
    ATTR_FILE = os.path.join(CELEBA_ROOT, "list_attr_celeba.txt")

SPLIT_FILE = os.path.join(CELEBA_ROOT, "Eval/list_eval_partition.txt")
if not os.path.exists(SPLIT_FILE):
    SPLIT_FILE = os.path.join(CELEBA_ROOT, "list_eval_partition.txt")

print(f"📂 图像目录: {IMG_DIR}")
print(f"📂 属性文件: {ATTR_FILE}")
print(f"📂 划分文件: {SPLIT_FILE}")

# 验证路径存在
if not os.path.exists(IMG_DIR):
    raise FileNotFoundError(f"图像目录不存在: {IMG_DIR}")
if not os.path.exists(ATTR_FILE):
    raise FileNotFoundError(f"属性文件不存在: {ATTR_FILE}")
if not os.path.exists(SPLIT_FILE):
    raise FileNotFoundError(f"划分文件不存在: {SPLIT_FILE}")

# ============================================================================
# 2. 任务配置
# ============================================================================
TARGET_ATTR = "Smiling"
SENSITIVE_ATTR = "Male"
SENSITIVE_COLUMN = "sex"

A_PRIVILEGED = 1
A_UNPRIVILEGED = 0

ATTRIBUTES = [
    "5_o_Clock_Shadow","Arched_Eyebrows","Attractive","Bags_Under_Eyes","Bald",
    "Bangs","Big_Lips","Big_Nose","Black_Hair","Blond_Hair","Blurry","Brown_Hair",
    "Bushy_Eyebrows","Chubby","Double_Chin","Eyeglasses","Goatee","Gray_Hair",
    "Heavy_Makeup","High_Cheekbones","Male","Mouth_Slightly_Open","Mustache",
    "Narrow_Eyes","No_Beard","Oval_Face","Pale_Skin","Pointy_Nose",
    "Receding_Hairline","Rosy_Cheeks","Sideburns","Smiling","Straight_Hair",
    "Wavy_Hair","Wearing_Earrings","Wearing_Hat","Wearing_Lipstick",
    "Wearing_Necklace","Wearing_Necktie","Young"
]

TARGET_INDEX = ATTRIBUTES.index(TARGET_ATTR)
SENSITIVE_INDEX = ATTRIBUTES.index(SENSITIVE_ATTR)

# ============================================================================
# 3. 图像预处理
# ============================================================================
transform = transforms.Compose([
    transforms.CenterCrop(178),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================================================
# 4. 数据加载函数（无缓存）
# ============================================================================
def load_celeba_metadata():
    """读取标注文件并生成 DataFrame"""
    print("📖 正在加载 CelebA 元数据...")
    
    # 读取属性
    attr_df = pd.read_csv(ATTR_FILE, sep=r'\s+', skiprows=1)
    
    # 读取划分
    split_df = pd.read_csv(SPLIT_FILE, sep=r'\s+', header=None, names=['img', 'split'])
    split_df.set_index('img', inplace=True)
    
    # 合并
    full_df = attr_df.join(split_df)
    
    # 处理标签：从 {-1, 1} 映射到 {0, 1}
    full_df['income'] = (full_df[TARGET_ATTR] == 1).astype(int)
    full_df['sex'] = (full_df[SENSITIVE_ATTR] == 1).astype(int)
    
    # 提取训练、测试集
    train_meta = full_df[full_df['split'] == 0].copy()
    test_meta = full_df[full_df['split'] == 2].copy()
    
    print(f"✅ 元数据加载完成")
    return train_meta, test_meta

def get_image_tensor(img_name_list, desc="加载图像"):
    """
    从磁盘加载图像为 Tensor（每次重新加载，无缓存）
    """
    print(f"🖼️  正在加载 {len(img_name_list)} 张图像...")
    tensors = []
    
    for name in tqdm(img_name_list, desc=desc):
        # 尝试 .png 和 .jpg 两种格式
        name_png = name.replace(".jpg", ".png")
        img_path = os.path.join(IMG_DIR, name_png)
        
        if not os.path.exists(img_path):
            img_path = os.path.join(IMG_DIR, name)
        
        try:
            img = Image.open(img_path).convert("RGB")
            tensors.append(transform(img))
        except FileNotFoundError:
            # 尝试不替换扩展名
            try:
                img_path_original = os.path.join(IMG_DIR, name)
                img = Image.open(img_path_original).convert("RGB")
                tensors.append(transform(img))
            except:
                print(f"⚠️  警告: 找不到图像 {name}，已跳过")
                continue
    
    return torch.stack(tensors)

# ============================================================================
# 5. 数据加载（每次重新加载）
# ============================================================================
print("\n" + "="*60)
print("开始加载 CelebA 数据集（无缓存模式）")
print("="*60)

# 加载元数据
train_df, test_df = load_celeba_metadata()

print(f"\n原始训练集大小: {len(train_df)}")
print(f"原始测试集大小: {len(test_df)}")

# 支持子集采样（快速测试）
USE_SUBSET = HYPERPARAMETERS.get('USE_SUBSET', False)
SUBSET_SIZE = HYPERPARAMETERS.get('SUBSET_SIZE', 10000)

if USE_SUBSET:
    print(f"\n⚡ 快速测试模式：使用 {SUBSET_SIZE} 个训练样本")
    train_df = train_df.sample(n=min(SUBSET_SIZE, len(train_df)), random_state=SEED)
    test_df = test_df.sample(n=min(SUBSET_SIZE//5, len(test_df)), random_state=SEED)
    print(f"采样后训练集: {len(train_df)}, 测试集: {len(test_df)}")

# 加载图像 Tensor（无缓存）
X_train_tensor = get_image_tensor(train_df.index.tolist(), "训练集")
y_train_tensor = torch.tensor(train_df['income'].values, dtype=torch.long)
sex_train_tensor = train_df['sex'].values

X_test_tensor = get_image_tensor(test_df.index.tolist(), "测试集")
y_test_tensor = torch.tensor(test_df['income'].values, dtype=torch.long)
sex_test_tensor = torch.tensor(test_df['sex'].values, dtype=torch.long)

# 创建测试加载器
test_dataset = TensorDataset(X_test_tensor, y_test_tensor, sex_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=HYPERPARAMETERS['BATCH_SIZE'], shuffle=False)

# ============================================================================
# 6. Dirichlet Non-IID 数据划分
# ============================================================================
def create_client_data_dict(X_tensor, y_tensor, sex_array, num_clients, alpha):
    """使用 Dirichlet 分布进行 Non-IID 划分"""
    client_data_dict = {i: {"X": [], "y": [], "sensitive": []} for i in range(num_clients)}
    
    # 分别对敏感群体进行划分
    for group_val in [A_PRIVILEGED, A_UNPRIVILEGED]:
        indices = np.where(sex_array == group_val)[0]
        np.random.shuffle(indices)
        
        # Dirichlet 采样比例
        proportions = np.random.dirichlet([alpha] * num_clients)
        proportions = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]
        
        # 分配索引
        splits = np.split(indices, proportions)
        for i in range(num_clients):
            if len(splits[i]) > 0:  # 确保不为空
                client_data_dict[i]["X"].append(X_tensor[splits[i]])
                client_data_dict[i]["y"].append(y_tensor[splits[i]])
                client_data_dict[i]["sensitive"].append(np.full(len(splits[i]), group_val))
    
    # 合并每个客户端的数据
    for i in range(num_clients):
        if len(client_data_dict[i]["X"]) > 0:
            client_data_dict[i]["X"] = torch.cat(client_data_dict[i]["X"])
            client_data_dict[i]["y"] = torch.cat(client_data_dict[i]["y"])
            client_data_dict[i]["sensitive"] = np.concatenate(client_data_dict[i]["sensitive"])
    
    return client_data_dict

# 执行划分
ALPHA = HYPERPARAMETERS.get('ALPHA_DIRICHLET', [0.5])[0]
NUM_CLIENTS = HYPERPARAMETERS['NUM_CLIENTS']

client_data_dict = create_client_data_dict(
    X_train_tensor, y_train_tensor, sex_train_tensor, NUM_CLIENTS, ALPHA
)

# ============================================================================
# 7. 兼容性变量
# ============================================================================
X_train = X_train_tensor
y_train = y_train_tensor
X_test = X_test_tensor
y_test = y_test_tensor
sex_test = sex_test_tensor

# 生成 server_df（服务器参考数据集）
server_df = train_df.sample(frac=HYPERPARAMETERS.get('SERVER_DATA_RATIO', 0.05), random_state=SEED)

# 空占位变量
numerical_columns = []
categorical_columns = []
scaler = None
label_encoders = {}

print(f"\n✅ CelebA 联邦学习数据准备就绪！")
print(f"训练样本总数: {len(X_train_tensor)}, 测试样本总数: {len(X_test_tensor)}")
print(f"客户端数量: {NUM_CLIENTS}")
print(f"服务器参考数据: {len(server_df)} 样本")
print("="*60 + "\n")