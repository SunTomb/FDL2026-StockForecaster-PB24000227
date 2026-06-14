#!/bin/bash
# FDL2026 服务器环境初始化脚本
# 在 Tang-1-Wu 或 Song-1-Wu 上运行

set -e

CONDA_PATH="/NAS/yesh/miniconda3"
ENV_NAME="fdl"
PROJECT_DIR="/NAS/yesh/FDL"

echo "=== FDL2026 环境初始化 ==="

# 1. 初始化 conda
echo "[1/5] 初始化 Conda..."
source "${CONDA_PATH}/bin/activate"

# 2. 创建环境（如果不存在）
if conda env list | grep -q "${ENV_NAME}"; then
    echo "[2/5] 环境 ${ENV_NAME} 已存在，跳过创建"
else
    echo "[2/5] 创建 Conda 环境: ${ENV_NAME}"
    conda create -n ${ENV_NAME} python=3.10 -y
fi

# 3. 激活环境
echo "[3/5] 激活环境..."
conda activate ${ENV_NAME}

# 4. 安装依赖
echo "[4/5] 安装 Python 依赖..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r ${PROJECT_DIR}/requirements.txt

# 5. 验证
echo "[5/5] 验证安装..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
import pandas; print(f'pandas: {pandas.__version__}')
import transformers; print(f'transformers: {transformers.__version__}')
print('All dependencies OK!')
"

echo "=== 环境初始化完成 ==="
echo "使用: source ${CONDA_PATH}/bin/activate ${ENV_NAME}"
echo "项目目录: ${PROJECT_DIR}"
