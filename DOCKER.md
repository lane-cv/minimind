# MiniMind Docker 使用指南

## 前置要求

- Docker >= 20.10
- Docker Compose V2
- NVIDIA Container Toolkit（GPU 支持）
- NVIDIA 驱动已安装

### 安装 NVIDIA Container Toolkit

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

验证 GPU 是否可用：

```bash
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

---

## 构建镜像

```bash
docker compose build
```

如果只需要构建某个服务（所有服务共享同一镜像）：

```bash
docker compose build train
```

---

## 服务说明

| 服务名 | 用途 | 端口 | Profile |
|--------|------|------|---------|
| `train` | 预训练 | - | train |
| `sft` | SFT 监督微调 | - | sft |
| `eval` | CLI 交互推理 | - | eval |
| `api` | OpenAI 兼容 API 服务 | 8998 | api |
| `webui` | Streamlit Web 界面 | 8501 | webui |

---

## 常用操作

### 1. 预训练

```bash
# 启动预训练
docker compose --profile train up train

# 后台运行
docker compose --profile train up -d train

# 查看训练日志
docker compose --profile train logs -f train

# 停止训练
docker compose --profile train down
```

### 2. SFT 微调

```bash
docker compose --profile sft up sft
```

### 3. 多卡分布式训练

覆盖默认命令，使用 `torchrun`：

```bash
# 4 卡预训练
docker compose --profile train run --rm train \
  torchrun --nproc_per_node 4 train_pretrain.py

# 4 卡 SFT
docker compose --profile sft run --rm sft \
  torchrun --nproc_per_node 4 train_full_sft.py
```

### 4. CLI 推理

```bash
# 使用本地训练的权重
docker compose --profile eval run --rm eval

# 使用 Transformers 格式模型（先下载到 ./minimind-3）
docker compose --profile eval run --rm eval \
  python eval_llm.py --load_from ./minimind-3
```

### 5. 启动 API 服务

```bash
# 前台启动
docker compose --profile api up api

# 后台启动
docker compose --profile api up -d api

# 测试 API
curl http://localhost:8998/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimind",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": false
  }'

# 停止
docker compose --profile api down
```

### 6. 启动 WebUI

```bash
docker compose --profile webui up webui

# 浏览器访问 http://localhost:8501
```

### 7. 同时启动 API + WebUI

```bash
docker compose --profile api --profile webui up -d
```

---

## 其他训练任务

使用 `docker compose run` 运行其他训练脚本：

```bash
# LoRA 微调
docker compose --profile train run --rm train python train_lora.py

# DPO 训练
docker compose --profile train run --rm train python train_dpo.py

# GRPO 训练
docker compose --profile train run --rm train python train_grpo.py

# PPO 训练
docker compose --profile train run --rm train python train_ppo.py

# Agent RL 训练
docker compose --profile train run --rm train python train_agent.py

# 模型蒸馏
docker compose --profile train run --rm train python train_distillation.py
```

---

## 数据集准备

数据集文件需放置在 `./dataset/` 目录下：

```bash
# 方式一：手动下载并放入 dataset 目录
# 从 https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files 下载

# 方式二：使用 modelscope CLI 下载
docker compose --profile train run --rm train \
  bash -c "pip install modelscope && modelscope download --dataset gongjy/minimind_dataset --local_dir /app/dataset"
```

如果外部数据集已挂载在 `/mnt/data0/nanlab/Datasets/minimind_dataset/`，容器内可通过 `/data/minimind_dataset/` 访问。

---

## 模型下载

```bash
# 下载预训练模型到本地 ./minimind-3 目录
docker compose --profile eval run --rm eval \
  bash -c "pip install modelscope && modelscope download --model gongjy/minimind-3 --local_dir /app/minimind-3"
```

---

## 数据卷说明

| 本地路径 | 容器路径 | 用途 |
|----------|----------|------|
| `./dataset` | `/app/dataset` | 训练数据 |
| `./out` | `/app/out` | 模型权重输出 |
| `./checkpoints` | `/app/checkpoints` | 训练检查点 |
| `./model` | `/app/model` | 分词器和模型定义 |
| `./minimind-3` | `/app/minimind-3` | Transformers 格式预训练模型 |
| `/mnt/data0/nanlab/Datasets/minimind_dataset` | `/data/minimind_dataset` | 外部数据集 |

---

## 常见问题

### GPU 不可用

确保安装了 NVIDIA Container Toolkit 并重启了 Docker：

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 共享内存不足（训练时报错）

`docker-compose.yml` 已配置 `shm_size: '16g'` 和 `ipc: host`。如仍不足，可修改 `shm_size` 值。

### 从检查点恢复训练

```bash
docker compose --profile train run --rm train \
  python train_pretrain.py --from_resume 1
```

### 查看容器 GPU 使用

```bash
docker exec minimind-train nvidia-smi
```
