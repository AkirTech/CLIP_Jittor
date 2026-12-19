import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

# 原始模型权重路径
path = Path("weights/ViT-B-32.pt")

# OpenAI 官方权重的 SHA256 校验值
expected = (
    "40d365715913c9da98579312b702a82c"
    "18be219cc2a73407c4526f58eba950af"
)

# 检查文件完整性
with path.open("rb") as f:
    actual = hashlib.file_digest(f, "sha256").hexdigest()

if actual != expected:
    raise ValueError("模型文件校验失败，请检查下载文件")

print("模型权重校验成功！")

# 加载原始 TorchScript 模型
with path.open("rb") as f:
    model = torch.jit.load(f, map_location="cpu")

print("原始模型加载成功！")

# 提取模型参数
state = model.state_dict()

# 移除不属于网络权重的元数据
for key in ["input_resolution", "context_length", "vocab_size"]:
    state.pop(key, None)

# 转换为 safetensors 格式
save_file(
    {k: v.contiguous() for k, v in state.items()},
    "weights/openai.safetensors"
)

print("模型权重转换成功！")
print("保存位置：weights/openai.safetensors")