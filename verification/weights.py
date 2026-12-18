"""A 导出和 D 映射前共用同一套源参数摘要算法。"""

import hashlib


def fingerprint(state):
    """摘要基于转换前的模型参数，不依赖文件名、压缩格式或字典插入顺序。"""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(f"{name}:{value.dtype}:{value.shape}:".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()
