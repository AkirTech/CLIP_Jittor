# Jittor 本机编译排查

以下记录只针对初始化时的 Linux x86-64、Python 3.11、Jittor 1.3.11.0 临时环境。优先尝试 README 的标准安装；若能正常导入，不必修改。以下改动均不应写入系统 Python。

## 找不到 python3.11-config

检查与当前解释器匹配的开发文件是否存在。若虚拟环境未提供脚本，而基础解释器中存在：

```bash
export python_config_path="$(python -c 'import sys;print(sys.base_prefix)')/bin/python3.11-config"
"$python_config_path" --includes
```

如果文件不存在，先为当前 Python 安装匹配的开发头文件。

## GCC 15/16 下的 C++ 编译问题

本机 GCC 16 报 `uint8_t does not name a type`，补头后 GCC 15/16 均在 `StackVector` 的 `self->at(index)` 处失败。下面是**仅在独立测试环境**用过的 CPU 排查步骤，并非项目模型的一部分：

1. 指定已安装的编译器并补充头文件。以下配置仅用于 CPU 测试，重新开终端后失效：

   ```bash
   export cc_path=/usr/bin/g++-15
   export cc_flags=' -includecstdint -includecstdlib -includealgorithm -includelimits '
   export use_mkl=0 nvcc_path=""
   ```

2. 如果仍报 `StackVector ... has no member named at`，优先换组内已验证的工具链。若需复现本机临时修正，在专用虚拟环境内定位头文件：

   ```bash
   python -c 'import importlib.util as u; from pathlib import Path; print(Path(u.find_spec("jittor").origin).parent / "src/misc/stack_vector.h")'
   ```

   核对该版本结构体拥有数组成员 `a`，但没有 `at` 成员。备份头文件后将迭代器中唯一的 `return self->at(index);` 改成 `return self->a[index];`。这会改动该虚拟环境的第三方源码，重建环境会丢失；若正式实验使用，应在迁移记录中列明。

3. 运行 `python -m unittest discover -s tests -v`。若首次编译提示 `jit_utils updated, please rerun`，再执行一次。通过算子测试不代表完整模型或 GPU 可用。
