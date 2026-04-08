# llama.cpp + zipserv

## Usage
```bash
git clone https://github.com/moxljk/zipped-llama.cpp.git --recursive
```

## Overview
这个工作区包含 4 个主要目录：

- `llama.cpp/`
  - 集成了 `QWEN3ZIP` 和 `GGML_OP_MUL_MAT_ZIPSERV` 的 llama.cpp。
- `zipserv/`
  - 独立的 zipserv CUDA 库项目。
  - 当前 llama.cpp 通过外部头文件和动态库链接使用它，不搬运核心代码。
- `gguf-zipserv/`
  - 把普通 GGUF 转成 zipserv GGUF 的小工具。
- `gguf/`
  - 放原始 GGUF文件 和转换后的 zipserv GGUF文件。

## 当前支持范围

- 当前已经实现并验证的是：`qwen3 -> qwen3zip`
- 当前只压缩 transformer block 内的这些 `weight`：
  - `attn_q.weight`
  - `attn_k.weight`
  - `attn_v.weight`
  - `attn_output.weight`
  - `ffn_gate.weight`
  - `ffn_down.weight`
  - `ffn_up.weight`
- `output.weight` 仍然保持普通 dense

## 快速开始
### 1. 先编译 zipserv

在编译 llama.cpp 之前，先把 zipserv 的 CUDA 库编出来：

```bash
cd zipserv
source Init.sh
cd build
make
```

当前 llama.cpp 使用的是：

- 头文件：`zipserv/build/L_API.cuh`
- 动态库：`zipserv/build/libL_API.so`

### 2. 用 gguf-zipserv 转换 GGUF

工具入口在：`gguf-zipserv/convert_gguf_to_zipserv.py`

最基本的转换命令：
```bash
python convert_gguf_to_zipserv.py \
  ../gguf/Qwen3-0.6B-BF16.gguf \
  ../gguf/Qwen3-0.6B-BF16-zipserv.gguf
```

常用可选参数：

- `--start-exp`
  - 传给 `compress.compress()` 的 `start_exp`
- `--dry-run`
  - 只压缩并打印摘要，不写输出文件
- `--no-progress`
  - 关闭进度条

例如：

```bash
python convert_gguf_to_zipserv.py \
  ../gguf/Qwen3-0.6B-BF16.gguf \
  ../gguf/Qwen3-0.6B-BF16-zipserv.gguf \
  --start-exp 115
```

### 3. 编译 llama.cpp

普通构建不会自动依赖 zipserv。要启用 zipserv CUDA 支持，需要显式传入开关和路径：

```bash
cmake -S llama.cpp -B build \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_ZIPSERV=ON \
  -DZIPSERV_CUDA_INCLUDE_DIR=./zipserv/build \
  -DZIPSERV_CUDA_LIBRARY=./zipserv/build/libL_API.so

cmake --build build -j16
```

如果开启了 `GGML_CUDA_ZIPSERV=ON`，但没有传：

- `ZIPSERV_CUDA_INCLUDE_DIR`
- `ZIPSERV_CUDA_LIBRARY`

CMake 会直接报错。

### 4. 运行示例

`llama-simple`：

```bash
LD_LIBRARY_PATH=./zipserv/build:./build/bin \
./build/bin/llama-completion \
  -m ./gguf/Qwen3-0.6B-BF16-zipserv.gguf \
  -p "今天是一个" \
  -n 256 \
  -no-cnv
```

`llama-cli`：

```bash
LD_LIBRARY_PATH=./zipserv/build:./build/bin \
./build/bin/llama-cli \
  -m ./gguf/Qwen3-0.6B-BF16-zipserv.gguf \
  -p "请用中文介绍一下你自己。" \
  -n 512 \
  --temp 0.7 \
  -ngl -2
```

备注：
- `-ngl >= 0` 是 指定具体的 `n_gpu_layers` 
- `-ngl -1` 是 `auto`
- `-ngl -2` 是 `all`

## 当前实现要点

- zipserv 在 llama.cpp 里表现为新的模型架构：`QWEN3ZIP`
- graph 层使用新的 op：`GGML_OP_MUL_MAT_ZIPSERV`
- zipserv block 使用独立的 block 级 `llm_tensor` 身份，避免被普通 `MUL_MAT` 权重语义误判
- CUDA backend 当前通过外部 zipserv 动态库执行真实 kernel
