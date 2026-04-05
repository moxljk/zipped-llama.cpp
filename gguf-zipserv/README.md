# gguf-zipserv

这个目录放的是一个小工具，用来把普通 GGUF 模型转换成 zipserv GGUF。

当前定位很明确：

- 输入：普通 GGUF
- 输出：zipserv GGUF
- 当前脚本已经实现并验证的是：
  - `qwen3 -> qwen3zip`

## 当前会压缩哪些张量

当前第一版只替换 transformer block 内的这些 `weight`：

- `attn_q.weight`
- `attn_k.weight`
- `attn_v.weight`
- `attn_output.weight`
- `ffn_gate.weight`
- `ffn_down.weight`
- `ffn_up.weight`

下面这些不会被压缩：

- `tok_embd`
- `output_norm`
- `output.weight`
- 其他 norm / embedding / 非目标张量

## 输出命名规则

如果原始张量名是：

- `blk.0.attn_q.weight`

那么输出 GGUF 会写入：

- metadata:
  - `zipserv.blk.0.attn_q.weight.rows`
  - `zipserv.blk.0.attn_q.weight.cols`
  - `zipserv.blk.0.attn_q.weight.sign_mantissa_size`
  - ...
- payload tensors:
  - `blk.0.attn_q.weight.sign_mantissa`
  - `blk.0.attn_q.weight.compressed_full`
  - `blk.0.attn_q.weight.bitmap1`
  - `blk.0.attn_q.weight.bitmap2`
  - `blk.0.attn_q.weight.bitmap3`
  - `blk.0.attn_q.weight.tile_offsets_median`
  - `blk.0.attn_q.weight.tile_offsets_global`

同时输出架构名会从：

- `qwen3`

改成：

- `qwen3zip`

## 环境准备

这个工具当前用 Python 运行。仓库里已经带了 `.venv`：

```bash
cd gguf-zipserv
source .venv/bin/activate
```

## 基本用法

脚本入口：

- `convert_gguf_to_zipserv.py`

最基本的转换命令：

```bash
python convert_gguf_to_zipserv.py \
  ../gguf/Qwen3-0.6B-BF16.gguf \
  ../gguf/Qwen3-0.6B-BF16-zipserv.gguf
```

## 常用参数

- `--start-exp`
  - 传给 `compress.compress()` 的 `start_exp`
  - 默认值：`115`

- `--dry-run`
  - 只压缩目标张量并打印摘要，不写输出文件

- `--max-target-tensors`
  - 只在 `--dry-run` 下可用
  - 限制最多压缩多少个目标张量，便于调试

- `--no-progress`
  - 关闭进度条

## 示例

指定 `start_exp`：

```bash
python convert_gguf_to_zipserv.py \
  ../gguf/Qwen3-0.6B-BF16.gguf \
  ../gguf/Qwen3-0.6B-BF16-zipserv.gguf \
  --start-exp 115
```

只做 dry-run：

```bash
python convert_gguf_to_zipserv.py \
  ../gguf/Qwen3-0.6B-BF16.gguf \
  --dry-run
```

只 dry-run 前 2 个目标张量：

```bash
python convert_gguf_to_zipserv.py \
  ../gguf/Qwen3-0.6B-BF16.gguf \
  --dry-run \
  --max-target-tensors 2
```

## 当前实现说明

- 当前只接受目标张量为 `BF16`
- 当前只接受目标张量是 2D 矩阵
- 当前会把 zipserv 的 `max_hf_count` / `max_full_count` 统一提升到所有块中的全局最大值
- 这是为了和当前 llama.cpp loader / kernel 接口保持一致
