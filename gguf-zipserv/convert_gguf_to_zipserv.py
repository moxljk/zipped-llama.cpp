#!/usr/bin/env python3

from tqdm import tqdm
import argparse
from pathlib import Path
from typing import Iterable
from dataclasses import dataclass


import torch
import logging
import numpy as np
from gguf.gguf_writer import GGUFWriter
from gguf.constants import GGMLQuantizationType, GGUFValueType
from gguf.gguf_reader import GGUFReader, ReaderField, ReaderTensor

import compress


@dataclass(frozen=True)
class ArchitectureSpec:
    # 这个类描述“某一种源模型架构如何映射到 zipserv 架构”。
    # 第一版我们只支持 qwen3 -> qwen3zip，但字段设计成通用形式，
    # 后面如果你要扩到别的 llama.cpp 已支持架构，可以继续往 ARCH_SPECS 里注册。
    input_arch: str
    output_arch: str
    target_suffixes: tuple[str, ...]

    def is_target_tensor(self, tensor_name: str) -> bool:
        return tensor_name.endswith(self.target_suffixes)


QWEN3_SPEC = ArchitectureSpec(
    input_arch="qwen3",
    output_arch="qwen3zip",
    target_suffixes=(
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "ffn_gate.weight",
        "ffn_down.weight",
        "ffn_up.weight",
    ),
)

ARCH_SPECS: dict[str, ArchitectureSpec] = {
    QWEN3_SPEC.input_arch: QWEN3_SPEC,
}

SUPPORTED_TENSOR_TYPES = [
    GGMLQuantizationType.BF16
]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a GGUF model into a Zipserv-backed GGUF for local llama.cpp testing.",
    )
    parser.add_argument("input", type=Path, help="Path to the source GGUF file.")
    parser.add_argument("output", type=Path, nargs="?", help="Path to the output GGUF file.")
    parser.add_argument(
        "--start-exp",
        type=int,
        default=115,
        help="Zipserv start_exp passed to compress.compress(). Default: 115.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compress target tensors and print a summary without writing a new GGUF.",
    )
    parser.add_argument(
        "--max-target-tensors",
        type=int,
        default=None,
        help="Limit how many target tensors are compressed. Intended for dry-run debugging.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable GGUFWriter progress output while writing tensor data.",
    )
    args = parser.parse_args()

    if not args.dry_run and args.output is None:
        parser.error("output is required unless --dry-run is set")

    if args.max_target_tensors is not None and args.max_target_tensors <= 0:
        parser.error("--max-target-tensors must be positive")

    if args.max_target_tensors is not None and not args.dry_run:
        parser.error("--max-target-tensors is only supported together with --dry-run")

    return args


def reader_tensor_to_torch_bf16(gguf_tensor: ReaderTensor) -> torch.Tensor:
    raw = np.array(gguf_tensor.data, copy=True)
    torch_tensor = torch.from_numpy(raw).view(torch.bfloat16)

    # 元数据检查：这里的torch形状应该与gguf形状倒序。
    expected_shape = tuple(int(x) for x in reversed(gguf_tensor.shape))
    if tuple(torch_tensor.shape) != expected_shape:
        raise ValueError(f"{gguf_tensor.name}: reconstructed BF16 shape {tuple(torch_tensor.shape)} != GGUF shape {expected_shape}")

    return torch_tensor


def torch_bytes(tensor: torch.Tensor) -> np.ndarray:
    # 把任意 torch tensor 按“原始字节流”导出。
    # 这个路径主要给 compressed_full 这种 BF16 payload 用，
    # 因为当前环境里 torch.bfloat16 不能直接稳定地转成 numpy 的 bfloat16 数组。
    return tensor.contiguous().view(torch.uint8).cpu().numpy().reshape(-1)


def torch_array(tensor: torch.Tensor) -> np.ndarray:
    # 把 tensor 作为普通 1D 数组导出。
    # 这里用于 uint8 / int32 / int64 这些 numpy 能直接表达的类型。
    return tensor.contiguous().cpu().numpy().reshape(-1)


def rewrite_metadata_key(key: str, input_arch: str, output_arch: str) -> str:
    # 除了 general.architecture 以外，GGUF 里还会有一批以架构名开头的 key，
    # 例如：
    #   qwen3.block_count
    #   qwen3.attention.head_count
    #
    # 这些 key 不能原样照搬到 qwen3zip，否则 llama.cpp loader 会继续去找 qwen3.*。
    prefix = f"{input_arch}."
    if key.startswith(prefix):
        return f"{output_arch}.{key[len(prefix):]}"
    return key


def add_zipserv_metadata(writer: GGUFWriter, base_name: str, zipped: compress.ZipMatrix) -> None:
    # llama.cpp 里 zipserv loader 要求每个被替换的权重块都带一组
    # zipserv.<base_name>.* metadata。
    #
    # 这里的 base_name 仍然保持原始权重名，例如：
    #   blk.0.attn_q.weight
    #
    # rows / cols 记录的是“原始逻辑矩阵”的大小。
    
    rows, cols = zipped.shape

    writer.add_uint32(f"zipserv.{base_name}.rows", int(rows))
    writer.add_uint32(f"zipserv.{base_name}.cols", int(cols))

    # 这些 *_size 按 loader 当前实现，写的是“元素个数(ne)”而不是字节数。
    # 因为 C++ 侧 create_tensor() 用它们来校验 tensor 的 shape。
    writer.add_uint32(f"zipserv.{base_name}.sign_mantissa_size", int(zipped.sign_mantissa.numel()))
    writer.add_uint32(f"zipserv.{base_name}.compressed_full_size", int(zipped.compressed_full.numel()))
    writer.add_uint32(f"zipserv.{base_name}.bitmap1_size", int(zipped.bitmap1.numel()))
    writer.add_uint32(f"zipserv.{base_name}.bitmap2_size", int(zipped.bitmap2.numel()))
    writer.add_uint32(f"zipserv.{base_name}.bitmap3_size", int(zipped.bitmap3.numel()))
    writer.add_uint32(f"zipserv.{base_name}.tile_offsets_median_size", int(zipped.tile_offsets_median.numel()))
    writer.add_uint32(f"zipserv.{base_name}.tile_offsets_global_size", int(zipped.tile_offsets_global.numel()))

    # 注意这里 metadata 键名要和 llama.cpp 的 loader 完全一致。
    # compress.py 里字段名是 max_hf_count，但写入 GGUF 时必须叫 max_high_freq_count。
    writer.add_uint32(f"zipserv.{base_name}.max_high_freq_count", int(zipped.max_hf_count))
    writer.add_uint32(f"zipserv.{base_name}.max_full_count", int(zipped.max_full_count))
    writer.add_uint32(f"zipserv.{base_name}.start_exp", int(zipped.start_exp))


def add_zipserv_tensors(writer: GGUFWriter, base_name: str, zipped: compress.ZipMatrix) -> None:
    # 这里真正把原始 weight tensor 替换成 qwen3zip 需要的 7 个 payload tensor。
    #
    # 命名规则必须严格匹配 llama.cpp 中 create_block_zipserv() 的构造方式：
    #   <base_name>.sign_mantissa
    #   <base_name>.compressed_full
    #   ...
    #
    # 当前第一版里：
    # - sign_mantissa: uint8
    # - compressed_full: BF16 原始字节流
    # - bitmap1/2/3: int64
    # - tile_offsets_*: int32
    writer.add_tensor(f"{base_name}.sign_mantissa",       torch_array(zipped.sign_mantissa),       raw_dtype=GGMLQuantizationType.I8)
    writer.add_tensor(f"{base_name}.compressed_full",     torch_bytes(zipped.compressed_full),     raw_dtype=GGMLQuantizationType.BF16)
    writer.add_tensor(f"{base_name}.bitmap1",             torch_array(zipped.bitmap1),             raw_dtype=GGMLQuantizationType.I64)
    writer.add_tensor(f"{base_name}.bitmap2",             torch_array(zipped.bitmap2),             raw_dtype=GGMLQuantizationType.I64)
    writer.add_tensor(f"{base_name}.bitmap3",             torch_array(zipped.bitmap3),             raw_dtype=GGMLQuantizationType.I64)
    writer.add_tensor(f"{base_name}.tile_offsets_median", torch_array(zipped.tile_offsets_median), raw_dtype=GGMLQuantizationType.I32)
    writer.add_tensor(f"{base_name}.tile_offsets_global", torch_array(zipped.tile_offsets_global), raw_dtype=GGMLQuantizationType.I32)


def compress_target_tensors(
    target_tensors: Iterable[ReaderTensor],
    *,
    args
) -> dict[str, compress.ZipMatrix]:
    # 先把所有需要压缩替换的目标 tensor 一次性压好，后面再统一写 GGUF。
    # 这样逻辑会比较清楚：
    # - 先读和压缩
    # - 再决定如何重写 metadata / tensor 列表
    result: dict[str, compress.ZipMatrix] = {}
    for tensor in tqdm(target_tensors, disable=args.no_progress):
        matrix = reader_tensor_to_torch_bf16(tensor)
        zipped = compress.compress(matrix, start_exp=args.start_exp)
        result[tensor.name] = zipped
        logging.debug(
            f"compressed {tensor.name}: "
            f"\n\tshape: {tuple(int(x) for x in tensor.shape)} "
            f"\n\tsign_mantissa:       {zipped.sign_mantissa.numel()} "
            f"\n\tcompressed_full:     {zipped.compressed_full.numel()} "
            f"\n\tbitmap1:             {zipped.bitmap1.numel()} "
            f"\n\tbitmap2:             {zipped.bitmap2.numel()} "
            f"\n\tbitmap3:             {zipped.bitmap3.numel()} "
            f"\n\ttile_offsets_median: {zipped.tile_offsets_median.numel()} "
            f"\n\ttile_offsets_global: {zipped.tile_offsets_global.numel()}"
        )
    
    # 这里暂时需要“所有块公用同一个max”
    max_hf_count = max([zipped.max_hf_count for zipped in result.values()])
    max_full_count = max([zipped.max_full_count for zipped in result.values()])
    for zipped in result.values():
        zipped.max_hf_count = max_hf_count
        zipped.max_full_count = max_full_count

    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    reader = GGUFReader(args.input)

    # 获取输入架构 input_arch
    if (arch_field := reader.get_field("general.architecture")) is None:
        raise ValueError("input GGUF is missing general.architecture")
    if (input_arch := str(arch_field.contents())) not in ARCH_SPECS:
        raise ValueError(f"unsupported architecture {input_arch!r}; known: {', '.join(sorted(ARCH_SPECS))}")

    spec = ARCH_SPECS[input_arch]
    logging.info(f"input_arch: {input_arch}")
    logging.info(f"output_arch: {spec.output_arch}")

    # 这里只找“需要从原始 BF16 weight 替换成 zipserv payload”的线性层。
    # 其他 tensor，例如 embedding / norm / lm_head，都按原样复制回输出文件。
    target_tensors = []
    for tensor in reader.tensors:
        if spec.is_target_tensor(tensor.name):
            if tensor.tensor_type not in SUPPORTED_TENSOR_TYPES :
                raise ValueError(f"unsupported tensor dtype {tensor.tensor_type} for tensor {tensor.name}")
            if len(tensor.shape) != 2:
                raise ValueError(f"{tensor.name}: expected a 2D weight tensor, got shape {tuple(int(x) for x in tensor.shape)}")
            target_tensors.append(tensor)
            logging.info(f"find target tensor: {tensor.name}")

    if not target_tensors:
        raise ValueError(f"no target tensors found for architecture {input_arch!r}")
    logging.info(f"{len(target_tensors)} target tensors in total")


    zipped_tensors = compress_target_tensors(target_tensors, args = args)

    if args.dry_run:
        print("dry-run complete; no output file written")
        return

    writer = GGUFWriter(
        path=args.output,
        arch=spec.output_arch,
        use_temp_file=True,
        endianess=reader.endianess,
    )

    # original metadata
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        main_type = field.types[0]
        sub_type = field.types[1] if main_type == GGUFValueType.ARRAY else None
        writer.add_key_value(
            rewrite_metadata_key(key, input_arch, spec.output_arch),
            field.contents(),
            main_type,
            sub_type,
        )
    # original tensors
    zipped_names = set(zipped_tensors.keys())
    for tensor in reader.tensors:
        # 被 zipserv 替换的原始 *.weight 不再写入新文件，
        if tensor.name in zipped_names:
            continue
        writer.add_tensor(
            tensor.name, tensor.data,
            raw_dtype=tensor.tensor_type,
        )

    # new metadata & tensors
    for base_name, zipped in zipped_tensors.items():
        add_zipserv_metadata(writer, base_name, zipped)
        add_zipserv_tensors(writer, base_name, zipped)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=not args.no_progress)

    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
