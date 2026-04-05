import torch
import triton
import triton.language as tl
from dataclasses import dataclass

"""
压缩任务：
- 输入：
    - 矩阵A
    - 起始指数start_exp #! 注意，这里的指数不是top7最小值而是最小值-1
    G_M、G_K、M_M、M_K、S_M、S_K
- 输出：
    - Triple Bitmap: bitmap1, bitmap2, bitmap3
    - 压缩数据：sign_mantissa, full
    - 偏移指针：
"""
# todo: 把 small_tile_size 这俩变量消掉

class ZipMatrix:
    def __init__(
        self,
        sign_mantissa: torch.Tensor,
        compressed_full: torch.Tensor,
        bitmap1: torch.Tensor,
        bitmap2: torch.Tensor,
        bitmap3: torch.Tensor,
        tile_offsets: torch.Tensor,
        tile_offsets_median: torch.Tensor,
        tile_offsets_global: torch.Tensor,
        max_hf_count: int,
        max_full_count: int,
        start_exp: int,
        shape: tuple[int, int],
        device: torch.device,
    ):
        self.sign_mantissa = sign_mantissa
        self.compressed_full = compressed_full
        self.bitmap1 = bitmap1
        self.bitmap2 = bitmap2
        self.bitmap3 = bitmap3
        self.tile_offsets = tile_offsets
        self.tile_offsets_median = tile_offsets_median
        self.tile_offsets_global = tile_offsets_global
        self.max_hf_count = max_hf_count
        self.max_full_count = max_full_count
        self.start_exp = start_exp
        self.shape = shape
        self.device = device
 

def _reshape_uint16(
    A:torch.Tensor,
    G_M :int=64,
    G_K :int=64,
    M_M :int=16,
    M_K :int=64,
    S_M :int=8,
    S_K :int=8
):
    M, K = A.shape
    
    A = A.reshape(
        M//G_M, G_M//M_M, M_M//(S_M*2), 2, S_M,
        K//G_K, G_K//M_K, M_K//(S_K*2), 2, S_K
    )
    A = A.permute(
        0, # M//G_M
        5, # K//G_K
        1, # G_M//M_M
        6, # G_K//M_K
        2, # M_M//(S_M*2)
        7, # M_K//(S_K*2)
        8, #! 2 of K
        3, #! 2 of M
        4, # S_M
        9, # S_K
    ).contiguous()
    return A.view(torch.uint16)

   

# =====================================
# 1️⃣ 获得bitmap
# 处理整个 MxN 矩阵，并写入所有的 bitmap，暂时不写入具体数值（data driven 无法并行处理）。
# 每个 Program 处理一个 Global Tile
# =====================================
@triton.jit
def get_bitmaps_kernel(
    input_ptr,          # MxN 大矩阵，但已经是奇怪的形状了。
    bitmap1_ptr,        # 4组 8x8 tiles 的bitmaps，分别是bitmap1s, bitmap2s, bitmap3s #?还有一个(1 or 2 or 3)s用于前缀和(是否有必要?)。
    bitmap2_ptr,
    bitmap3_ptr,
    popcount_ptr,
    start_exp: int,
    MxN: tl.constexpr,
    SMALL_TILE_SIZE: tl.constexpr=64,
    SMALL_TILE_NUM: tl.constexpr=64,
):
    pid = tl.program_id(0)
    
    offs_tile = tl.arange(0, SMALL_TILE_NUM)[:, None]   # (64,1)
    offs_intile = tl.arange(0, SMALL_TILE_SIZE)[None, :]   # (1,64)
    data_ptrs = pid * SMALL_TILE_SIZE * SMALL_TILE_NUM + offs_tile * SMALL_TILE_SIZE + offs_intile
    mask = data_ptrs < MxN  #* 实际上这里就不应该出现被mask的东西，应该在前面就被拦下。
    
    bits = tl.load(input_ptr + data_ptrs, mask=mask, other=0) #? 这里的other需要吗

    exp  = (bits >> 7) & 0xFF
    diff = exp - start_exp
    
    valid = (1 <= diff) & (diff <= 7)
    code  = diff.to(tl.uint8)

    pos = tl.arange(0, SMALL_TILE_SIZE)[None, :]  # (1,64)
    ones = tl.zeros((1, SMALL_TILE_SIZE), tl.uint64) + 1
    bit = (ones << pos)  # (1,64)


    b1 = (code & 0x1) != 0
    b2 = (code & 0x2) != 0
    b3 = (code & 0x4) != 0

    bitmap1 = tl.sum(tl.where(valid & b1, bit, 0), axis=1)
    bitmap2 = tl.sum(tl.where(valid & b2, bit, 0), axis=1)
    bitmap3 = tl.sum(tl.where(valid & b3, bit, 0), axis=1)
    
    popcount = tl.sum(valid, axis=1)

    tl.store(bitmap1_ptr + pid * SMALL_TILE_SIZE + tl.arange(0, SMALL_TILE_SIZE), bitmap1)
    tl.store(bitmap2_ptr + pid * SMALL_TILE_SIZE + tl.arange(0, SMALL_TILE_SIZE), bitmap2)
    tl.store(bitmap3_ptr + pid * SMALL_TILE_SIZE + tl.arange(0, SMALL_TILE_SIZE), bitmap3)
    tl.store(popcount_ptr + pid * SMALL_TILE_SIZE + tl.arange(0, SMALL_TILE_SIZE), popcount)


def _get_bitmaps(
    input_matrix: torch.Tensor,
    start_exp: int=115,
    SMALL_TILE_SIZE: int=64,
    SMALL_TILE_NUM: int=64,
):
    """遍历整个矩阵并获得bitmap信息

    Args:
        input_matrix (torch.Tensor): 重排过的矩阵
        start_exp (int, optional): 压缩的起始指数. Defaults to 116.
        SMALL_TILE_SIZE (int, optional): 最小 Tile 的 Flattened 长度. Defaults to 64.
        SMALL_TILE_NUM (int, optional): 一个 Global 块里的 Tile 数量. Defaults to 64.

    Returns:
        bitmap1, bitmap2, bitmap3 (torch.Tensor, torch.Tensor, torch.Tensor): 压缩产生的bitmap
        popcount (torch.Tensor): 计数器，长度与bitmap相同，存储每个8x8块内的被压缩值数量。
    """
    MxN = input_matrix.numel()
    assert input_matrix.is_cuda
    assert input_matrix.dtype == torch.uint16
    assert (MxN) % (SMALL_TILE_SIZE*SMALL_TILE_NUM) == 0
    bitmap1 = torch.zeros((MxN) // SMALL_TILE_SIZE, dtype=torch.int64, device=input_matrix.device)
    bitmap2 = torch.zeros((MxN) // SMALL_TILE_SIZE, dtype=torch.int64, device=input_matrix.device)
    bitmap3 = torch.zeros((MxN) // SMALL_TILE_SIZE, dtype=torch.int64, device=input_matrix.device)
    popcount = torch.zeros((MxN) // SMALL_TILE_SIZE, dtype=torch.int32, device=input_matrix.device)


    get_bitmaps_kernel[(MxN) // (SMALL_TILE_SIZE*SMALL_TILE_NUM),](
        input_matrix,
        bitmap1,
        bitmap2,
        bitmap3,
        popcount,
        start_exp,
        MxN,
        SMALL_TILE_SIZE,
        SMALL_TILE_NUM,
    )

    return bitmap1, bitmap2, bitmap3, popcount



def _cumsum(
    popcount: torch.Tensor,
    G_M :int=64, G_K :int=64, M_M :int=16, M_K :int=64, S_M :int=8, S_K :int=8,
):
    tile_size = S_M * S_K
    tile_size_median = M_M * M_K
    tile_size_global = G_M * G_K
    num_tiles = len(popcount)
    MxN = len(popcount) * tile_size
    num_tiles_median = MxN // tile_size_median
    num_tiles_global = MxN // tile_size_global
    
    #* 这里的单位是个数（没有sizeof）。
    #* 这个第一位不是0，整体也不是前缀和。实际上应该叫popcount而不是offset。
    tile_offsets = torch.zeros((num_tiles, 2), dtype=torch.int32, device=popcount.device)
    # 这个每个global块都从0开始，差值为每个median块里的总popcount。即最后一个tile_m的长度就无关了。
    tile_offsets_median = torch.zeros((num_tiles_median, 2), dtype=torch.int32, device=popcount.device)
    # 这个从0开始，差值是每个global块的popcount + padding
    tile_offsets_global = torch.zeros((num_tiles_global + 1, 2), dtype=torch.int32, device=popcount.device)
    
    tile_offsets[:, 0] = popcount  # 每个tile里压缩值的量
    tile_offsets[:, 1] = tile_size - popcount  # 每个tile里非压缩值的量
    
    # 将每个median tile里的count求和，然后做前缀和。
    # 再把前缀和赋值给offsets，前面漏一位0
    popcount_median = tile_offsets.view(num_tiles_median, tile_size_median // tile_size, 2).sum(dim=1)  # (num_tiles_median, 2)
    tile_cumsum_median = popcount_median.view(num_tiles_global, -1, 2).cumsum(dim=1)
    tile_offsets_median = tile_offsets_median.view(num_tiles_global, -1, 2)
    tile_offsets_median[:, 1:, :] = tile_cumsum_median[:, :-1, :]
    tile_offsets_median = tile_offsets_median.view(num_tiles_median, 2)
    
    # 将每个global tile里的count求和，然后padding，再做前缀和
    popcount_global = tile_offsets.view(num_tiles_global, tile_size_global // tile_size, 2).sum(dim=1)  # (num_tiles_global, 2)
    popcount_global[:, 0] += (16 - (popcount_global[:, 0] % 16)) % 16  # hf, padding = 16
    popcount_global[:, 1] += (8 - (popcount_global[:, 1] % 8)) % 8     # full, padding = 8
    tile_cumsum_global = popcount_global.cumsum(dim=0)
    tile_offsets_global[1:, :] = tile_cumsum_global  # (num_tiles_global, 2)

    # 吸两个max_count出来。
    max_hf_count, max_full_count = popcount_global.amax(dim=0)
    return (
        tile_offsets, tile_offsets_median, tile_offsets_global,
        max_hf_count.item(), max_full_count.item()
    )
    
@triton.jit
def write_data_kernel(
    input_ptr,
    tile_offsets_global_ptr,
    sign_mantissa_ptr,
    compressed_full_ptr,
    start_exp: int,
    MxN: tl.constexpr,
    SMALL_TILE_NUM: tl.constexpr=64,
    SMALL_TILE_SIZE: tl.constexpr=64,
):

    pid = tl.program_id(0)
    block_ptrs = pid * SMALL_TILE_NUM * SMALL_TILE_SIZE + tl.arange(0, SMALL_TILE_NUM * SMALL_TILE_SIZE)
    block_mask = block_ptrs < MxN  
    block = tl.load(input_ptr + block_ptrs, mask=block_mask, other=0)  # (SMALL_TILE_NUM, SMALL_TILE_SIZE)
    
    hf_start_offset_global   = tl.load(tile_offsets_global_ptr + pid * 2 + 0)
    full_start_offset_global = tl.load(tile_offsets_global_ptr + pid * 2 + 1)
    hf_end_offset_global     = tl.load(tile_offsets_global_ptr + pid * 2 + 2)
    full_end_offset_global   = tl.load(tile_offsets_global_ptr + pid * 2 + 3)

    
    
    exp = (block >> 7) & 0xFF
    sign_mantissa_block = (block >> 8) & 0b10000000 | (block & 0b01111111)
    diff = exp - start_exp
    hf_mask = (1 <= diff) & (diff <= 7)
    full_mask = ~hf_mask
    
    hf_ptrs =  sign_mantissa_ptr + hf_start_offset_global + tl.cumsum(hf_mask, axis=0) - 1
    full_ptrs = compressed_full_ptr + full_start_offset_global + tl.cumsum(full_mask, axis=0) - 1
    
    tl.store(hf_ptrs, sign_mantissa_block, mask=hf_mask)
    tl.store(full_ptrs, block, mask=full_mask)
    
    hf_paddings_start_offset_global = hf_start_offset_global + tl.sum(hf_mask)
    hf_paddings_size = hf_end_offset_global - hf_paddings_start_offset_global
    hf_paddings_ptrs = tl.arange(0, 16)
    hf_paddings_mask = hf_paddings_ptrs < hf_paddings_size
    hf_paddings_ptrs += sign_mantissa_ptr + hf_paddings_start_offset_global
    
    full_paddings_start_offset_global = full_start_offset_global + tl.sum(full_mask)
    full_paddings_size = full_end_offset_global - full_start_offset_global - tl.sum(full_mask)
    full_paddings_ptrs = tl.arange(0, 8)
    full_paddings_mask = full_paddings_ptrs < full_paddings_size
    full_paddings_ptrs += compressed_full_ptr + full_paddings_start_offset_global
    
    tl.store(hf_paddings_ptrs, 0, mask=hf_paddings_mask)
    tl.store(full_paddings_ptrs, 0, mask=full_paddings_mask)
    

    
def _write_data(
    input_matrix:torch.Tensor,
    tile_offsets_global,
    start_exp:int,
    SMALL_TILE_SIZE: int=64,
    SMALL_TILE_NUM: int=64,
):

    MxN = input_matrix.numel()
    
    sign_mantissa_size, compressed_full_size = tile_offsets_global[-1] 
    sign_mantissa = torch.zeros((sign_mantissa_size), dtype=torch.uint8, device=input_matrix.device)
    compressed_full = torch.zeros((compressed_full_size), dtype=torch.uint16, device=input_matrix.device)
    
    assert input_matrix.is_cuda
    assert input_matrix.dtype == torch.uint16
    write_data_kernel[(MxN) // (SMALL_TILE_SIZE*SMALL_TILE_NUM),](
        input_matrix,
        tile_offsets_global,
        sign_mantissa,
        compressed_full,
        start_exp,
        MxN,
        SMALL_TILE_SIZE,
        SMALL_TILE_NUM,
    )

    
    return sign_mantissa, compressed_full.view(dtype=torch.bfloat16)
    
    
def compress(
    input_matrix:torch.Tensor,
    start_exp:int=115,
    G_M :int=64, G_K :int=64,
    M_M :int=16, M_K :int=64,
    S_M :int=8, S_K :int=8,
):
    orin_device = input_matrix.device
    if orin_device.type != "cuda":
        input_matrix = input_matrix.to("cuda")
    M, K = input_matrix.shape

    assert input_matrix.is_cuda
    assert input_matrix.dtype == torch.bfloat16
    assert M % G_M == 0 and K % G_K == 0, "M and K must be divisible by G_M and G_K"
    assert G_M % M_M == 0 and G_K % M_K == 0
    assert M_M % (2*S_M) == 0 and M_K % (2*S_K) == 0

    small_tile_size = S_M * S_K
    small_tile_num_in_global = G_M * G_K // small_tile_size
    
    reshaped_matrix = _reshape_uint16(input_matrix, G_M, G_K, M_M, M_K, S_M, S_K)
    bitmap1, bitmap2, bitmap3, popcount = _get_bitmaps(
                                            reshaped_matrix,
                                            start_exp,
                                            SMALL_TILE_SIZE=small_tile_size,
                                            SMALL_TILE_NUM=small_tile_num_in_global,
                                          )
    (
        tile_offsets, tile_offsets_median, tile_offsets_global,
        max_hf_count, max_full_count
    ) = _cumsum(popcount, G_M, G_K, M_M, M_K, S_M, S_K)
    
    sign_mantissa, compressed_full = _write_data(
                                        reshaped_matrix,
                                        tile_offsets_global,
                                        start_exp,
                                        SMALL_TILE_SIZE=small_tile_size,
                                        SMALL_TILE_NUM=small_tile_num_in_global
                                    )
    
    assert sign_mantissa.dtype == torch.uint8
    assert compressed_full.dtype == torch.bfloat16
    assert bitmap1.dtype == torch.int64
    assert bitmap2.dtype == torch.int64
    assert bitmap3.dtype == torch.int64
    assert tile_offsets.shape == ((M * K) // small_tile_size, 2)
    assert tile_offsets_median.shape == ((M * K) // (M_M * M_K), 2)
    assert tile_offsets_global.shape == ((M * K) // (G_M * G_K) + 1, 2)
    
    if orin_device.type != "cuda":
        sign_mantissa = sign_mantissa.to(orin_device)
        compressed_full = compressed_full.to(orin_device)
        bitmap1 = bitmap1.to(orin_device)
        bitmap2 = bitmap2.to(orin_device)
        bitmap3 = bitmap3.to(orin_device)
        tile_offsets = tile_offsets.to(orin_device)
        tile_offsets_median = tile_offsets_median.to(orin_device)
        tile_offsets_global = tile_offsets_global.to(orin_device)
        
    
    return ZipMatrix(
        sign_mantissa, compressed_full,
        bitmap1, bitmap2, bitmap3,
        tile_offsets, tile_offsets_median, tile_offsets_global,
        max_hf_count, max_full_count,
        start_exp,
        (M, K),
        device=orin_device
    )