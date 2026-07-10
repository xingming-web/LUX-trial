# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility methods for model layers."""

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from vllm import _custom_ops as ops
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_gemv_logged = False

MOE_LAYER_ROUTER_GATE_SUFFIXES = {
    "gate",
    "router",
    "router_gate",
    "shared_expert_gate",
    "expert_gate",
}


def is_layer_moe_router_gate(prefix: str) -> bool:
    if not prefix:
        return False
    return prefix.rsplit(".", 1)[-1] in MOE_LAYER_ROUTER_GATE_SUFFIXES


def get_token_bin_counts_and_mask(
    tokens: torch.Tensor,
    vocab_size: int,
    num_seqs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Compute the bin counts for the tokens.
    # vocab_size + 1 for padding.
    bin_counts = torch.zeros(
        (num_seqs, vocab_size + 1), dtype=torch.long, device=tokens.device
    )
    bin_counts.scatter_add_(1, tokens, torch.ones_like(tokens))
    bin_counts = bin_counts[:, :vocab_size]
    mask = bin_counts > 0

    return bin_counts, mask


def apply_penalties(
    logits: torch.Tensor,
    prompt_tokens_tensor: torch.Tensor,
    output_tokens_tensor: torch.Tensor,
    presence_penalties: torch.Tensor,
    frequency_penalties: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> torch.Tensor:
    """
    Applies penalties in place to the logits tensor
    logits : The input logits tensor of shape [num_seqs, vocab_size]
    prompt_tokens_tensor: A tensor containing the prompt tokens. The prompts
        are padded to the maximum prompt length within the batch using
        `vocab_size` as the padding value. The value `vocab_size` is used
        for padding because it does not correspond to any valid token ID
        in the vocabulary.
    output_tokens_tensor: The output tokens tensor.
    presence_penalties: The presence penalties of shape (num_seqs, )
    frequency_penalties: The frequency penalties of shape (num_seqs, )
    repetition_penalties: The repetition penalties of shape (num_seqs, )
    """
    num_seqs, vocab_size = logits.shape
    _, prompt_mask = get_token_bin_counts_and_mask(
        prompt_tokens_tensor, vocab_size, num_seqs
    )
    output_bin_counts, output_mask = get_token_bin_counts_and_mask(
        output_tokens_tensor, vocab_size, num_seqs
    )

    # Apply repetition penalties as a custom op
    from vllm._custom_ops import apply_repetition_penalties

    apply_repetition_penalties(logits, prompt_mask, output_mask, repetition_penalties)

    # We follow the definition in OpenAI API.
    # Refer to https://platform.openai.com/docs/api-reference/parameter-details
    logits -= frequency_penalties.unsqueeze(dim=1) * output_bin_counts
    logits -= presence_penalties.unsqueeze(dim=1) * output_mask
    return logits


def default_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    return torch.nn.functional.linear(x, weight, bias)


def use_aiter_triton_gemm(n, m, k, dtype):
    if (
        not rocm_aiter_ops.is_triton_gemm_enabled()
        # MI300's - fp8nuz=True
        or current_platform.is_fp8_fnuz()
        or dtype not in [torch.float16, torch.bfloat16]
    ):
        return False

    # use hipblaslt for the larger GEMMs
    if n > 2048 and m > 512:
        return False
    return (
        (m == 5120 and k == 2880)
        or (m == 2880 and k == 4096)
        or (m == 128 and k == 2880)
        or (m == 640 and k == 2880)
        or (m == 2880 and k == 512)
    )


# ============================================================
# Custom GEMV kernel for decode (M=1) on large-N weights.
#
# Why: rocBLAS GEMM-fallback only reaches 51-61% HBM BW on M=1 large-N
#      shapes (K=5120). Custom Triton GEMV reaches 89-95% BW.
#
# Tuning data (gfx936, HBM=1198 GB/s, micro-bench: bench_gemv_config_tune_v2.py):
#   shape         rocBLAS  Triton  speedup  BW%(warm/cold)  config
#   gate_up 34816   499μs   311μs    1.60x   96% / -         BN=32, BK=512, w=2, s=1
#   GDN proj 16384  238μs   144μs    1.65x   97.1% / 96.0%   BN=16, BK=512, w=4, s=1
#   FA qkvo  14336  233μs   128μs    1.83x   96.1% / 94.4%   BN=4,  BK=512, w=2, s=1
#   small     5120   48μs    55μs    0.88x   ----   (excluded, rocBLAS wins)
#
# Key findings (v2 deep scan):
#   - BK=512 is the core win (K-loop 40→10 iters); all optimal configs use BK=512.
#   - BK=512 REQUIRES enough num_warps: w=1 catastrophic (40-92% BW), w=4 → 97% BW.
#   - BN must match N: N=16384 best BN=16 (grid=1024), N=14336 best BN=4 (grid=3584).
#   - BK=1024 no extra gain; num_stages no effect; Split-K all slower than standard.
# ============================================================
@triton.jit
def _gemv_kernel(
    x_ptr, w_ptr, y_ptr,
    N, K,
    stride_wn, stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """y[N] = W[N,K] @ x[K], each program handles BLOCK_N rows."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_start in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=n_mask)

@triton.jit
def _gemv_silu_mul_kernel(
    x_ptr, w_ptr, y_ptr,
    N, K,
    stride_wn, stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """y[N//2] = silu(W_gate @ x) * (W_up @ x), 每个 program 处理一对行"""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N // 2
    
    # 计算 gate 点积 (前 N/2 行)
    acc_gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_start in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x_vec = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0)
        w_gate = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :], other=0.0
        )
        acc_gate += tl.sum(w_gate.to(tl.float32) * x_vec.to(tl.float32)[None, :], axis=1)
    
    # 计算 up 点积 (后 N/2 行)
    offs_n_up = offs_n + N // 2
    acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_start in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x_vec = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0)
        w_up = tl.load(
            w_ptr + offs_n_up[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :], other=0.0
        )
        acc_up += tl.sum(w_up.to(tl.float32) * x_vec.to(tl.float32)[None, :], axis=1)
    
    # 关键：输出 = silu(gate) * up，只写一次
    out = tl.silu(acc_gate) * acc_up
    tl.store(y_ptr + offs_n, out.to(tl.bfloat16), mask=n_mask)

# ---- Per-shape tuned configs (see tuning table above) ----
# 依据: bench_gemv_config_tune_v2.py 微基准 (gfx936, HBM=1198 GB/s)
# 收益估算: 1.554s (3.64% of 42.7s end-to-end CUDA time)
_GEMV_CONFIGS = [
    # (N_threshold, BLOCK_N, BLOCK_K, num_warps, num_stages, tag)
    # gate_up (N=34816): 96% BW, 不变
    (30000, 32, 512, 2, 1, "gate_up"),
    # GDN proj (N=16384): BN 32→16, BK 128→512, w 1→4 → 97.1% warm / 96.0% cold BW
    (16000, 16, 512, 4, 1, "GDN_proj"),
    # FA qkvo (N=14336): BN 16→4, BK 128→512, w 1→2 → 96.1% warm / 94.4% cold BW
    (14000, 4, 512, 2, 1, "FA_qkvo"),
]


def _custom_gemv(x: torch.Tensor, weight: torch.Tensor, fused_silu: bool = False) -> torch.Tensor:
    """Custom GEMV: x (*, K) @ weight (N, K).T -> (*, N). For decode M=1.

    If fused_silu=True, weight is assumed to be gate_up (N=34816) and output
    is silu(gate) * up with shape (*, N//2).
    Selects BLOCK_N/BLOCK_K/num_warps by N (see _GEMV_CONFIGS).
    Falls back to the smallest-N config if no threshold matches.
    """
    N, K = weight.shape
    x_flat = x.view(-1)
    
    # 从配置表里选参数（这段完全不动）
    for n_thr, bn, bk, nw, ns, tag in _GEMV_CONFIGS:
        if N >= n_thr:
            BLOCK_N, BLOCK_K, num_warps, num_stages = bn, bk, nw, ns
            break
    else:
        BLOCK_N, BLOCK_K, num_warps, num_stages = 16, 128, 1, 1
        tag = "fallback"

    if fused_silu:
        # 融合模式：输出尺寸减半 (N//2)
        y = torch.empty(N // 2, dtype=torch.bfloat16, device=weight.device)
        grid = (triton.cdiv(N // 2, BLOCK_N),)
        # 注意：这里改成调用融合 kernel
        _gemv_silu_mul_kernel[grid](
            x_flat, weight, y, N, K,
            weight.stride(0), weight.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=num_warps, num_stages=num_stages,
        )
        return y.view(*x.shape[:-1], N // 2)
    else:
        # 非融合模式（原有逻辑，完全不变）
        y = torch.empty(N, dtype=torch.bfloat16, device=weight.device)
        grid = (triton.cdiv(N, BLOCK_N),)
        _gemv_kernel[grid](
            x_flat, weight, y, N, K,
            weight.stride(0), weight.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=num_warps, num_stages=num_stages,
        )
        return y.view(*x.shape[:-1], N)


def rocm_unquantized_gemm_impl(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    global _gemv_logged
    from vllm.platforms.rocm import on_gfx9, on_gfx950

    n = x.numel() // x.size(-1)
    m = weight.shape[0]
    k = weight.shape[1]

    # ---- Custom GEMV for decode (n=1) on large-N weights ----
    # Trigger conditions:
    #   - decode (n==1) + BF16 + no bias + weight contiguous
    #   - N >= 14000 (covers gate_up/GDN_proj/FA_qkvo; excludes down_proj N=5120
    #     where rocBLAS is already 90% BW and Triton is slower, see tuning table)
    # Per-shape config selected inside _custom_gemv via _GEMV_CONFIGS.
    if (n == 1 and bias is None and weight.dtype == torch.bfloat16
            and m >= 14000 and weight.is_contiguous()):
        if not _gemv_logged:
            # Log the per-shape tag once per process for verification
            for n_thr, _, _, _, _, tag in _GEMV_CONFIGS:
                if m >= n_thr:
                    _gemv_tag = tag
                    break
            else:
                _gemv_tag = "fallback"
            logger.warning(
                "[GEMV] Triggered: n=%d, m=%d, k=%d, weight=%s, config=%s",
                n, m, k, tuple(weight.shape), _gemv_tag,
            )
            _gemv_logged = True
        return _custom_gemv(x, weight, fused_silu=True)

    cu_count = num_compute_units()

    # Next ^2 of n
    N_p2 = 1 << (n - 1).bit_length()
    # With 64 Ms per CU (each of 4 SIMDs working on a 16x16 tile),
    # and each working on a 512-shard of K, how many CUs would we need?
    rndup_cus = ((m + 64 - 1) // 64) * ((k + 512 - 1) // 512)
    # How many of 4 waves in a group can work on same 16 Ms at same time?
    # This reduces the Ms each group works on, i.e. increasing the number of CUs needed.
    GrpsShrB = min(N_p2 // 16, 4)
    # Given the above, how many CUs would we need?
    CuNeeded = rndup_cus * GrpsShrB
    # candidate for atomic reduce count splitk?
    fits_wvsplitkrc = (
        N_p2 * m * ((k + 512 - 1) // 512)
    ) <= 128 * 1024 * 12  # deterministic
    fits_wvsplitkrc &= CuNeeded <= cu_count

    use_skinny_reduce_counting = (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and on_gfx950()
        and x.dtype in [torch.float16, torch.bfloat16]
        and (
            10 <= n <= 128
            and k % 8 == 0
            and k > 512
            and m % 16 == 0
            and fits_wvsplitkrc
            and weight.is_contiguous()
        )
    )
    if use_skinny_reduce_counting:
        return ops.wvSplitKrc(x, weight, cu_count, bias)

    if use_aiter_triton_gemm(n, m, k, x.dtype):
        from aiter.ops.triton.gemm_a16w16 import gemm_a16w16

        return gemm_a16w16(x, weight, bias)

    use_skinny = (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and on_gfx9()
        and x.dtype in [torch.float16, torch.bfloat16]
        and k % 8 == 0
    )

    if use_skinny is not True:
        return torch.nn.functional.linear(x, weight, bias)

    x_view = x.reshape(-1, x.size(-1))
    if m > 8 and 0 < n <= 4:
        cu_count = num_compute_units()
        out = ops.wvSplitK(weight, x_view, cu_count, bias)
        return out.reshape(*x.shape[:-1], weight.shape[0])
    elif m % 4 == 0 and n == 1 and k <= 8192 and bias is None:
        out = ops.LLMM1(weight, x_view, 4)
        return out.reshape(*x.shape[:-1], weight.shape[0])
    return torch.nn.functional.linear(x, weight, bias)


def rocm_unquantized_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def rocm_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.vllm.rocm_unquantized_gemm(x, weight, bias)


direct_register_custom_op(
    op_name="rocm_unquantized_gemm",
    op_func=rocm_unquantized_gemm_impl,
    fake_impl=rocm_unquantized_gemm_fake,
)


def check_cpu_sgl_kernel(n: int, k: int, dtype: torch.dtype) -> bool:
    return (
        torch._C._cpu._is_amx_tile_supported()
        and (dtype in (torch.bfloat16, torch.int8))
        and k % 32 == 0
        and n % 16 == 0
    )


def dispatch_cpu_unquantized_gemm(
    layer: torch.nn.Module,
    remove_weight: bool,
) -> None:
    # skip for missing layers
    if layer.weight.is_meta:
        layer.cpu_linear = torch.nn.functional.linear
        return

    N, K = layer.weight.size()
    dtype = layer.weight.dtype

    # Zen CPU path: zentorch_linear_unary with optional eager weight prepacking.
    if current_platform.is_zen_cpu() and hasattr(
        torch.ops.zentorch, "zentorch_linear_unary"
    ):
        zen_weight = layer.weight.detach()
        is_prepacked = False

        if envs.VLLM_ZENTORCH_WEIGHT_PREPACK and hasattr(
            torch.ops.zentorch, "zentorch_weight_prepack_for_linear"
        ):
            zen_weight = torch.ops.zentorch.zentorch_weight_prepack_for_linear(
                zen_weight
            )
            is_prepacked = True

        layer.cpu_linear = lambda x, weight, bias, _p=is_prepacked: (
            torch.ops.zentorch.zentorch_linear_unary(
                x, zen_weight, bias, is_weight_prepacked=_p
            )
        )
        if remove_weight:
            layer.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        return

    if envs.VLLM_CPU_SGL_KERNEL and check_cpu_sgl_kernel(N, K, dtype):
        packed_weight = torch.ops._C.convert_weight_packed(layer.weight)
        if getattr(layer, "bias", None) is not None:
            bias_f32 = layer.bias.to(torch.float32)
        else:
            bias_f32 = None
        layer.cpu_linear = lambda x, weight, bias: torch.ops._C.weight_packed_linear(
            x, packed_weight, bias_f32 if bias is not None else None, True
        )
        if remove_weight:
            layer.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        return
    elif (
        ops._supports_onednn
        and current_platform.get_cpu_architecture() != CpuArchEnum.POWERPC
    ):
        try:
            origin_weight = layer.weight
            handler = ops.create_onednn_mm(origin_weight.t(), 32)
            layer.cpu_linear = lambda x, weight, bias: ops.onednn_mm(handler, x, bias)
            if remove_weight:
                layer.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
            return
        except RuntimeError as e:
            logger.warning_once(
                "Failed to create oneDNN linear, fallback to torch linear."
                f" Exception: {e}"
            )

    # fallback case
    layer.cpu_linear = lambda x, weight, bias: torch.nn.functional.linear(
        x, weight, bias
    )


def cpu_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    return layer.cpu_linear(x, weight, bias)


def dispatch_unquantized_gemm() -> Callable[..., torch.Tensor]:
    if current_platform.is_rocm():
        return rocm_unquantized_gemm
    elif current_platform.is_cpu():
        return cpu_unquantized_gemm
    else:
        return default_unquantized_gemm

