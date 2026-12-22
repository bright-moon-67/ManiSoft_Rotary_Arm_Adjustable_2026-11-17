
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1236}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp35 = tl.load(in_ptr5 + (x2), xmask)
    tmp37 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_out_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr0 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr1 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp10 = tl.full([1], 2.0, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 * tmp11
    tmp13 = tl.load(in_ptr2 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], -4e-05, tl.float32)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp7, tmp16, tmp17)
    tmp19 = tl.full([1], 0.0, tl.float32)
    tmp20 = tl.where(tmp6, tmp18, tmp19)
    tmp21 = tmp3 + tmp20
    tmp22 = tl.load(in_ptr3 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp22 * tmp11
    tmp24 = tl.load(in_ptr4 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp25 = tmp23 + tmp24
    tmp26 = tmp25 * tmp15
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp7, tmp26, tmp27)
    tmp29 = tl.where(tmp6, tmp28, tmp19)
    tmp30 = tmp21 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp2, tmp30, tmp31)
    tmp33 = tl.full([1], 0.0, tl.float32)
    tmp34 = tl.where(tmp2, tmp32, tmp33)
    tmp36 = tmp34 * tmp35
    tmp38 = (tmp36 / tmp37)
    tl.store(in_out_ptr0 + (x2), tmp38, xmask)
