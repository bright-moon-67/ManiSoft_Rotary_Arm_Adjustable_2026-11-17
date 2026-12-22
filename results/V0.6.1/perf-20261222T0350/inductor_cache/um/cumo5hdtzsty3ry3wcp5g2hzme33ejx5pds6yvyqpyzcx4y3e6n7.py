
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1080}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp42 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.load(in_ptr1 + (0))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp2, tmp11, 0.0)
    tmp13 = tmp9 * tmp12
    tmp14 = tl.full([1], 8e-05, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.load(in_ptr2 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = (tmp15 / tmp16)
    tmp18 = -tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp2, tmp18, tmp19)
    tmp21 = x1
    tmp22 = tl.full([1], 16, tl.int64)
    tmp23 = tmp21 < tmp22
    tmp24 = x1
    tmp25 = tl.full([1], 1, tl.int64)
    tmp26 = tmp24 >= tmp25
    tmp27 = tmp26 & tmp23
    tmp28 = tl.load(in_ptr0 + (x2), tmp27 & xmask, other=0.0)
    tmp29 = tl.full([1], 0.0, tl.float32)
    tmp30 = tl.where(tmp26, tmp28, tmp29)
    tmp31 = tl.load(in_ptr1 + (0))
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK])
    tmp33 = tl.where(tmp23, tmp32, 0.0)
    tmp34 = tmp30 * tmp33
    tmp35 = tl.full([1], 8e-05, tl.float32)
    tmp36 = tmp34 * tmp35
    tmp37 = tl.load(in_ptr2 + (x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = (tmp36 / tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp23, tmp38, tmp39)
    tmp41 = tmp20 + tmp40
    tmp43 = tl.full([1], 50.76142131979695, tl.float32)
    tmp44 = tmp42 * tmp43
    tmp45 = (tmp41 / tmp44)
    tl.store(out_ptr0 + (x2), tmp41, xmask)
    tl.store(out_ptr1 + (x2), tmp45, xmask)
