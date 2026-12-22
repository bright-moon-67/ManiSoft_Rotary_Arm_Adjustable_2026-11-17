
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_sub_42', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1105932}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_sub_42(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + (x1)
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp9 >= tmp12
    tmp17 = tl.full([1], 16, tl.int64)
    tmp18 = tmp9 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr1 + (x0 + 3*(x1) + 45*x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.where(tmp13, tmp15, tmp20)
    tmp22 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp6 & xmask, other=0.0)
    tmp23 = tl.full([1], 4e-05, tl.float32)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 + tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp6, tmp25, tmp26)
    tmp28 = tl.where(tmp4, tmp5, tmp27)
    tmp29 = x1
    tmp30 = tmp29 >= tmp1
    tmp31 = tmp29 < tmp3
    tmp32 = tl.load(in_ptr0 + (x0), tmp31 & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = tmp29 >= tmp3
    tmp34 = tmp29 < tmp7
    tmp35 = 1 + ((-1) + x1)
    tmp36 = tl.full([1], 0, tl.int64)
    tmp37 = tmp35 >= tmp36
    tmp38 = tl.full([1], 1, tl.int64)
    tmp39 = tmp35 < tmp38
    tmp40 = tmp39 & tmp33
    tmp41 = tl.load(in_ptr0 + (x0), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tmp35 >= tmp38
    tmp43 = tl.full([1], 16, tl.int64)
    tmp44 = tmp35 < tmp43
    tmp45 = tmp42 & tmp33
    tmp46 = tl.load(in_ptr1 + (x0 + 3*((-1) + x1) + 45*x2), tmp45 & xmask, other=0.0)
    tmp47 = tl.where(tmp39, tmp41, tmp46)
    tmp48 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp33 & xmask, other=0.0)
    tmp49 = tl.full([1], 4e-05, tl.float32)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp47 + tmp50
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp33, tmp51, tmp52)
    tmp54 = tl.where(tmp31, tmp32, tmp53)
    tmp55 = tmp28 - tmp54
    tl.store(out_ptr0 + (x3), tmp55, xmask)
