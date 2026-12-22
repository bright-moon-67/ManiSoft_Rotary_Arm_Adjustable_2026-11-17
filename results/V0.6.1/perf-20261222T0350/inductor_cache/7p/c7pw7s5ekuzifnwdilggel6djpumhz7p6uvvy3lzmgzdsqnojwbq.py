
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_out_ptr3': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 4, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3264}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp13 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (((2 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr4 + (x2), xmask)
    tmp20 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp21 = tl.load(in_ptr1 + (((1 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp30 = tl.load(in_ptr5 + (x2), xmask)
    tmp39 = tl.load(in_out_ptr2 + (x2), xmask)
    tmp42 = tl.load(in_ptr6 + (x2), xmask)
    tmp45 = tl.load(in_ptr7 + (x2), xmask)
    tmp47 = tl.load(in_out_ptr3 + (x2), xmask)
    tmp49 = tl.load(in_ptr8 + (x2), xmask)
    tmp52 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = (tmp0 / tmp1)
    tmp4 = tl.full([1], 50.76142131979695, tl.float32)
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 * tmp5
    tmp7 = tl.full([1], 8e-05, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = (tmp8 / tmp5)
    tmp11 = tmp9 * tmp10
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp15 * tmp5
    tmp17 = tmp16 * tmp7
    tmp18 = tmp12 * tmp17
    tmp22 = (tmp20 / tmp21)
    tmp23 = tmp22 * tmp5
    tmp24 = tmp23 * tmp7
    tmp25 = tmp19 * tmp24
    tmp26 = tmp18 - tmp25
    tmp27 = tmp11 + tmp26
    tmp29 = tmp24 * tmp28
    tmp31 = tmp17 * tmp30
    tmp32 = tmp29 - tmp31
    tmp33 = tmp0 + tmp32
    tmp34 = (tmp27 / tmp5)
    tmp35 = tmp34 * tmp1
    tmp36 = tmp33 + tmp35
    tmp37 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp38 = tmp24 * tmp37
    tmp40 = tmp38 * tmp39
    tmp41 = tmp17 * tmp37
    tmp43 = tmp41 * tmp42
    tmp44 = tmp40 - tmp43
    tmp46 = tmp44 + tmp45
    tmp48 = tmp47 * tmp41
    tmp50 = tmp49 * tmp38
    tmp51 = tmp48 - tmp50
    tmp53 = tmp46 * tmp52
    tmp54 = tmp53 * tmp5
    tmp55 = tmp51 + tmp54
    tl.store(in_out_ptr0 + (x2), tmp27, xmask)
    tl.store(in_out_ptr1 + (x2), tmp36, xmask)
    tl.store(in_out_ptr2 + (x2), tmp46, xmask)
    tl.store(in_out_ptr3 + (x2), tmp55, xmask)
