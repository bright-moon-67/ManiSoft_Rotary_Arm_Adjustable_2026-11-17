
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mul_neg_sum_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 420}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mul_neg_sum_36(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp10 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (2))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp17 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (x0), xmask)
    tmp27 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp3 = (tmp0 / tmp2)
    tmp5 = tmp3 * tmp4
    tmp9 = (tmp6 / tmp8)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp5 + tmp11
    tmp16 = (tmp13 / tmp15)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp12 + tmp18
    tmp21 = tl.full([1], 50.76142131979695, tl.float32)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp3 * tmp22
    tmp24 = tl.full([1], 8e-05, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = -tmp25
    tmp28 = tmp26 * tmp27
    tmp29 = tmp9 * tmp22
    tmp30 = tmp29 * tmp24
    tmp31 = -tmp30
    tmp33 = tmp31 * tmp32
    tmp34 = tmp28 + tmp33
    tmp35 = tmp16 * tmp22
    tmp36 = tmp35 * tmp24
    tmp37 = -tmp36
    tmp39 = tmp37 * tmp38
    tmp40 = tmp34 + tmp39
    tmp41 = (tmp25 / tmp22)
    tmp43 = tmp41 * tmp42
    tmp44 = (tmp30 / tmp22)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp43 + tmp46
    tmp48 = (tmp36 / tmp22)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp47 + tmp50
    tl.store(out_ptr0 + (x0), tmp19, xmask)
    tl.store(out_ptr1 + (x0), tmp40, xmask)
    tl.store(out_ptr2 + (x0), tmp51, xmask)
