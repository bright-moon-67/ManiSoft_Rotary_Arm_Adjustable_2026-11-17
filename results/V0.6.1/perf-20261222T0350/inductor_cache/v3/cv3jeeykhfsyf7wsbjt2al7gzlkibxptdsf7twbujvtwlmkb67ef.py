
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_pow_select_backward_slice_slice_backward_53', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5304}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_pow_select_backward_slice_slice_backward_53(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp16 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp2 = tmp0 * tmp1
    tmp4 = (tmp2 / tmp3)
    tmp6 = tl.full([1], 50.76142131979695, tl.float64)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp4 * tmp7
    tmp9 = tl.full([1], 8e-05, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = (tmp10 / tmp7)
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tmp17 = tmp2 + tmp16
    tmp18 = (tmp15 / tmp7)
    tmp19 = tmp18 * tmp3
    tmp20 = tmp17 + tmp19
    tmp21 = x1
    tmp22 = tl.full([1], 1, tl.int64)
    tmp23 = tmp21 >= tmp22
    tmp24 = tl.load(in_ptr5 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp25 = tl.full([1], -4e-05, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp23, tmp26, tmp27)
    tmp29 = tl.full([1], 0.0, tl.float64)
    tmp30 = tl.where(tmp23, tmp28, tmp29)
    tmp31 = tmp20 + tmp30
    tmp32 = x0
    tmp33 = tl.full([1], 1, tl.int64)
    tmp34 = tmp32 >= tmp33
    tmp35 = tmp34 & tmp23
    tmp36 = tl.load(in_ptr6 + ((-4) + x2), tmp35 & xmask, other=0.0)
    tmp37 = tl.load(in_ptr3 + (x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tl.full([1], 50.76142131979695, tl.float64)
    tmp39 = tmp37 * tmp38
    tmp40 = tl.load(in_ptr3 + ((-1) + x1), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp41 = tmp40 * tmp38
    tmp42 = tmp39 + tmp41
    tmp43 = tl.full([1], 0.5, tl.float64)
    tmp44 = tmp42 * tmp43
    tmp45 = tmp44 * tmp44
    tmp46 = tmp45 * tmp44
    tmp47 = (tmp36 / tmp46)
    tmp48 = tl.load(in_ptr7 + ((-4) + x2), tmp35 & xmask, other=0.0)
    tmp49 = tmp47 * tmp48
    tmp50 = -tmp49
    tmp51 = tmp50 * tmp43
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp35, tmp51, tmp52)
    tmp54 = tl.full([1], 0.0, tl.float64)
    tmp55 = tl.where(tmp34, tmp53, tmp54)
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp23, tmp55, tmp56)
    tmp58 = tl.where(tmp23, tmp57, tmp29)
    tmp59 = tl.full([1], 14, tl.int64)
    tmp60 = tmp21 < tmp59
    tmp61 = x0
    tmp62 = tl.full([1], 1, tl.int64)
    tmp63 = tmp61 >= tmp62
    tmp64 = tmp63 & tmp60
    tmp65 = tl.load(in_ptr6 + ((-1) + x2), tmp64 & xmask, other=0.0)
    tmp66 = tl.load(in_ptr3 + (1 + x1), tmp64 & xmask, eviction_policy='evict_last', other=0.0)
    tmp67 = tl.full([1], 50.76142131979695, tl.float64)
    tmp68 = tmp66 * tmp67
    tmp69 = tl.load(in_ptr3 + (x1), tmp64 & xmask, eviction_policy='evict_last', other=0.0)
    tmp70 = tmp69 * tmp67
    tmp71 = tmp68 + tmp70
    tmp72 = tl.full([1], 0.5, tl.float64)
    tmp73 = tmp71 * tmp72
    tmp74 = tmp73 * tmp73
    tmp75 = tmp74 * tmp73
    tmp76 = (tmp65 / tmp75)
    tmp77 = tl.load(in_ptr7 + ((-1) + x2), tmp64 & xmask, other=0.0)
    tmp78 = tmp76 * tmp77
    tmp79 = -tmp78
    tmp80 = tmp79 * tmp72
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp64, tmp80, tmp81)
    tmp83 = tl.full([1], 0.0, tl.float64)
    tmp84 = tl.where(tmp63, tmp82, tmp83)
    tmp85 = tl.full(tmp84.shape, 0.0, tmp84.dtype)
    tmp86 = tl.where(tmp60, tmp84, tmp85)
    tmp87 = tl.where(tmp60, tmp86, tmp29)
    tmp88 = tmp58 + tmp87
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
    tl.store(in_out_ptr1 + (x2), tmp31, xmask)
    tl.store(out_ptr0 + (x2), tmp88, xmask)
