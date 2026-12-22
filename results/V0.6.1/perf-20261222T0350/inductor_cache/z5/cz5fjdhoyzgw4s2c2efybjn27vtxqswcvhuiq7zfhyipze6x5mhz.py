
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_pow_squeeze_sub_view_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 24, 'num_store': 5, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5400}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_pow_squeeze_sub_view_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp33 = tl.load(in_ptr4 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr5 + (x2), xmask)
    tmp36 = tl.load(in_ptr6 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr6 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp44 = tl.load(in_ptr7 + (((1 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr8 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp48 = tl.load(in_ptr8 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr7 + (((2 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp56 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr8 + (x2), xmask)
    tmp59 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr10 + (x1), xmask, eviction_policy='evict_last')
    tmp63 = tl.load(in_ptr11 + (3*x1), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr11 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr11 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp2 = (tmp0 / tmp1)
    tmp3 = x1
    tmp4 = tl.full([1], 0, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tl.full([1], 14, tl.int64)
    tmp7 = tmp3 < tmp6
    tmp8 = tl.load(in_ptr2 + (x0 + 3*(x1)), tmp7 & xmask, other=0.0)
    tmp9 = tmp3 >= tmp6
    tmp10 = tl.full([1], 15, tl.int64)
    tmp11 = tmp3 < tmp10
    tmp12 = tl.full([1], 0.0, tl.float64)
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp9, tmp12, tmp13)
    tmp15 = tl.where(tmp7, tmp8, tmp14)
    tmp16 = (-1) + x1
    tmp17 = tmp16 >= tmp4
    tmp18 = tl.load(in_ptr2 + ((-3) + x2), tmp17 & xmask, other=0.0)
    tmp19 = tmp15 - tmp18
    tmp20 = tl.load(in_ptr3 + ((-3) + 3*x1 + (((1 + x0) % 3))), tmp17 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr2 + ((-3) + 3*x1 + (((2 + x0) % 3))), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 * tmp21
    tmp23 = tl.load(in_ptr3 + ((-3) + 3*x1 + (((2 + x0) % 3))), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr2 + ((-3) + 3*x1 + (((1 + x0) % 3))), tmp17 & xmask, other=0.0)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 - tmp25
    tmp27 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tl.full(tmp28.shape, 0.0, tmp28.dtype)
    tmp30 = tl.where(tmp17, tmp28, tmp29)
    tmp31 = tmp19 + tmp30
    tmp35 = tmp31 + tmp34
    tmp37 = tmp32 * tmp36
    tmp39 = tmp33 * tmp38
    tmp40 = tmp37 - tmp39
    tmp41 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp42 = tmp40 * tmp41
    tmp43 = tmp35 + tmp42
    tmp46 = tmp44 * tmp45
    tmp47 = (tmp46 / tmp1)
    tmp49 = tmp47 * tmp48
    tmp51 = tmp50 * tmp48
    tmp52 = (tmp51 / tmp1)
    tmp53 = tmp52 * tmp45
    tmp54 = tmp49 - tmp53
    tmp55 = tmp43 + tmp54
    tmp57 = libdevice.pow(tmp56, tmp1)
    tmp60 = tmp59 * tmp58
    tmp61 = (tmp60 / tmp1)
    tmp64 = tmp63 * tmp63
    tmp66 = tmp65 * tmp65
    tmp67 = tmp64 + tmp66
    tmp69 = tmp68 * tmp68
    tmp70 = tmp67 + tmp69
    tmp71 = libdevice.sqrt(tmp70)
    tmp72 = tmp71 * tmp41
    tmp73 = (tmp62 / tmp72)
    tmp74 = tmp61 * tmp73
    tmp75 = (tmp74 / tmp1)
    tmp76 = tmp55 + tmp75
    tmp77 = tl.full([1], 8e-05, tl.float64)
    tmp78 = tmp76 * tmp77
    tmp79 = tmp78 * tmp1
    tmp80 = (tmp79 / tmp59)
    tmp81 = tmp58 + tmp80
    tmp82 = tmp81 * tmp57
    tl.store(out_ptr0 + (x2), tmp2, xmask)
    tl.store(out_ptr1 + (x2), tmp32, xmask)
    tl.store(out_ptr2 + (x2), tmp33, xmask)
    tl.store(out_ptr3 + (x2), tmp57, xmask)
    tl.store(in_out_ptr0 + (x2), tmp82, xmask)
