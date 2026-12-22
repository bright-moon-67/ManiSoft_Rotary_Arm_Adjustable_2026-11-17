
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_56', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4896}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_56(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp6 = tl.load(in_ptr0 + (0))
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_out_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([1], 0.0, tl.float64)
    tmp5 = tl.where(tmp2, tmp3, tmp4)
    tmp8 = tmp5 * tmp7
    tmp9 = tl.full([1], 15, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (x1), tmp10 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr2 + (x1), tmp10 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tl.load(in_ptr3 + (3 + x2), tmp10 & xmask, other=0.0)
    tmp15 = tl.load(in_ptr3 + (x2), tmp10 & xmask, other=0.0)
    tmp16 = tmp14 - tmp15
    tmp17 = tmp13 * tmp16
    tmp18 = -tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp10, tmp18, tmp19)
    tmp21 = tl.where(tmp10, tmp20, tmp4)
    tmp22 = tmp8 + tmp21
    tmp23 = tl.load(in_ptr1 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr2 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = (tmp23 / tmp24)
    tmp26 = tl.load(in_ptr3 + (x2), tmp2 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr3 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp28 = tmp26 - tmp27
    tmp29 = tmp25 * tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp2, tmp29, tmp30)
    tmp32 = tl.where(tmp2, tmp31, tmp4)
    tmp33 = tmp22 + tmp32
    tmp34 = x1
    tmp35 = tl.full([1], 1, tl.int64)
    tmp36 = tmp34 >= tmp35
    tmp37 = tmp36 & tmp2
    tmp38 = x1
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp37
    tmp42 = x1
    tmp43 = tl.full([1], 1, tl.int64)
    tmp44 = tmp42 >= tmp43
    tmp45 = tmp44 & tmp41
    tmp46 = tl.load(in_out_ptr1 + (x2), tmp45 & xmask, other=0.0)
    tmp47 = tl.full([1], 0.0, tl.float64)
    tmp48 = tl.where(tmp44, tmp46, tmp47)
    tmp49 = tl.full(tmp48.shape, 0.0, tmp48.dtype)
    tmp50 = tl.where(tmp41, tmp48, tmp49)
    tmp51 = tl.full([1], 0.0, tl.float64)
    tmp52 = tl.where(tmp40, tmp50, tmp51)
    tmp53 = tl.full([1], 15, tl.int64)
    tmp54 = tmp38 < tmp53
    tmp55 = tmp54 & tmp37
    tmp56 = tl.load(in_ptr4 + (x2), tmp55 & xmask, other=0.0)
    tmp57 = -tmp56
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp55, tmp57, tmp58)
    tmp60 = tl.where(tmp54, tmp59, tmp51)
    tmp61 = tmp52 + tmp60
    tmp62 = tl.load(in_ptr4 + ((-3) + x2), tmp41 & xmask, other=0.0)
    tmp63 = tl.where(tmp40, tmp62, tmp51)
    tmp64 = tmp61 + tmp63
    tmp65 = tl.full(tmp64.shape, 0.0, tmp64.dtype)
    tmp66 = tl.where(tmp37, tmp64, tmp65)
    tmp67 = tl.full([1], 0.0, tl.float64)
    tmp68 = tl.where(tmp36, tmp66, tmp67)
    tmp69 = tl.full(tmp68.shape, 0.0, tmp68.dtype)
    tmp70 = tl.where(tmp2, tmp68, tmp69)
    tmp71 = tl.where(tmp2, tmp70, tmp4)
    tmp72 = tl.load(in_ptr5 + (x2), tmp10 & xmask, other=0.0)
    tmp73 = -tmp72
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp10, tmp73, tmp74)
    tmp76 = tl.where(tmp10, tmp75, tmp4)
    tmp77 = tmp71 + tmp76
    tmp78 = tl.load(in_ptr5 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp79 = tl.where(tmp2, tmp78, tmp4)
    tmp80 = tmp77 + tmp79
    tmp81 = tl.full([1], 4e-05, tl.float64)
    tmp82 = tmp80 * tmp81
    tmp83 = tl.full(tmp82.shape, 0.0, tmp82.dtype)
    tmp84 = tl.where(tmp2, tmp82, tmp83)
    tmp85 = tl.where(tmp2, tmp84, tmp4)
    tmp86 = tmp33 + tmp85
    tmp87 = tl.where(tmp2, tmp80, tmp4)
    tl.store(in_out_ptr0 + (x2), tmp86, xmask)
    tl.store(out_ptr0 + (x2), tmp87, xmask)
