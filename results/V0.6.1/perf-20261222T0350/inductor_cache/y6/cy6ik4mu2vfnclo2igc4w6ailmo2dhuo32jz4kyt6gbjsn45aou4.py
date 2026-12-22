
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_out_ptr2': '*fp64', 'in_out_ptr3': '*fp64', 'in_out_ptr4': '*fp64', 'in_out_ptr5': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_sub_view_54', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3', 'in_out_ptr4', 'in_out_ptr5'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 13, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_sub_view_54(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_out_ptr4, in_out_ptr5, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_out_ptr3 + (x0), xmask)
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp8 = tl.load(in_ptr2 + (0))
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK])
    tmp13 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp19 = tl.load(in_ptr3 + (x0), xmask)
    tmp25 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp31 = tl.load(in_ptr4 + (x0), xmask)
    tmp37 = tl.load(in_out_ptr2 + (x0), xmask)
    tmp48 = tl.load(in_ptr5 + (x0), xmask)
    tmp54 = tl.load(in_out_ptr4 + (x0), xmask)
    tmp60 = tl.load(in_ptr6 + (x0), xmask)
    tmp66 = tl.load(in_out_ptr5 + (x0), xmask)
    tmp4 = tl.full([1], 1.0, tl.float64)
    tmp5 = tmp3 - tmp4
    tmp6 = tmp1 * tmp5
    tmp7 = tmp0 + tmp6
    tmp10 = tmp7 * tmp9
    tmp11 = -tmp10
    tmp12 = tmp7 + tmp11
    tmp14 = tmp13 * tmp5
    tmp15 = tmp12 + tmp14
    tmp16 = tmp15 * tmp9
    tmp17 = -tmp16
    tmp18 = tmp15 + tmp17
    tmp20 = tmp19 * tmp5
    tmp21 = tmp18 + tmp20
    tmp22 = tmp21 * tmp9
    tmp23 = -tmp22
    tmp24 = tmp21 + tmp23
    tmp26 = tmp25 * tmp5
    tmp27 = tmp24 + tmp26
    tmp28 = tmp27 * tmp9
    tmp29 = -tmp28
    tmp30 = tmp27 + tmp29
    tmp32 = tmp31 * tmp5
    tmp33 = tmp30 + tmp32
    tmp34 = tmp33 * tmp9
    tmp35 = -tmp34
    tmp36 = tmp33 + tmp35
    tmp38 = tmp37 * tmp5
    tmp39 = tmp36 + tmp38
    tmp40 = tmp10 + tmp16
    tmp41 = tmp40 + tmp22
    tmp42 = tmp41 + tmp28
    tmp43 = tmp42 + tmp34
    tmp44 = tmp39 * tmp9
    tmp45 = tmp43 + tmp44
    tmp46 = -tmp44
    tmp47 = tmp39 + tmp46
    tmp49 = tmp48 * tmp5
    tmp50 = tmp47 + tmp49
    tmp51 = tmp50 * tmp9
    tmp52 = -tmp51
    tmp53 = tmp50 + tmp52
    tmp55 = tmp54 * tmp5
    tmp56 = tmp53 + tmp55
    tmp57 = tmp56 * tmp9
    tmp58 = -tmp57
    tmp59 = tmp56 + tmp58
    tmp61 = tmp60 * tmp5
    tmp62 = tmp59 + tmp61
    tmp63 = tmp62 * tmp9
    tmp64 = -tmp63
    tmp65 = tmp62 + tmp64
    tmp67 = tmp66 * tmp5
    tmp68 = tmp65 + tmp67
    tmp69 = tmp45 + tmp51
    tmp70 = tmp69 + tmp57
    tmp71 = tmp70 + tmp63
    tmp72 = tmp68 * tmp9
    tmp73 = tmp71 + tmp72
    tmp74 = -tmp72
    tmp75 = tmp68 + tmp74
    tl.store(in_out_ptr3 + (x0), tmp73, xmask)
    tl.store(out_ptr0 + (x0), tmp75, xmask)
