
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'in_ptr17': '*fp64', 'in_ptr18': '*fp64', 'in_ptr19': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_8', 'mutated_arg_names': ['in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 63, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1304}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_8(in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp20 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr3 + (0))
    tmp23 = tl.broadcast_to(tmp22, [XBLOCK])
    tmp25 = tl.load(in_ptr4 + (x0), xmask)
    tmp30 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr3 + (1))
    tmp48 = tl.broadcast_to(tmp47, [XBLOCK])
    tmp51 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp69 = tl.load(in_ptr3 + (2))
    tmp70 = tl.broadcast_to(tmp69, [XBLOCK])
    tmp73 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp80 = tl.load(in_ptr6 + (0))
    tmp81 = tl.broadcast_to(tmp80, [XBLOCK])
    tmp83 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp86 = tl.load(in_ptr6 + (1))
    tmp87 = tl.broadcast_to(tmp86, [XBLOCK])
    tmp89 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp93 = tl.load(in_ptr6 + (2))
    tmp94 = tl.broadcast_to(tmp93, [XBLOCK])
    tmp96 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp101 = tl.load(in_ptr9 + (3*x0), xmask, eviction_policy='evict_last')
    tmp103 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp105 = tl.load(in_ptr9 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp108 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp110 = tl.load(in_ptr9 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp115 = tl.load(in_ptr10 + (3*x0), xmask, eviction_policy='evict_last')
    tmp118 = tl.load(in_ptr10 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp122 = tl.load(in_ptr10 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp126 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp130 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp135 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp179 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp181 = tl.load(in_ptr14 + (3*x0), xmask, eviction_policy='evict_last')
    tmp184 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp186 = tl.load(in_ptr14 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp190 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp192 = tl.load(in_ptr14 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp197 = tl.load(in_ptr15 + (3*x0), xmask, eviction_policy='evict_last')
    tmp198 = tl.load(in_ptr16 + (3*x0), xmask, eviction_policy='evict_last')
    tmp200 = tl.load(in_ptr15 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp201 = tl.load(in_ptr16 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp204 = tl.load(in_ptr15 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp205 = tl.load(in_ptr16 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp209 = tl.load(in_ptr17 + (3*x0), xmask, eviction_policy='evict_last')
    tmp211 = tl.load(in_ptr18 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp212 = tl.load(in_ptr18 + (3*x0), xmask, eviction_policy='evict_last')
    tmp217 = tl.load(in_ptr17 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp219 = tl.load(in_ptr18 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp220 = tl.load(in_ptr18 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp226 = tl.load(in_ptr17 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp228 = tl.load(in_ptr18 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp229 = tl.load(in_ptr18 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp236 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp237 = tl.load(in_ptr19 + (x0), xmask)
    tmp0 = x0
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3*x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp4 = x0
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr1 + ((-3) + 3*x0), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.full([1], -4e-05, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp7, tmp10, tmp11)
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tl.where(tmp6, tmp12, tmp13)
    tmp15 = tmp3 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp2, tmp15, tmp16)
    tmp18 = tl.full([1], 0.0, tl.float64)
    tmp19 = tl.where(tmp2, tmp17, tmp18)
    tmp21 = tmp19 * tmp20
    tmp24 = tmp23 == tmp18
    tmp26 = tl.full([1], 50.76142131979695, tl.float64)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp27 >= tmp18
    tmp29 = tmp24 & tmp28
    tmp31 = libdevice.log(tmp23)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.where(tmp29, tmp18, tmp32)
    tmp34 = tmp21 * tmp33
    tmp35 = tl.load(in_ptr0 + (1 + 3*x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp36 = tl.load(in_ptr1 + ((-2) + 3*x0), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp36 * tmp9
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp7, tmp37, tmp38)
    tmp40 = tl.where(tmp6, tmp39, tmp13)
    tmp41 = tmp35 + tmp40
    tmp42 = tl.full(tmp41.shape, 0.0, tmp41.dtype)
    tmp43 = tl.where(tmp2, tmp41, tmp42)
    tmp44 = tl.where(tmp2, tmp43, tmp18)
    tmp46 = tmp44 * tmp45
    tmp49 = tmp48 == tmp18
    tmp50 = tmp49 & tmp28
    tmp52 = libdevice.log(tmp48)
    tmp53 = tmp51 * tmp52
    tmp54 = tl.where(tmp50, tmp18, tmp53)
    tmp55 = tmp46 * tmp54
    tmp56 = tmp34 + tmp55
    tmp57 = tl.load(in_ptr0 + (2 + 3*x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp58 = tl.load(in_ptr1 + ((-1) + 3*x0), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp59 = tmp58 * tmp9
    tmp60 = tl.full(tmp59.shape, 0.0, tmp59.dtype)
    tmp61 = tl.where(tmp7, tmp59, tmp60)
    tmp62 = tl.where(tmp6, tmp61, tmp13)
    tmp63 = tmp57 + tmp62
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp2, tmp63, tmp64)
    tmp66 = tl.where(tmp2, tmp65, tmp18)
    tmp68 = tmp66 * tmp67
    tmp71 = tmp70 == tmp18
    tmp72 = tmp71 & tmp28
    tmp74 = libdevice.log(tmp70)
    tmp75 = tmp73 * tmp74
    tmp76 = tl.where(tmp72, tmp18, tmp75)
    tmp77 = tmp68 * tmp76
    tmp78 = tmp56 + tmp77
    tmp79 = tmp19 * tmp30
    tmp82 = (tmp79 / tmp81)
    tmp84 = tmp82 * tmp83
    tmp85 = tmp44 * tmp51
    tmp88 = (tmp85 / tmp87)
    tmp90 = tmp88 * tmp89
    tmp91 = tmp84 + tmp90
    tmp92 = tmp66 * tmp73
    tmp95 = (tmp92 / tmp94)
    tmp97 = tmp95 * tmp96
    tmp98 = tmp91 + tmp97
    tmp100 = (tmp99 / tmp27)
    tmp102 = tmp100 * tmp101
    tmp104 = (tmp103 / tmp27)
    tmp106 = tmp104 * tmp105
    tmp107 = tmp102 + tmp106
    tmp109 = (tmp108 / tmp27)
    tmp111 = tmp109 * tmp110
    tmp112 = tmp107 + tmp111
    tmp113 = tmp78 + tmp98
    tmp114 = -tmp99
    tmp116 = tmp114 * tmp115
    tmp117 = -tmp103
    tmp119 = tmp117 * tmp118
    tmp120 = tmp116 + tmp119
    tmp121 = -tmp108
    tmp123 = tmp121 * tmp122
    tmp124 = tmp120 + tmp123
    tmp125 = tmp113 + tmp124
    tmp127 = -tmp126
    tmp128 = (tmp101 / tmp27)
    tmp129 = tmp127 * tmp128
    tmp131 = -tmp130
    tmp132 = (tmp105 / tmp27)
    tmp133 = tmp131 * tmp132
    tmp134 = tmp129 + tmp133
    tmp136 = -tmp135
    tmp137 = (tmp110 / tmp27)
    tmp138 = tmp136 * tmp137
    tmp139 = tmp134 + tmp138
    tmp140 = tmp125 + tmp139
    tmp141 = tl.full([1], 14, tl.int64)
    tmp142 = tmp0 < tmp141
    tmp143 = tl.load(in_ptr12 + (x0), tmp142 & xmask, other=0.0)
    tmp144 = tl.load(in_ptr4 + (1 + x0), tmp142 & xmask, other=0.0)
    tmp145 = tl.full([1], 50.76142131979695, tl.float64)
    tmp146 = tmp144 * tmp145
    tmp147 = tl.load(in_ptr4 + (x0), tmp142 & xmask, other=0.0)
    tmp148 = tmp147 * tmp145
    tmp149 = tmp146 + tmp148
    tmp150 = tl.full([1], 0.5, tl.float64)
    tmp151 = tmp149 * tmp150
    tmp152 = tmp151 * tmp151
    tmp153 = tl.full([1], 3.0, tl.float64)
    tmp154 = tmp152 * tmp153
    tmp155 = tmp143 * tmp154
    tmp156 = tmp155 * tmp150
    tmp157 = tl.full(tmp156.shape, 0.0, tmp156.dtype)
    tmp158 = tl.where(tmp142, tmp156, tmp157)
    tmp159 = tl.where(tmp142, tmp158, tmp18)
    tmp160 = tmp140 + tmp159
    tmp161 = tl.load(in_ptr12 + ((-1) + x0), tmp2 & xmask, other=0.0)
    tmp162 = tl.load(in_ptr4 + (x0), tmp2 & xmask, other=0.0)
    tmp163 = tl.full([1], 50.76142131979695, tl.float64)
    tmp164 = tmp162 * tmp163
    tmp165 = tl.load(in_ptr4 + ((-1) + x0), tmp2 & xmask, other=0.0)
    tmp166 = tmp165 * tmp163
    tmp167 = tmp164 + tmp166
    tmp168 = tl.full([1], 0.5, tl.float64)
    tmp169 = tmp167 * tmp168
    tmp170 = tmp169 * tmp169
    tmp171 = tl.full([1], 3.0, tl.float64)
    tmp172 = tmp170 * tmp171
    tmp173 = tmp161 * tmp172
    tmp174 = tmp173 * tmp168
    tmp175 = tl.full(tmp174.shape, 0.0, tmp174.dtype)
    tmp176 = tl.where(tmp2, tmp174, tmp175)
    tmp177 = tl.where(tmp2, tmp176, tmp18)
    tmp178 = tmp160 + tmp177
    tmp180 = -tmp179
    tmp182 = (tmp181 / tmp27)
    tmp183 = tmp180 * tmp182
    tmp185 = -tmp184
    tmp187 = (tmp186 / tmp27)
    tmp188 = tmp185 * tmp187
    tmp189 = tmp183 + tmp188
    tmp191 = -tmp190
    tmp193 = (tmp192 / tmp27)
    tmp194 = tmp191 * tmp193
    tmp195 = tmp189 + tmp194
    tmp196 = tmp178 + tmp195
    tmp199 = tmp197 * tmp198
    tmp202 = tmp200 * tmp201
    tmp203 = tmp199 + tmp202
    tmp206 = tmp204 * tmp205
    tmp207 = tmp203 + tmp206
    tmp208 = tmp196 + tmp207
    tmp210 = -tmp209
    tmp213 = tmp211 - tmp212
    tmp214 = (tmp213 / tmp25)
    tmp215 = (tmp214 / tmp25)
    tmp216 = tmp210 * tmp215
    tmp218 = -tmp217
    tmp221 = tmp219 - tmp220
    tmp222 = (tmp221 / tmp25)
    tmp223 = (tmp222 / tmp25)
    tmp224 = tmp218 * tmp223
    tmp225 = tmp216 + tmp224
    tmp227 = -tmp226
    tmp230 = tmp228 - tmp229
    tmp231 = (tmp230 / tmp25)
    tmp232 = (tmp231 / tmp25)
    tmp233 = tmp227 * tmp232
    tmp234 = tmp225 + tmp233
    tmp235 = -tmp112
    tmp238 = (tmp236 / tmp237)
    tmp239 = tmp235 * tmp238
    tmp240 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp241 = tmp239 * tmp240
    tmp242 = tmp241 + tmp234
    tmp243 = tmp208 * tmp26
    tmp244 = tmp242 + tmp243
    tl.store(out_ptr1 + (x0), tmp112, xmask)
    tl.store(in_out_ptr1 + (x0), tmp244, xmask)
