### 旧权重测试集

| 权重 | 最后10最大(mm) | 成功率 | RMSE(mm) | 调节时间(s) | 超调(mm) | 动作变化 | 饱和比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| actor_critic | 13.862 | 0.000 | 12.344 | 0.300 | 5.628 | 0.00408 | 0.0000 |
| bptt | 12.200 | 0.000 | 11.614 | 0.300 | 4.084 | 0.00318 | 0.0000 |
| ppo | 11.853 | 0.000 | 11.772 | 0.300 | 2.797 | 0.00224 | 0.0000 |

### main_env_steps

| 方法 | 种子数 | 成功率 | 最后10最大(mm) | RMSE(mm) | 交互步 | 外层更新 | 优化器更新 | 墙钟(s) | 峰值显存(MiB) | GPU利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| actor_critic | 3 | 0.000±0.000 | 15.469 | 13.393±0.072 | 40960 | 8.0 | 24.0 | 118.8 | 607.9 | 不可用 |
| bptt | 3 | 0.000±0.000 | 12.992 | 12.026±0.560 | 40960 | 8.0 | 8.0 | 119.6 | 682.0 | 不可用 |
| ppo | 3 | 0.000±0.000 | 10.957 | 11.220±0.187 | 40960 | 8.0 | 32.0 | 30.9 | 42.7 | 不可用 |

### main_wall_seconds

| 方法 | 种子数 | 成功率 | 最后10最大(mm) | RMSE(mm) | 交互步 | 外层更新 | 优化器更新 | 墙钟(s) | 峰值显存(MiB) | GPU利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| actor_critic | 3 | 0.000±0.000 | 16.730 | 13.977±0.581 | 25600 | 5.0 | 15.0 | 74.0 | 607.9 | 不可用 |
| bptt | 3 | 0.000±0.000 | 12.992 | 12.026±0.560 | 25600 | 5.0 | 5.0 | 74.0 | 682.0 | 不可用 |
| ppo | 3 | 0.000±0.000 | 10.589 | 10.911±0.216 | 90453 | 17.7 | 70.7 | 63.8 | 42.7 | 不可用 |

### 时域扩容

| 时域 | 状态 | 梯度范数 | 验证成功率 | 验证RMSE(mm) | 墙钟(s) | 峰值显存(MiB) |
|---:|---|---:|---:|---:|---:|---:|
| 3 | ok | 1.1754 | 0.000 | 13.108 | 15.3 | 629.9 |
| 10 | ok | 1.9748 | 0.000 | 12.867 | 36.8 | 808.6 |
| 25 | ok | 11.1551 | 0.000 | 12.863 | 82.3 | 1193.5 |
| 50 | ok | 29.0563 | 0.000 | 12.874 | 165.1 | 1832.0 |
| 100 | ok | 57.3760 | 0.000 | 12.878 | 322.2 | 3110.0 |

### 扰动评估

| 策略 | 类别 | 成功率 | 最后10最大(mm) | RMSE(mm) | 成功率下降 | RMSE增量(mm) | 动作变化 | 饱和比例 | 恢复时间(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old_actor_critic | none | 0.000 | 13.862 | 12.344 | 0.000 | 0.000 | 0.00408 | 0.0000 | — |
| old_actor_critic | sensor_noise | 0.000 | 13.861 | 12.344 | 0.000 | -0.000 | 0.00408 | 0.0000 | — |
| old_actor_critic | communication_delay | 0.000 | 13.833 | 13.358 | 0.000 | 1.014 | 0.00418 | 0.0000 | — |
| old_actor_critic | material_drive | 0.000 | 14.268 | 12.821 | 0.000 | 0.477 | 0.00423 | 0.0000 | — |
| old_actor_critic | payload | 0.000 | 13.801 | 12.338 | 0.000 | -0.006 | 0.00416 | 0.0000 | — |
| old_actor_critic | combined | 0.000 | 13.752 | 13.485 | 0.000 | 1.141 | 0.00435 | 0.0000 | — |
| old_actor_critic | out_of_range | 0.000 | 19.122 | 18.080 | 0.000 | 5.736 | 0.00265 | 0.0000 | — |
| old_bptt | none | 0.000 | 12.200 | 11.614 | 0.000 | 0.000 | 0.00318 | 0.0000 | — |
| old_bptt | sensor_noise | 0.000 | 12.201 | 11.614 | 0.000 | 0.000 | 0.00319 | 0.0000 | — |
| old_bptt | communication_delay | 0.000 | 12.440 | 12.838 | 0.000 | 1.225 | 0.00324 | 0.0000 | — |
| old_bptt | material_drive | 0.000 | 12.695 | 12.056 | 0.000 | 0.442 | 0.00329 | 0.0000 | — |
| old_bptt | payload | 0.000 | 12.181 | 11.612 | 0.000 | -0.002 | 0.00323 | 0.0000 | — |
| old_bptt | combined | 0.000 | 12.485 | 12.996 | 0.000 | 1.382 | 0.00335 | 0.0000 | — |
| old_bptt | out_of_range | 0.000 | 19.351 | 18.425 | 0.000 | 6.811 | 0.00207 | 0.0000 | — |
| old_ppo | none | 0.000 | 11.853 | 11.772 | 0.000 | 0.000 | 0.00224 | 0.0000 | — |
| old_ppo | sensor_noise | 0.000 | 11.854 | 11.772 | 0.000 | 0.000 | 0.00225 | 0.0000 | — |
| old_ppo | communication_delay | 0.000 | 12.210 | 13.030 | 0.000 | 1.259 | 0.00227 | 0.0000 | — |
| old_ppo | material_drive | 0.000 | 12.425 | 12.167 | 0.000 | 0.395 | 0.00232 | 0.0000 | — |
| old_ppo | payload | 0.000 | 11.846 | 11.771 | 0.000 | -0.001 | 0.00227 | 0.0000 | — |
| old_ppo | combined | 0.000 | 12.353 | 13.213 | 0.000 | 1.441 | 0.00237 | 0.0000 | — |
| old_ppo | out_of_range | 0.000 | 19.545 | 18.764 | 0.000 | 6.992 | 0.00165 | 0.0000 | — |
| retrained_actor_critic | none | 0.000 | 15.134 | 13.389 | 0.000 | 0.000 | 0.01537 | 0.0000 | — |
| retrained_actor_critic | sensor_noise | 0.000 | 15.128 | 13.386 | 0.000 | -0.003 | 0.01537 | 0.0000 | — |
| retrained_actor_critic | communication_delay | 0.000 | 16.099 | 14.953 | 0.000 | 1.565 | 0.01606 | 0.0000 | — |
| retrained_actor_critic | material_drive | 0.000 | 15.187 | 13.714 | 0.000 | 0.326 | 0.01582 | 0.0000 | — |
| retrained_actor_critic | payload | 0.000 | 15.134 | 13.371 | 0.000 | -0.018 | 0.01546 | 0.0000 | — |
| retrained_actor_critic | combined | 0.000 | 15.926 | 14.945 | 0.000 | 1.556 | 0.01653 | 0.0000 | — |
| retrained_actor_critic | out_of_range | 0.000 | 18.158 | 16.872 | 0.000 | 3.484 | 0.00866 | 0.0000 | — |
| retrained_bptt | none | 0.000 | 11.941 | 11.531 | 0.000 | 0.000 | 0.00308 | 0.0000 | — |
| retrained_bptt | sensor_noise | 0.000 | 11.941 | 11.531 | 0.000 | -0.000 | 0.00309 | 0.0000 | — |
| retrained_bptt | communication_delay | 0.000 | 12.249 | 12.869 | 0.000 | 1.338 | 0.00302 | 0.0000 | — |
| retrained_bptt | material_drive | 0.000 | 12.320 | 11.958 | 0.000 | 0.427 | 0.00317 | 0.0000 | — |
| retrained_bptt | payload | 0.000 | 11.900 | 11.527 | 0.000 | -0.005 | 0.00311 | 0.0000 | — |
| retrained_bptt | combined | 0.000 | 12.267 | 13.016 | 0.000 | 1.485 | 0.00309 | 0.0000 | — |
| retrained_bptt | out_of_range | 0.000 | 19.312 | 18.424 | 0.000 | 6.893 | 0.00200 | 0.0000 | — |
| retrained_ppo | none | 0.000 | 10.812 | 11.161 | 0.000 | 0.000 | 0.00276 | 0.0000 | — |
| retrained_ppo | sensor_noise | 0.000 | 10.812 | 11.161 | 0.000 | -0.000 | 0.00278 | 0.0000 | — |
| retrained_ppo | communication_delay | 0.000 | 11.390 | 12.657 | 0.000 | 1.496 | 0.00279 | 0.0000 | — |
| retrained_ppo | material_drive | 0.000 | 11.276 | 11.517 | 0.000 | 0.356 | 0.00286 | 0.0000 | — |
| retrained_ppo | payload | 0.000 | 10.817 | 11.161 | 0.000 | 0.001 | 0.00279 | 0.0000 | — |
| retrained_ppo | combined | 0.000 | 11.481 | 12.809 | 0.000 | 1.649 | 0.00291 | 0.0000 | — |
| retrained_ppo | out_of_range | 0.000 | 19.445 | 18.619 | 0.000 | 7.458 | 0.00217 | 0.0000 | — |
| robust_combined | none | 0.000 | 12.232 | 11.709 | 0.000 | 0.000 | 0.00402 | 0.0000 | — |
| robust_combined | sensor_noise | 0.000 | 12.231 | 11.709 | 0.000 | -0.000 | 0.00403 | 0.0000 | — |
| robust_combined | communication_delay | 0.000 | 12.624 | 13.049 | 0.000 | 1.340 | 0.00408 | 0.0000 | — |
| robust_combined | material_drive | 0.000 | 12.594 | 12.129 | 0.000 | 0.420 | 0.00418 | 0.0000 | — |
| robust_combined | payload | 0.000 | 12.203 | 11.707 | 0.000 | -0.002 | 0.00408 | 0.0000 | — |
| robust_combined | combined | 0.000 | 12.590 | 13.181 | 0.000 | 1.473 | 0.00422 | 0.0000 | — |
| robust_combined | out_of_range | 0.000 | 19.202 | 18.249 | 0.000 | 6.540 | 0.00271 | 0.0000 | — |

### 任务评估

| 名称 | 任务/路径 | 成功率 | 最后10最大 | 轨迹RMSE(mm) | P95(mm) | 最大(mm) | 相位滞后(ms) | 动作变化 | 饱和比例 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| task_results/deformed/old_actor_critic | deformed_reach | 0.000 | 31.440 | 23.474 | — | — | — | 0.07926 | 0.0000 |
| task_results/deformed/old_bptt | deformed_reach | 0.000 | 30.775 | 22.630 | — | — | — | 0.06851 | 0.0000 |
| task_results/deformed/old_ppo | deformed_reach | 0.000 | 30.311 | 22.133 | — | — | — | 0.05943 | 0.0000 |
| task_results/deformed/trained_bptt | deformed_reach | 0.000 | 26.175 | 19.390 | — | — | — | 0.01860 | 0.0000 |
| task_results/switch/old_actor_critic | target_switch | 0.000 | 16.706 | 15.178 | — | — | — | 0.00431 | 0.0000 |
| task_results/switch/old_bptt | target_switch | 0.000 | 14.791 | 14.146 | — | — | — | 0.00334 | 0.0000 |
| task_results/switch/old_ppo | target_switch | 0.000 | 14.674 | 14.260 | — | — | — | 0.00239 | 0.0000 |
| task_results/switch/trained_bptt | target_switch | 0.000 | 11.441 | 12.693 | — | — | — | 0.00316 | 0.0000 |
| task_results/tracking/old_actor_critic_circle | tracking/None | — | — | 14.755 | 19.904 | 19.949 | -100.00 | 0.00336 | 0.0000 |
| task_results/tracking/old_actor_critic_line | tracking/None | — | — | 16.964 | 26.872 | 27.940 | 100.00 | 0.00295 | 0.0000 |
| task_results/tracking/old_actor_critic_sine | tracking/None | — | — | 17.391 | 27.209 | 28.012 | 100.00 | 0.00302 | 0.0000 |
| task_results/tracking/old_actor_critic_variable_speed | tracking/None | — | — | 19.148 | 26.872 | 27.842 | 100.00 | 0.00288 | 0.0000 |
| task_results/tracking/old_bptt_circle | tracking/None | — | — | 13.414 | 18.075 | 18.199 | 100.00 | 0.00259 | 0.0000 |
| task_results/tracking/old_bptt_line | tracking/None | — | — | 15.744 | 25.413 | 26.483 | 100.00 | 0.00228 | 0.0000 |
| task_results/tracking/old_bptt_sine | tracking/None | — | — | 16.191 | 25.731 | 26.535 | 100.00 | 0.00235 | 0.0000 |
| task_results/tracking/old_bptt_variable_speed | tracking/None | — | — | 18.012 | 25.395 | 26.366 | 100.00 | 0.00223 | 0.0000 |
| task_results/tracking/old_ppo_circle | tracking/None | — | — | 13.497 | 18.240 | 18.659 | 100.00 | 0.00185 | 0.0000 |
| task_results/tracking/old_ppo_line | tracking/None | — | — | 15.916 | 25.790 | 26.902 | 100.00 | 0.00162 | 0.0000 |
| task_results/tracking/old_ppo_sine | tracking/None | — | — | 16.426 | 26.162 | 26.946 | 100.00 | 0.00164 | 0.0000 |
| task_results/tracking/old_ppo_variable_speed | tracking/None | — | — | 18.296 | 25.777 | 26.787 | 100.00 | 0.00161 | 0.0000 |
| task_results/tracking/trained_ppo_circle | tracking/None | — | — | 11.179 | 16.175 | 18.557 | 100.00 | 0.00257 | 0.0000 |
| task_results/tracking/trained_ppo_line | tracking/None | — | — | 13.739 | 22.270 | 23.286 | 100.00 | 0.00254 | 0.0000 |
| task_results/tracking/trained_ppo_sine | tracking/None | — | — | 14.024 | 22.480 | 23.358 | 100.00 | 0.00267 | 0.0000 |
| task_results/tracking/trained_ppo_variable_speed | tracking/None | — | — | 16.207 | 22.281 | 23.195 | 100.00 | 0.00257 | 0.0000 |
| task_results/tracking_comdelay/trained_ppo_circle | tracking/None | — | — | 12.405 | 22.694 | 23.150 | 100.00 | 0.00238 | 0.0000 |

### 部署观测

| 名称 | 任务/路径 | 成功率 | 最后10最大 | 轨迹RMSE(mm) | P95(mm) | 最大(mm) | 相位滞后(ms) | 动作变化 | 饱和比例 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deploy/eval/candidate_best_action | reach | 0.000 | 9.915 | 10.668 | — | — | — | 0.00434 | 0.0000 |
| deploy/eval/candidate_best_filtered | reach | 0.000 | 9.880 | 10.669 | — | — | — | 0.00346 | 0.0000 |
| deploy/eval/old_actor_critic_action | reach | 0.000 | 14.053 | 12.470 | — | — | — | 0.00481 | 0.0000 |
| deploy/eval/old_actor_critic_filtered | reach | 0.000 | 13.933 | 12.352 | — | — | — | 0.00272 | 0.0000 |
| deploy/eval/old_bptt_action | reach | 0.000 | 12.292 | 11.684 | — | — | — | 0.00373 | 0.0000 |
| deploy/eval/old_bptt_filtered | reach | 0.000 | 12.252 | 11.621 | — | — | — | 0.00226 | 0.0000 |
| deploy/eval/old_ppo_action | reach | 0.000 | 11.914 | 11.809 | — | — | — | 0.00269 | 0.0000 |
| deploy/eval/old_ppo_filtered | reach | 0.000 | 11.880 | 11.777 | — | — | — | 0.00145 | 0.0000 |
| deploy/eval/retrained_action | reach | 0.000 | 12.352 | 11.765 | — | — | — | 0.00405 | 0.0000 |
| deploy/eval/retrained_filtered | reach | 0.000 | 12.369 | 11.744 | — | — | — | 0.00263 | 0.0000 |

### 原模型闭环

| 文件 | 目标(mm) | RMSE(mm) | 末误差(mm) | 最后10最大(mm) | 成功 |
|---|---|---:|---:|---:|---|
| diffmanisoft_0.json | [8.0, -4.0, -430.0] | 10.182 | 8.970 | 9.203 | False |
| diffmanisoft_1.json | [0.0, -4.0, -430.0] | 6.708 | 5.742 | 6.090 | False |
| diffmanisoft_2.json | [9.262, -1.162, -433.915] | 11.653 | 8.817 | 10.779 | False |
| reference_0.json | [8.0, -4.0, -430.0] | 10.182 | 8.970 | 9.203 | False |
| reference_1.json | [0.0, -4.0, -430.0] | 6.708 | 5.742 | 6.090 | False |
| reference_2.json | [9.262, -1.162, -433.915] | 11.653 | 8.817 | 10.779 | False |

