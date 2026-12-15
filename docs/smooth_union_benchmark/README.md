# 三维点云走廊评测

**10 张地图，30 条三维路线，累计 1,229.17 m。** W 与 H3 各生成成功 30 次，W 另通过 30 次独立库审计和 30 次原始体素八角点审计。FIRI 的 30 次调用均输出多面体，21 次通过演示程序的首尾端点检查。

[机器可读总表](summary.csv)　[完整指标与分组统计](summary.json)　[场景目录](scenes/)　[Perlin 场图与梯度图](perlin_field_vis/perlin_signed_field.png)　[交互式 3D 网页](web3d/README.md)

| [洞穴爬升](scenes/cave/long_comparison.png) | [三层楼梯](scenes/stairs_multifloor/long_comparison.png) | [螺旋中庭](scenes/spiral_ramp_atrium/long_comparison.png) |
|---|---|---|
| ![洞穴](scenes/cave/long_comparison.png) | ![楼梯](scenes/stairs_multifloor/long_comparison.png) | ![中庭](scenes/spiral_ramp_atrium/long_comparison.png) |

## 主要发现

- **生成与查询。** W 生成时间中位为 1.81 ms，P95 为 7.76 ms。逐例计算耗时比再取中位，H3 为 W 的 5.90 倍，21 条通过端点检查的 FIRI 为 W 的 3.13 倍。W 在每例上的生成用时最短。内、边、外三组查询中位为 347、307、344 ns。4,838,400 次计时查询中普通 `operator new` 计数为 0。
- **覆盖与代价。** W 的完整体积在 30 例中均大于 H3，逐例体积比中位为 2.11。W 覆盖 H3 的体积比例中位为 99.65%，最低是洞穴短线的 95.35%。多出的体积没有补齐所有局部缺口。空图的斜向走廊可见轴对齐局部框留下的台阶轮廓。H3 的椭圆扫掠轮廓在开阔区域更紧凑、连贯。
- **FIRI 失败。** 洞穴三例、森林短中线、随机图短长线、办公室中长线共 9 例出现 `ENDPOINT_OUTSIDE`，全部涉及起点，其中两例也涉及终点。最大超限约 0.469 m。W 对成功 FIRI 的覆盖中位为 99.22%，计入全部 30 例的原始多面体时为 98.83%。办公室长线虽覆盖原始 FIRI 约 99.79%，FIRI 终点仍超出末个多面体约 0.457 m。
- **种子完整性。** 在端点检查通过的 21 例中，仍有 14 例的原始种子部分落在 FIRI 并集外。螺旋中庭长线的这一段长合计 8.49 m。侵蚀和捷径化后的多面体不必覆盖每段原始折线，这个诊断不等于走廊断开。若下游要求整条原始种子可行，需要单独检查。
- **高差与曲率。** 楼梯长线 113.98 m，累计上升、下降各 10 m。中庭长线 ΔZ 达 13.25 m。高差组三种方法均通过。零面 κ95 最高的是洞穴中线 6.31 m⁻¹，洞穴长线 κ99 达 18.02 m⁻¹。窄缝与多面交界的尖曲率仍值得检查。本次只测 W 曲率，不以体积或图片推断 H3 与 W 的曲率优劣。
- **网格长尾。** 网格提取中位为 73.46 ms，P95 为 439.32 ms，最慢为柱林中线 485.27 ms。7 例耗时超过 150 ms，均曾使用稀疏格点表。其中空图和柱林的中、长线还触发交点超限重试。即使空图长线生成仅需 0.016 ms，网格仍需 376.22 ms，最终格距约 0.384 m。可优先评估按块稠密存储和交点数量预估。网格与生成应分开计时。

## 分组统计

每行给出该组逐例指标的中位数，每条路线等权。三种生成时间含失败尝试。表内 F 覆盖率仅统计成功的 FIRI。各组 W、H3、两项 W 审计和网格均为全过。经典组按点云来源划分，包含空图和洞穴。室内组含办公室和梁架迷宫。高差组含楼梯、中庭和山地。


| 分组 | 例数 | FIRI 成功 | 长度 / ΔZ m | W / H3 / FIRI ms | W 查询 ns | W 核心 / 完整 / H3 m³ | 覆盖 H / F % | κ95 m⁻¹ | 网格 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部 | 30 | 21/30 | 33.93 / 3.62 | 1.81 / 12.19 / 6.30 | 347 / 307 / 344 | 880.4 / 1028.1 / 488.3 | 99.65 / 99.22 | 4.56 | 73.46 |
| 短 | 10 | 7/10 | 12.43 / 2.50 | 0.85 / 4.93 / 2.45 | 281 / 249 / 281 | 316.8 / 435.1 / 212.7 | 98.75 / 98.68 | 4.70 | 35.02 |
| 中 | 10 | 7/10 | 33.93 / 4.88 | 2.29 / 12.92 / 6.30 | 365 / 329 / 387 | 735.9 / 884.6 / 474.7 | 99.65 / 99.15 | 4.54 | 81.40 |
| 长 | 10 | 7/10 | 74.94 / 7.50 | 5.29 / 26.90 / 13.69 | 404 / 363 / 422 | 2064.6 / 2242.8 / 1117.7 | 99.79 / 99.37 | 4.54 | 100.78 |
| 经典 | 15 | 8/15 | 34.24 / 4.00 | 1.29 / 12.81 / 7.00 | 353 / 310 / 345 | 890.9 / 1035.5 / 447.8 | 98.46 / 99.87 | 5.57 | 88.90 |
| 室内 | 6 | 4/6 | 27.78 / 2.00 | 1.67 / 10.24 / 4.75 | 301 / 248 / 306 | 677.8 / 797.4 / 437.9 | 99.86 / 99.26 | 4.59 | 60.60 |
| 高差起伏 | 9 | 9/9 | 34.62 / 6.75 | 2.38 / 14.27 / 6.52 | 372 / 358 / 430 | 1542.1 / 1860.6 / 661.9 | 99.70 / 98.92 | 4.50 | 62.67 |

## 三十条路线

✓ 表示生成成功。双审依次是 W 库审计和独立体素八角点审计。查询顺序为内、边、外。ΔZ 是种子最高点与最低点之差。κ95 为该例零面最大绝对主曲率的第 95 百分位。覆盖 H / F 以 H3 / FIRI 各自的体积为分母。† 表示 FIRI 未通过端点检查，图中蓝色多面体和该项覆盖率仅供诊断。 点击首列可打开高清大图。

| 图 | 长度 / ΔZ m | W ms | H3 ms | FIRI ms | W 查询 ns | 双审 | W 核心 / 完整 / H3 m³ | 覆盖 H / F % | κ95 m⁻¹ | 网格 ms | 三角面 |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| [blank 短](scenes/blank/short_comparison.png) | 11.97 / 2.50 | ✓ 0.002 | ✓ 1.96 | ✓ 0.093 | 103/76/79 | ✓✓ | 1109.8 / 1689.5 / 659.7 | 100.00 / 99.96 | 1.08 | 40.54 | 272,224 |
| [blank 中](scenes/blank/medium_comparison.png) | 34.24 / 4.00 | ✓ 0.008 | ✓ 5.19 | ✓ 0.25 | 138/99/96 | ✓✓ | 4301.5 / 4823.4 / 2103.8 | 99.81 / 99.88 | 0.83 | 447.04 | 220,480 |
| [blank 长](scenes/blank/long_comparison.png) | 78.35 / 8.00 | ✓ 0.016 | ✓ 12.81 | ✓ 0.56 | 150/101/109 | ✓✓ | 9943.3 / 10564.9 / 4203.6 | 100.00 / 99.86 | 0.81 | 376.22 | 217,584 |
| [cave 短](scenes/cave/short_comparison.png) | 14.81 / 6.25 | ✓ 1.56 | ✓ 7.91 | 端点失败 7.37 | 353/314/343 | ✓✓ | 306.0 / 398.7 / 195.6 | 95.35 / 89.52† | 5.96 | 53.50 | 197,752 |
| [cave 中](scenes/cave/medium_comparison.png) | 32.82 / 9.25 | ✓ 3.16 | ✓ 18.95 | 端点失败 11.38 | 385/341/381 | ✓✓ | 602.0 / 682.9 / 322.6 | 96.94 / 92.36† | 6.31 | 78.45 | 228,044 |
| [cave 长](scenes/cave/long_comparison.png) | 77.59 / 10.00 | ✓ 9.06 | ✓ 44.23 | 端点失败 30.84 | 403/368/414 | ✓✓ | 1361.6 / 1435.9 / 729.6 | 97.63 / 89.86† | 6.14 | 429.89 | 269,932 |
| [forest 短](scenes/forest/short_comparison.png) | 12.60 / 1.75 | ✓ 1.29 | ✓ 6.18 | 端点失败 7.00 | 363/310/345 | ✓✓ | 167.9 / 169.7 / 65.3 | 98.05 / 94.52† | 5.74 | 27.93 | 106,364 |
| [forest 中](scenes/forest/medium_comparison.png) | 33.62 / 4.50 | ✓ 2.72 | ✓ 17.16 | 端点失败 13.70 | 409/366/416 | ✓✓ | 395.1 / 406.0 / 218.1 | 96.45 / 88.25† | 5.68 | 418.48 | 211,188 |
| [forest 长](scenes/forest/long_comparison.png) | 71.52 / 3.50 | ✓ 6.54 | ✓ 37.36 | ✓ 35.02 | 550/518/586 | ✓✓ | 1039.6 / 1080.9 / 531.2 | 97.40 / 95.47 | 5.64 | 397.25 | 277,260 |
| [Pillar 短](scenes/Pillar/short_comparison.png) | 12.75 / 2.50 | ✓ 0.42 | ✓ 3.89 | ✓ 1.80 | 188/184/214 | ✓✓ | 721.6 / 1035.5 / 414.3 | 99.04 / 98.15 | 4.23 | 48.29 | 273,332 |
| [Pillar 中](scenes/Pillar/medium_comparison.png) | 36.02 / 5.75 | ✓ 0.66 | ✓ 8.77 | ✓ 2.53 | 254/191/231 | ✓✓ | 3534.2 / 3913.7 / 1585.7 | 99.69 / 99.99 | 2.61 | 485.27 | 230,108 |
| [Pillar 长](scenes/Pillar/long_comparison.png) | 72.28 / 7.00 | ✓ 1.23 | ✓ 16.24 | ✓ 4.56 | 283/237/262 | ✓✓ | 8290.8 / 8767.5 / 3439.8 | 99.99 / 99.89 | 2.77 | 406.61 | 230,320 |
| [random_map_150 短](scenes/random_map_150/short_comparison.png) | 13.32 / 2.00 | ✓ 0.94 | ✓ 5.59 | 端点失败 3.42 | 349/304/366 | ✓✓ | 202.0 / 246.5 / 113.8 | 98.46 / 96.27† | 5.57 | 29.49 | 126,760 |
| [random_map_150 中](scenes/random_map_150/medium_comparison.png) | 39.58 / 1.00 | ✓ 2.23 | ✓ 16.30 | ✓ 7.07 | 415/371/415 | ✓✓ | 469.7 / 523.1 / 294.4 | 98.63 / 95.91 | 5.18 | 66.76 | 215,988 |
| [random_map_150 长](scenes/random_map_150/long_comparison.png) | 66.92 / 2.50 | ✓ 3.24 | ✓ 26.93 | 端点失败 13.89 | 404/355/392 | ✓✓ | 890.9 / 942.8 / 447.8 | 97.88 / 93.04† | 6.22 | 88.90 | 294,392 |
| [indoor_office 短](scenes/indoor_office/short_comparison.png) | 8.40 / 0.75 | ✓ 0.31 | ✓ 3.44 | ✓ 1.38 | 161/127/160 | ✓✓ | 211.3 / 279.4 / 150.1 | 98.22 / 93.17 | 4.44 | 14.79 | 107,308 |
| [indoor_office 中](scenes/indoor_office/medium_comparison.png) | 26.95 / 1.50 | ✓ 1.28 | ✓ 8.92 | 端点失败 3.85 | 284/227/286 | ✓✓ | 485.7 / 574.1 / 347.1 | 99.93 / 99.26† | 4.43 | 49.23 | 226,024 |
| [indoor_office 长](scenes/indoor_office/long_comparison.png) | 58.97 / 0.75 | ✓ 2.41 | ✓ 17.50 | 端点失败 7.75 | 318/270/326 | ✓✓ | 974.9 / 1048.5 / 652.1 | 99.72 / 99.79† | 4.52 | 71.96 | 315,220 |
| [indoor_beams_maze 短](scenes/indoor_beams_maze/short_comparison.png) | 10.54 / 2.50 | ✓ 0.73 | ✓ 3.80 | ✓ 1.99 | 279/226/285 | ✓✓ | 341.8 / 471.6 / 229.9 | 99.98 / 99.99 | 4.65 | 29.00 | 162,608 |
| [indoor_beams_maze 中](scenes/indoor_beams_maze/medium_comparison.png) | 28.61 / 2.75 | ✓ 2.07 | ✓ 11.56 | ✓ 5.65 | 344/316/394 | ✓✓ | 869.8 / 1020.7 / 528.7 | 99.83 / 99.15 | 4.69 | 74.95 | 352,048 |
| [indoor_beams_maze 长](scenes/indoor_beams_maze/long_comparison.png) | 60.58 / 2.75 | ✓ 4.84 | ✓ 25.33 | ✓ 13.33 | 419/420/504 | ✓✓ | 1935.6 / 2055.7 / 1027.0 | 99.90 / 99.37 | 5.15 | 87.28 | 410,932 |
| [stairs_multifloor 短](scenes/stairs_multifloor/short_comparison.png) | 11.87 / 2.50 | ✓ 1.05 | ✓ 6.11 | ✓ 2.47 | 197/178/190 | ✓✓ | 128.5 / 292.8 / 116.6 | 99.81 / 99.89 | 4.74 | 20.48 | 113,388 |
| [stairs_multifloor 中](scenes/stairs_multifloor/medium_comparison.png) | 30.01 / 5.25 | ✓ 2.38 | ✓ 14.27 | ✓ 6.09 | 284/247/285 | ✓✓ | 522.7 / 748.5 / 420.6 | 99.93 / 99.91 | 4.33 | 43.55 | 198,204 |
| [stairs_multifloor 长](scenes/stairs_multifloor/long_comparison.png) | 113.98 / 10.00 | ✓ 8.00 | ✓ 43.79 | ✓ 21.10 | 372/358/430 | ✓✓ | 2193.6 / 2430.0 / 1208.4 | 99.90 / 99.88 | 4.04 | 62.67 | 287,744 |
| [spiral_ramp_atrium 短](scenes/spiral_ramp_atrium/short_comparison.png) | 12.79 / 2.50 | ✓ 0.76 | ✓ 4.26 | ✓ 2.43 | 284/273/276 | ✓✓ | 506.4 / 871.1 / 311.1 | 99.29 / 98.68 | 4.19 | 44.06 | 217,764 |
| [spiral_ramp_atrium 中](scenes/spiral_ramp_atrium/medium_comparison.png) | 34.62 / 6.75 | ✓ 2.36 | ✓ 11.42 | ✓ 6.52 | 404/401/444 | ✓✓ | 1542.1 / 1860.6 / 661.9 | 99.60 / 98.52 | 4.58 | 90.09 | 300,232 |
| [spiral_ramp_atrium 长](scenes/spiral_ramp_atrium/long_comparison.png) | 92.63 / 13.25 | ✓ 5.75 | ✓ 29.98 | ✓ 17.98 | 439/479/522 | ✓✓ | 3879.5 / 4061.4 / 1467.6 | 99.86 / 98.92 | 4.55 | 90.83 | 312,376 |
| [terrain_hills_arch 短](scenes/terrain_hills_arch/short_comparison.png) | 12.27 / 3.75 | ✓ 1.41 | ✓ 6.51 | ✓ 2.83 | 303/274/314 | ✓✓ | 327.6 / 635.0 / 290.4 | 98.23 / 98.46 | 5.81 | 43.27 | 184,532 |
| [terrain_hills_arch 中](scenes/terrain_hills_arch/medium_comparison.png) | 39.85 / 7.75 | ✓ 3.71 | ✓ 15.52 | ✓ 7.22 | 447/413/475 | ✓✓ | 1831.1 / 2013.9 / 978.9 | 99.25 / 98.74 | 4.50 | 84.35 | 279,628 |
| [terrain_hills_arch 长](scenes/terrain_hills_arch/long_comparison.png) | 78.72 / 8.25 | ✓ 7.46 | ✓ 26.87 | ✓ 13.50 | 505/498/544 | ✓✓ | 3770.9 / 4077.0 / 1798.4 | 99.70 / 99.22 | 4.40 | 110.72 | 356,952 |

## 地图与原始数据

大体积原始 `.pcd` 点云（143 MB）与全截面 `.npz` 中间采样数组（70 MB）不纳入 Git 跟踪，仅保留全部对比图、统计数据、Perlin 场图（[有向场](perlin_field_vis/perlin_signed_field.png) / [梯度场](perlin_field_vis/perlin_gradient_field.png) / [统计](perlin_field_vis/perlin_field_stats.json)）及可独立离线运行的 [3D 交互网页](web3d/README.md)。

| 场景报告 | 原始点数 | Z 范围 m | 体素数 | 短线 | 中线 | 长线 |
|---|---:|---:|---:|---|---|---|
| [blank](scenes/blank/scene_summary.md) | 1 | 10000.000 至 10000.000 | 0 | [short](scenes/blank/short_comparison.png) | [medium](scenes/blank/medium_comparison.png) | [long](scenes/blank/long_comparison.png) |
| [cave](scenes/cave/scene_summary.md) | 5,673,265 | 0.000 至 14.800 | 520,151 | [short](scenes/cave/short_comparison.png) | [medium](scenes/cave/medium_comparison.png) | [long](scenes/cave/long_comparison.png) |
| [forest](scenes/forest/scene_summary.md) | 5,228,172 | -0.050 至 14.313 | 668,024 | [short](scenes/forest/short_comparison.png) | [medium](scenes/forest/medium_comparison.png) | [long](scenes/forest/long_comparison.png) |
| [Pillar](scenes/Pillar/scene_summary.md) | 639,280 | 0.000 至 14.800 | 101,228 | [short](scenes/Pillar/short_comparison.png) | [medium](scenes/Pillar/medium_comparison.png) | [long](scenes/Pillar/long_comparison.png) |
| [random_map_150](scenes/random_map_150/scene_summary.md) | 1,656,100 | -0.099 至 5.000 | 112,869 | [short](scenes/random_map_150/short_comparison.png) | [medium](scenes/random_map_150/medium_comparison.png) | [long](scenes/random_map_150/long_comparison.png) |
| [indoor_office](scenes/indoor_office/scene_summary.md) | 524,809 | 0.000 至 4.500 | 77,530 | [short](scenes/indoor_office/short_comparison.png) | [medium](scenes/indoor_office/medium_comparison.png) | [long](scenes/indoor_office/long_comparison.png) |
| [indoor_beams_maze](scenes/indoor_beams_maze/scene_summary.md) | 564,918 | 0.000 至 6.000 | 84,228 | [short](scenes/indoor_beams_maze/short_comparison.png) | [medium](scenes/indoor_beams_maze/medium_comparison.png) | [long](scenes/indoor_beams_maze/long_comparison.png) |
| [stairs_multifloor](scenes/stairs_multifloor/scene_summary.md) | 746,969 | -0.143 至 15.000 | 109,180 | [short](scenes/stairs_multifloor/short_comparison.png) | [medium](scenes/stairs_multifloor/medium_comparison.png) | [long](scenes/stairs_multifloor/long_comparison.png) |
| [spiral_ramp_atrium](scenes/spiral_ramp_atrium/scene_summary.md) | 660,784 | 0.000 至 18.000 | 101,595 | [short](scenes/spiral_ramp_atrium/short_comparison.png) | [medium](scenes/spiral_ramp_atrium/medium_comparison.png) | [long](scenes/spiral_ramp_atrium/long_comparison.png) |
| [terrain_hills_arch](scenes/terrain_hills_arch/scene_summary.md) | 939,347 | -0.096 至 17.337 | 158,643 | [short](scenes/terrain_hills_arch/short_comparison.png) | [medium](scenes/terrain_hills_arch/medium_comparison.png) | [long](scenes/terrain_hills_arch/long_comparison.png) |

## 数值与网格诊断

曲率单位为 m⁻¹，格距是提取最终使用的等值面步长。缓存顺序包含超过交点预算的尝试。点击首列查看完整 JSON。

| 场景与原始指标 | 主 / 总单元 | 八角点审计对数 | 梯度最大相对误差 | 非平面 κ50 / κ95 | 全部 κ99 | FIRI 外种子 m | 格距 m | 缓存尝试 | 非背景 % |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| [blank short](scenes/blank/short_metrics.json) | 2 / 4 | 0 | 1.55e-11 | 0.30 / 1.58 | 1.77 | 0.000 | 0.160 | 稠密 | 47.92 |
| [blank medium](scenes/blank/medium_metrics.json) | 6 / 12 | 0 | 4.27e-11 | 0.29 / 1.02 | 2.89 | 0.000 | 0.270 | 稀疏 → 稠密 | 48.85 |
| [blank long](scenes/blank/long_metrics.json) | 13 / 26 | 0 | 1.32e-11 | 0.38 / 0.86 | 2.44 | 0.000 | 0.384 | 稀疏 → 稠密 | 29.92 |
| [cave short](scenes/cave/short_metrics.json) | 5 / 29 | 349,530 | 1.26e-11 | 0.67 / 6.00 | 13.48 | 2.203 | 0.160 | 稠密 | 75.18 |
| [cave medium](scenes/cave/medium_metrics.json) | 7 / 49 | 783,388 | 9.37e-12 | 0.82 / 6.61 | 12.31 | 3.813 | 0.197 | 稠密 | 73.22 |
| [cave long](scenes/cave/long_metrics.json) | 18 / 123 | 1,944,980 | 1.01e-11 | 0.84 / 6.54 | 18.02 | 9.289 | 0.259 | 稀疏 | 69.43 |
| [forest short](scenes/forest/short_metrics.json) | 4 / 21 | 370,418 | 5.28e-12 | 0.70 / 5.87 | 10.64 | 0.949 | 0.160 | 稠密 | 51.61 |
| [forest medium](scenes/forest/medium_metrics.json) | 7 / 46 | 919,487 | 5.76e-12 | 0.65 / 5.81 | 11.37 | 5.672 | 0.169 | 稀疏 | 41.47 |
| [forest long](scenes/forest/long_metrics.json) | 18 / 120 | 2,188,981 | 1.02e-11 | 0.65 / 5.80 | 11.41 | 7.459 | 0.228 | 稀疏 | 67.77 |
| [Pillar short](scenes/Pillar/short_metrics.json) | 3 / 16 | 105,458 | 6.69e-12 | 0.27 / 4.50 | 7.63 | 1.287 | 0.160 | 稠密 | 45.07 |
| [Pillar medium](scenes/Pillar/medium_metrics.json) | 6 / 29 | 119,412 | 5.90e-12 | 0.27 / 2.98 | 6.85 | 0.000 | 0.270 | 稀疏 → 稠密 | 54.38 |
| [Pillar long](scenes/Pillar/long_metrics.json) | 12 / 67 | 191,627 | 3.32e-11 | 0.31 / 3.14 | 6.83 | 7.400 | 0.384 | 稀疏 → 稠密 | 50.88 |
| [random_map_150 short](scenes/random_map_150/short_metrics.json) | 5 / 24 | 119,143 | 6.90e-12 | 0.82 / 5.68 | 11.99 | 1.809 | 0.160 | 稠密 | 55.87 |
| [random_map_150 medium](scenes/random_map_150/medium_metrics.json) | 8 / 54 | 391,251 | 5.40e-12 | 0.68 / 5.34 | 10.63 | 1.291 | 0.179 | 稠密 | 53.80 |
| [random_map_150 long](scenes/random_map_150/long_metrics.json) | 14 / 86 | 571,196 | 1.44e-11 | 0.70 / 6.53 | 11.30 | 3.329 | 0.207 | 稠密 | 45.87 |
| [indoor_office short](scenes/indoor_office/short_metrics.json) | 2 / 6 | 56,282 | 1.31e-11 | 0.40 / 5.20 | 5.74 | 0.168 | 0.160 | 稠密 | 45.43 |
| [indoor_office medium](scenes/indoor_office/medium_metrics.json) | 5 / 22 | 201,724 | 2.54e-11 | 0.26 / 4.95 | 5.85 | 0.235 | 0.160 | 稠密 | 37.13 |
| [indoor_office long](scenes/indoor_office/long_metrics.json) | 11 / 43 | 342,872 | 1.04e-11 | 0.21 / 4.80 | 6.60 | 1.060 | 0.180 | 稠密 | 36.92 |
| [indoor_beams_maze short](scenes/indoor_beams_maze/short_metrics.json) | 3 / 14 | 132,726 | 1.32e-11 | 0.30 / 4.97 | 6.99 | 0.254 | 0.160 | 稠密 | 57.70 |
| [indoor_beams_maze medium](scenes/indoor_beams_maze/medium_metrics.json) | 8 / 33 | 322,624 | 1.25e-10 | 0.33 / 4.99 | 6.98 | 2.758 | 0.160 | 稠密 | 53.48 |
| [indoor_beams_maze long](scenes/indoor_beams_maze/long_metrics.json) | 19 / 82 | 783,578 | 4.20e-11 | 0.37 / 5.34 | 7.35 | 6.221 | 0.211 | 稠密 | 51.53 |
| [stairs_multifloor short](scenes/stairs_multifloor/short_metrics.json) | 3 / 12 | 131,766 | 5.33e-11 | 0.40 / 4.97 | 9.33 | 0.000 | 0.160 | 稠密 | 61.33 |
| [stairs_multifloor medium](scenes/stairs_multifloor/medium_metrics.json) | 7 / 27 | 356,675 | 1.49e-11 | 0.29 / 4.71 | 6.33 | 0.000 | 0.180 | 稠密 | 61.07 |
| [stairs_multifloor long](scenes/stairs_multifloor/long_metrics.json) | 27 / 87 | 1,054,847 | 3.74e-11 | 0.24 / 4.55 | 5.57 | 0.118 | 0.269 | 稠密 | 50.14 |
| [spiral_ramp_atrium short](scenes/spiral_ramp_atrium/short_metrics.json) | 2 / 16 | 130,744 | 9.13e-12 | 0.52 / 4.27 | 7.57 | 0.382 | 0.160 | 稠密 | 54.09 |
| [spiral_ramp_atrium medium](scenes/spiral_ramp_atrium/medium_metrics.json) | 6 / 48 | 353,430 | 5.18e-12 | 0.55 / 4.61 | 8.85 | 1.763 | 0.193 | 稠密 | 68.86 |
| [spiral_ramp_atrium long](scenes/spiral_ramp_atrium/long_metrics.json) | 20 / 112 | 719,809 | 2.31e-11 | 0.39 / 4.85 | 9.31 | 8.491 | 0.275 | 稠密 | 53.81 |
| [terrain_hills_arch short](scenes/terrain_hills_arch/short_metrics.json) | 3 / 20 | 113,697 | 1.55e-11 | 0.52 / 5.96 | 12.80 | 0.000 | 0.160 | 稠密 | 74.31 |
| [terrain_hills_arch medium](scenes/terrain_hills_arch/medium_metrics.json) | 8 / 57 | 367,821 | 7.44e-12 | 0.47 / 4.57 | 8.78 | 2.179 | 0.212 | 稠密 | 53.59 |
| [terrain_hills_arch long](scenes/terrain_hills_arch/long_metrics.json) | 17 / 115 | 678,614 | 9.13e-12 | 0.53 / 4.63 | 9.99 | 2.480 | 0.259 | 稠密 | 35.88 |

## 评测协议

### 输入与路线

- 代码为 `feat/smooth-union-corridor-w` 的 `300844ab5a9db7b59ee7ca6a5cab66588a2d178b`。评测机为 AMD Ryzen 7 9700X，使用 GCC 15.2、C++20、Release、`-O3 -DNDEBUG` 和 `cmake --build … -j3`。运行和构建继承 `prlimit --as=8589934592`。评测程序与构建在 `/tmp/su_pcd_bench/`。GCOPTER 工作区在执行前后均干净。
- 五张经典地图来自 `/home/zdp/WorkSpace/ubuntu2004/SwarmDevelop/diff-planner-swarm/PCDs/`，逐字节比对一致。压缩数据用 PCL 的 LZF 解码。合成地图按表面约 0.1 m 间距生成，存为 PCD 0.7 二进制 XYZ float32，地形随机种子 300844。点云表示观测到的表面，未填充封闭物体内部。结论针对占据体素模型。
- 原始坐标单位为米。按世界下角作原点，以 0.25 m 边长向下取整去重，用格心代表整个实心立方体。除空图的远处占位点外，所有原始点均在所设世界内。每张图的世界范围、原始包围盒和 SHA-256 在场景 JSON 中。没有为窄门降低净空。
- 预设任务途经点并吸附到附近可行格心，逐段做 26 邻域三维 A*。截断格心距离变换对靠障飞行加代价，最小格心间距为 √13 个格距，边界留 3 格。每段用最远可见点简化，捷径要求 0.535 m 实体净空，相邻格边仍需通过 0.252 m 精查。JSON 保留 `requested_waypoints_m` 和实际 `seed_xyz_m`。有途经点的路线用于覆盖特定空间结构，不代表起终点间的自由最短路。
- 同一例共用格心集合、种子折线、世界框和 0.2 + 0.05 + 0.002 = 0.252 m 净空。W、H3 均以体素语义建图，两种索引逐段复验。另用 long double 穷举 43,729,707 个闭段与体素对，取格心到闭段的最近距离减去立方体外接球半径。非空图最小净空保守下界 0.465159 m，世界最小净空 1.125 m。空图的实体下界留空。
- FIRI 沿用 `demo_comparison` 和 `corridor_benchmark_common.hpp` 的体素外接球侵蚀、捷径化和端点容差 1e−5 m。空图没有首个障碍可取半径，离线适配器仅在此时按同一体素尺寸传入 √3/8 m，保持空输入。成功状态沿用演示判据，未对 FIRI 或 H3 声称通过 W 的双审。另对每个种子线段求 FIRI 半空间的参数区间并合并，计并集外弧长，容差 1e−8 m。

### 计时与安全复核

- 局部视野 3 m，推进 7 m，单次生成预算 1000 ms。W 默认 4 条探索射线。H3 使用演示的 `configureLocalLimits` 和默认几何参数。每例每种算法预热 1 次，记录后续 3 次内部生成时间的中位数。建图、搜索、独立审计、体积、显示几何和 PNG 渲染均不计入生成。FIRI 用 `total_ms`，不含复制地图点和凸包绘制。网格独立预热 1 次、计 3 次，默认限制为 180 万格点、24 万交点、48 万三角面和 2000 ms。计时之外重放一次以记录步长与缓存，核对每例面数一致。
- W 通过 `SmoothUnion::audit()`。独立审计另将原始格心按 X 排序，对局部框外超过 0.378 m 的格心用框轴证分离，对其余 13,802,080 对单元与体素逐一寻找同一个分离面，以长双精度验证八角点全部位于该面外且留足净空。复核世界界、种子顶点和 Bézier 控制点。近场同面见证的最低净空约 0.25200010 m。该值是选定分离面给出的下界。
- 每例沿弧长随机选取 16,384 个邻域探针，分别使用 ±1 或 ±3.5 m 的逐坐标均匀扰动，按场值判为内外。另沿 48 个等距站位各取 32 个随机方向，在括区间内二分 46 次找零面。对三组打乱后各测 9 轮，以批次总耗时除点数，取 9 个均值的中位数。内外基于走廊场，世界外探针也参与外场查询。堆分配数仅统计计时查询线程的普通 C++ `operator new`。
- 每例取 1,024 个三类位置，独立 long double 重建圆角与双带宽包络，中心差分步长 2×10⁻⁷ m。误差为梯度差的范数除以两梯度范数与 10⁻⁷ 的最大值。共 30,720 点，最大相对误差 1.249×10⁻¹⁰。曲率在 46,080 个解析零面点以切向 ±10⁻⁴ m 的单位法向差分求对称形算子的最大绝对特征值，非平面阈值 10⁻⁶ m⁻¹。该分布按站位和射线采样，未按面积加权。零面探针最大残差小于 9×10⁻¹³ m，网格全部顶点最大残差小于 0.0006 m。
- 三个几何并集共用 1 m 立方分箱，覆盖所有主框、H3 曲片及 FIRI 多面体包围盒。每例用 8 组独立数字移位的四维 Sobol 点，每组 65,536 点。第一维选箱，其余维选箱内位置。W 用解析场，H3 用 `corridor_volume::Patch` 的截面平面求根与椭圆判定，未决根为 0。FIRI 按归一化半空间判定。重叠只计一次。W 核心沿用历史体积口径，去掉最近种子投影为折线首尾端点的区域，与单元恢复场的内核定义分开。
- 覆盖率 = 100 × 交集体积 / 参考域体积。数值是 QMC 估计，显示 100.00% 可能来自舍入。8 组移位间的标准误保存在 JSON，H3 覆盖率最大标准误为 0.0924 个百分点，FIRI 原始覆盖率为 0.2145 个百分点。该误差只刻画采样波动。组内中位数与 P95 针对这 30 条指定路线。

### 图像与数据核验

30 张图均为 1920 × 1280 RGB PNG。使用真实 W 三角网格、按弧长稀疏标环的 H3 采样截面、FIRI 的凸包面与真实棱边，在 CPU 上正交投影。对透明曲面按像素深度排序合成，先渲染 3840 × 2560，再抗锯齿缩小。浅蓝灰原始点云按投影密度限透明度，室内屋顶和近景树冠适当淡化，曲线与线框叠加显示以便比对。橙色虚线是种子，深绿为 W 引导线，深红为 H3 中心线。起点绿色、终点红色。部分图左下为按种子弧长绘制的高度曲线。图上的比例尺适用于主视图。

检查全部 PNG 可解码、尺寸一致、主体未裁断，并逐图审看缩略图。统计主画面第 125 至 1104 行，RGB 任一通道与背景 (245, 248, 252) 相差大于 12 即算非背景像素。30 图非背景占比 29.92% 至 75.18%。洞穴、森林、随机图、办公室、楼梯长线分别为 69.43%、67.77%、45.87%、36.92%、50.14%。

`summary.csv` 每例一行，表头带单位。失败 FIRI 的 `w_covers_firi_pct` 留空，`w_covers_firi_raw_pct` 保留诊断值。JSON 在 `cases` 中保存完整路线、计时批次、QMC 命中数和网格重试。体积用 m³，时间用 ms，单点查询用 ns，带 `_pct` 的值以百分数表示，`_se_pp` 为百分点标准误。
