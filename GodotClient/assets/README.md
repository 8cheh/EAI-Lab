# 实验室真实感装饰资产（Poly Haven · CC0）

这些资源只用于 Godot 客户端的**静态视觉装饰**：不建碰撞体、不参与物理、不参与
MuJoCo 状态同步。MuJoCo 仍然是唯一物理权威。加载逻辑见 `../lab_view.gd`
（`_load_hdri()` / `_setup_props()` / `_spawn_prop()`），文件缺失或导入失败时
`push_warning` 并跳过，不会阻塞客户端启动。

全部素材来自 [Poly Haven](https://polyhaven.com)，许可为 **CC0（公共领域）**，
可商用、无需署名。按 Poly Haven files API 的原始目录结构下载 1k 分辨率：
`.gltf` + `.bin` + `textures/*.jpg`（glTF 内部相对路径保持不变）。

## HDRI（环境光/反射 IBL）

| 文件 | 字节数 | 源 URL |
| --- | ---: | --- |
| `hdri/studio_small_08_1k.hdr` (1024×512) | 1,508,872 | https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_08_1k.hdr |

在 `WorldEnvironment` 里用 `PanoramaSkyMaterial` 作为天空，`Sky.radiance_size = 256`，
`Environment.reflected_light_source = REFLECTION_SOURCE_SKY`。缺失时回退到原来的
`ProceduralSkyMaterial`。

## 工业/实验室道具（glTF 1k）

| 道具 | 资源根目录 | 文件数 | 字节数 | 源页面 |
| --- | --- | ---: | ---: | --- |
| 钢制货架 | `props/steel_frame_shelves_01/` | 5 | 1,597,356 | https://polyhaven.com/a/steel_frame_shelves_01 |
| 红色油桶 | `props/Barrel_01/` | 5 | 692,947 | https://polyhaven.com/a/Barrel_01 |
| 小心地滑牌 | `props/WetFloorSign_01/` | 5 | 266,447 | https://polyhaven.com/a/WetFloorSign_01 |
| 台钳 | `props/bench_vice_01/` | 5 | 2,439,636 | https://polyhaven.com/a/bench_vice_01 |
| 本生灯 | `props/bunsen_burner/` | 5 | 2,133,510 | https://polyhaven.com/a/bunsen_burner |

合计 **8,638,768 字节（约 8.24 MB）**，最大单文件 866,287 字节。

## 摆放（Godot 世界坐标，米）

按实测包围盒自动缩放/落地（见 `PROP_DEFS`），不写死模型尺寸：

| 道具 | 目标高度 | 位置 | 说明 |
| --- | ---: | --- | --- |
| 钢制货架 | 1.80 m | 左墙贴墙，z=0.58 | 旋转 90° 背贴墙，自动留 2.5 cm 缝 |
| 红色油桶 | 0.88 m | (-0.80, 地面, -0.55) | 桌旁左前，绕 Y 24° |
| 小心地滑牌 | 0.62 m | (-0.28, 地面, 0.82) | 桌后靠墙，绕 Y -32° |
| 台钳 | 0.26 m | 右侧设备机柜顶面 (1.02, 0.74) | 绕 Y 70°，实测占地 0.40×0.30 m 小于柜顶 0.44×0.36 m |
| 本生灯 | 0.17 m | 右侧设备机柜顶面 (1.13, 0.65) | 底部 0.136 m 圆，完全落在柜顶内 |

均避开实验台（x -0.02…0.62 / z -0.32…0.28）、机械臂基座与目标区；不放在实验台面上，
不遮挡机器人工作区。
