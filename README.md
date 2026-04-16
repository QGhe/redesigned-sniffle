# Specular Detail to UV Hybrid Diffuse

## 1. 项目目标

本项目用于开发一个面向数字人材质流程的实用工具。

目标是：

- 使用多视角的人脸 specular 照片
- 结合重建 mesh 与相机参数，将照片投影回模型表面
- 将结果烘焙到 UV 空间
- 提取可用的表面细节线索
- 生成一张适合作为 SKAP Diffuse workflow 输入的 hybrid diffuse

注意：

本项目的目标不是直接生成一张物理上严格正确的最终 basecolor。  
本项目的目标是生成一张可检查、可控制、在 UV 空间中带有表面方向线索的代理贴图，供后续流程使用。

---

## 2. 当前本地项目根目录

项目根目录：

`D:/code/specular_detail`

推荐目录结构：

```text
D:/code/specular_detail
├─ README.md
├─ README_DEV.md
├─ TASK_PROMPT.md
├─ configs/
├─ data/
├─ output/
├─ src/
├─ tools/
└─ tests/

3. 数据安全规则

本项目中存在两类数据：

3.1 原始数据

原始数据目录：

D:/code/specular_detail/liujing_diffuse

该目录只作为只读参考数据。

规则：

严禁修改原始目录中的文件
严禁向原始目录写入任何输出
严禁把原始目录当作开发过程中的工作目录
运行测试时不要直接从原始目录写入或缓存任何文件
3.2 工作数据

工作数据目录：

D:/code/specular_detail/data

所有开发和测试都必须从 data 中读取副本数据，而不是直接读取原始目录。

3.3 输出数据

输出目录：

D:/code/specular_detail/output

所有中间结果和最终结果必须统一写到这里，包括但不限于：

debug 图
reprojection overlay
可见性/深度检查图
UV coverage / confidence
baked specular
detail map
hybrid diffuse
日志和缓存
4. 当前测试数据集

当前测试集名称：

liujing_0000

推荐的工作数据目录结构：
D:/code/specular_detail/data/liujing_0000
├─ cameras/
│  ├─ calib_res/
│  └─ cam_res/
├─ images/
│  ├─ specular_hdr/
│  ├─ reference_jpg/
│  └─ masks/
├─ mesh/
│  └─ head.obj
├─ textures/
│  └─ diffuse_uv/
└─ metadata/
   └─ dataset_manifest.yaml

   5. 当前原始素材来源

以下路径仅作为复制来源，不能直接作为工作输入目录使用。

5.1 相机参数
D:/code/specular_detail/liujing_diffuse/0000/Disney/calib_res
D:/code/specular_detail/liujing_diffuse/0000/Disney/cam_res
5.2 图像
D:/code/specular_detail/liujing_diffuse/0000/Disney/img/pick

建议使用 HDR 作为正式处理输入，JPG 作为参考和 debug 用图。

当前主要使用的 4 张 specular HDR：

364056001174_IMG.hdr
364056001218_IMG.hdr
364056001203_IMG.hdr
573056001168_IMG.hdr
5.3 mask
D:/code/specular_detail/liujing_diffuse/0000/Disney/img/mask
5.4 mesh
D:/code/specular_detail/liujing_diffuse/output/0000/Head/textures/0.obj

复制到工作目录后，统一重命名为：

D:/code/specular_detail/data/liujing_0000/mesh/head.obj
6. 输入与输出定义
6.1 输入
4 张带 specular 细节的人脸照片，来自 4 个视角
每张照片对应的相机参数，包含内参、外参，必要时包括畸变参数
一个带 UV 的人脸 mesh，OBJ 优先
一张已有的 diffuse UV 贴图
可选的人脸区域 mask / 非皮肤区域 mask
6.2 目标输出
uv_spec_baked.png
将 4 张 specular 照片按相机参数投影到 mesh 后，再烘焙到 UV 空间得到的贴图
uv_confidence.png
每个 UV texel 的覆盖度 / 置信度图
uv_spec_detail.png
从 uv_spec_baked 中提取的中高频表面细节层
uv_hybrid_skap.png
将 diffuse UV 与 uv_spec_detail 融合得到的一张代理 diffuse
目标不是物理正确的 diffuse，而是给 SKAP Diffuse workflow 使用的、带可读表面线索的输入图
debug 输出
每个相机的 reprojection overlay
可见性 / 深度检查图
UV seam / debug 图
coverage / confidence 图
7. 核心问题定义

这个工具不是简单的 photo projection。

因为 specular 是视角相关的，不能直接把 4 张图简单平均。

需要实现的核心能力：

多视角图像依据相机参数投影到 mesh
对每个 UV texel 找到其对应的 3D 点、法线、面片
将该 3D 点投影到各相机
做可见性判断，在图像内、正面朝向、无遮挡
按合理权重从多个相机采样并融合
生成 UV 空间 specular 贴图
从 specular UV 中提取高频表面细节
与 diffuse UV 融合，输出给 SKAP 使用的 hybrid diffuse
8. 推荐技术栈

优先使用 Python 实现，推荐：

numpy
opencv-python
trimesh
pillow / imageio
scipy（可选）

如环境允许，可进一步接入：

PyTorch3D 或 nvdiffrast

如果安装复杂，可先做 MVP：

mesh 读取：trimesh
投影与采样：OpenCV + NumPy
可见性：先做基础版本，再升级为 rasterized depth test
9. 项目代码结构建议

推荐源代码目录：
D:/code/specular_detail/src
├─ io_utils.py
├─ camera_utils.py
├─ mesh_utils.py
├─ uv_rasterizer.py
├─ visibility.py
├─ projector.py
├─ blender.py
├─ detail_extract.py
├─ hybrid_builder.py
├─ debug_utils.py
└─ main.py

工具脚本目录：
D:/code/specular_detail/tools
└─ prepare_dataset.py

10. 输入格式约定
10.1 相机参数

优先支持 JSON / YAML。

示例：
{
  "cameras": [
    {
      "name": "cam_01",
      "image_path": "data/images/cam_01.png",
      "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
      "R": [[...], [...], [...]],
      "t": [tx, ty, tz],
      "distortion": [k1, k2, p1, p2, k3]
    }
  ]
}

说明：

默认约定外参表示 world_to_camera
如果方向不对，需要支持配置切换 camera_to_world / world_to_camera
图像分辨率必须和相机参数匹配
10.2 Mesh
支持 OBJ
必须有 UV
需要能读取顶点、面、UV、UV face index
10.3 贴图
diffuse UV 作为 base
mask 用于排除头发、眼球、口腔、鼻孔内部等区域

11. 开发阶段定义
Stage 0：数据准备

任务：

实现 tools/prepare_dataset.py
在 data/liujing_0000 下创建标准目录结构
从原始目录复制测试所需素材到工作目录
严禁修改原始目录
复制相机参数
复制 4 张 HDR specular 图
如存在，复制对应 JPG 到 reference_jpg
复制 masks
复制 mesh，并重命名为 head.obj
可选生成 metadata/dataset_manifest.yaml

验收：

data/liujing_0000 目录结构正确生成
所需素材成功复制
原始目录未被修改
如实现 manifest，则路径可直接用于后续阶段
Stage 1：基础 I/O 与相机验证

任务：

读取 mesh、UV、diffuse、4 张图像、相机参数
支持图像去畸变
支持图像转 linear，可配置
输出 reprojection overlay

验收：

可以给出每个相机的 overlay 图
轮廓与五官位置明显对齐
如果 reprojection 不对，后续流程不要继续
Stage 2：单相机 UV 烘焙 MVP

任务：

先只用 1 台相机做 UV baking
在 UV 空间 rasterize mesh
对每个 UV texel 得到其对应 3D 点与法线
投影到单相机图像并采样
输出 uv_spec_baked_single.png

验收：

单相机版本输出方向正确
五官位置与 UV 对应关系合理
Stage 3：多相机可见性与融合

任务：

对每个相机构建 depth buffer 或等价可见性判断
对每个 UV texel 投影到 4 个相机
判断是否在图像内、是否前向可见、是否无遮挡
实现 3 种融合模式：
best_view
weighted
top2_blend

基础权重：

w = visibility * max(dot(n, v), 0)^p

其中：

n 是表面法线
v 是指向相机的方向
p 默认 2，可配置

要求：

不允许简单平均所有可见图像
默认优先使用 best_view 或 top2_blend
避免 specular 被平均后发灰、发平

验收：

输出 uv_spec_baked.png
输出 uv_confidence.png
接缝处不应明显发灰
细节不应整体被抹平
Stage 4：specular 细节提取

任务：

从 uv_spec_baked 提取中高频细节，生成 uv_spec_detail
提供以下可配置方法：
gaussian_highpass
local_contrast
unsharp / highpass

建议默认流程：

对 uv_spec_baked 做轻微 blur 得到 low
detail = baked - low
再做 normalize / contrast stretch
输出 8-bit 和可选 16-bit

注意：

detail 目标是保留毛孔、皮肤流向、微表面变化
不要让大块亮斑主导结果

验收：

uv_spec_detail 中能看到更清晰的表面细节
不应被大块亮斑主导
输出结果便于人工检查
Stage 5：生成 hybrid diffuse

任务：

将原始 diffuse UV 与 uv_spec_detail 融合，输出 uv_hybrid_skap.png
提供 3 种融合模式：
add
softlight_like
channel_packed

默认推荐：

channel_packed 模式
R = diffuse luma
G = slightly enhanced diffuse luma
B = diffuse luma + alpha * spec_detail

目的：

给 SKAP 提供一个“可选最有表面细节通道”的代理 diffuse
并不是生成最终渲染使用的 basecolor

配置项：

detail_strength
gamma / linear workflow
blend mode
output bit depth

验收：

uv_hybrid_skap 在视觉上仍接近皮肤底图
某个通道中能明显读到更多表面方向与皮肤流向细节
12. 必须先实现的调试能力

在任何 UV baking 开始之前，必须先实现 reprojection debug：

将 mesh 顶点或采样点投影回每张相机图像
生成 overlay 图
验证五官、脸轮廓、耳朵位置是否对齐

如果 reprojection 不对，后续流程不要继续。

13. 非皮肤区域处理

支持 mask 输入，至少支持排除以下区域：

头发 / 发际线碎发
眼球
口腔内部
鼻孔内部
耳洞深处
明显脏区 / 缺失区

如果没有外部 mask：

提供一个简单的手工 mask 读取机制
方便后续在 PS 中编辑后再导入
14. CLI 设计

命令行入口示例：
python -m src.main ^
  --mesh data/liujing_0000/mesh/head.obj ^
  --diffuse data/liujing_0000/textures/diffuse_uv/diffuse.png ^
  --camera_config configs/sample_config.yaml ^
  --output_dir output/run01 ^
  --uv_resolution 4096 ^
  --blend_mode top2_blend ^
  --detail_mode gaussian_highpass ^
  --detail_strength 0.2 ^
  --use_undistort ^
  --linear_input

  15. 配置文件设计

请提供：

configs/sample_config.yaml
data/liujing_0000/metadata/dataset_manifest.yaml

至少包含：

uv_resolution
camera convention
blend_mode
normal_view_power
visibility_epsilon
use_undistort
linear_input
detail extraction parameters
hybrid blend parameters
optional masks
dataset-specific file locations
16. 输出调试图要求

必须输出以下调试图：

per-camera reprojection overlay
per-camera visibility/depth debug
uv coverage map
uv confidence map
seam debug image
17. 开发与协作规则

Codex 开发时必须先阅读：

README_DEV.md
TASK_PROMPT.md

每一轮开发结束后，必须输出这四项：

Newly Added Files
Run Command
Expected Result
Known Issues
18. 当前阶段优先级

当前优先级：

数据准备安全
reprojection 对齐
可视化 debug
模块化结构
后续再做性能与效果优化
19. 当前起始任务（仅限 Stage 0 + Stage 1）

现在先只做：

Stage 0：tools/prepare_dataset.py
Stage 1：项目骨架、requirements.txt、sample_config.yaml、相机参数读取、mesh 读取、图像读取、reprojection debug、最小可运行示例

不要直接写完整功能。
不要实现 Stage 2 及之后的内容。
先把 Stage 0 和 Stage 1 打通。