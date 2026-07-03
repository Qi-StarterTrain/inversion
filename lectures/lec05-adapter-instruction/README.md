# Lec 05 · 可控编辑的另一条路——Adapter 与 Instruction Tuning

> **学习目标**
> 1. 理解 training-based 路线的两个分支：条件注入（adapter）与端到端指令编辑（instruction tuning）；
> 2. 精读 ControlNet 与 InstructPix2Pix，理解 zero-conv 初始化与"用 training-free 方法造数据"的范式；
> 3. 从机制上解释 instruction 模型的保真短板，明确它与 inversion 路线的互补关系；
> 4. 完成"inversion+P2P vs instruction 模型"的盲评实践。

> 本讲无独立推导 notes（数学量小），重点在机制理解与对比实验。

---

## 1. 定位：这一讲在主线上的位置

前两讲（Lec 03/04）全是 **training-free**：不动模型权重，靠反演 + hook 实现编辑。本讲看另一条路：**花训练成本换推理便利**。两条路不是竞争关系——

- adapter 提供的结构条件（sketch/edge/pose）可以直接叠加在 inversion 编辑管线上（导论说的"组合式 SOTA"）；
- instruction 模型的训练数据很多来自 training-free 方法的批量生产（本讲最有趣的循环）；
- instruction 模型缺的保真度，恰是 inversion 系的强项（互补，HW3 候选题）。

## 2. Adapter 分支：给冻结模型加"旁路"

### 2.1 ControlNet ⭐精读

目标：给预训练 SD 增加空间结构条件 $c$（edge/depth/pose/**sketch**/segmentation），不破坏原模型能力。

结构：**复制** UNet encoder 为可训练分支，接收 $c$；输出经 **zero-convolution**（初始化为全零的 1×1 卷积）加回原 UNet 对应层：

$$y = F(x;\ \Theta_{\text{frozen}}) + \mathcal Z\big(F(x + \mathcal Z(c);\ \Theta_{\text{copy}})\big)$$

**zero-conv 是全部精髓**：训练起点上旁路输出恒为零 → 模型 = 原模型，之后梯度逐渐"打开"条件通道。这保证了 (a) 训练初期不破坏预训练分布（避免灾难性遗忘），(b) 小数据也能训（论文展示 50k 级别即可用）。

> **与组内方向的接口**：sketch-conditioned ControlNet 是"草图控制编辑"的最低成本基线。做 inversion + sketch 控制的研究，第一个对照组就应该是"inversion 管线 + 现成 sketch ControlNet"——先量出 baseline 能到哪，再谈新方法的增量。

### 2.2 T2I-Adapter 与 IP-Adapter（泛读）

- **T2I-Adapter**：更轻量（~77M），不复制 UNet，用小卷积网络提特征加到 encoder——说明条件注入不需要那么重的旁路；
- **IP-Adapter**：条件从"结构图"换成"参考图"。核心是**解耦 cross-attention**：为图像特征新增一组独立的 K/V 投影，与文本 K/V 的 attention 结果相加，而不是把图像特征拼进文本序列。参考图控制"长什么样"，文本控制"做什么"——这是 identity 保持类应用（人物/商品）的主力组件，也与 Lec 04 的"通道"语言完全接得上：IP-Adapter 等于给外观开了一条专用注入通道。

## 3. Instruction 分支：把编辑变成一次前向

### 3.1 InstructPix2Pix ⭐精读

目标形态：`(原图, 指令文本) → 编辑后图像`，一次前向，无反演、无 hook。

**关键在数据**（没有现成的三元组数据集）：

```
GPT-3 微调:  caption → (编辑指令, 编辑后 caption)        [语言侧造对]
P2P + SD:    (caption, 编辑后 caption) → (原图, 编辑图)   [图像侧造对]
CLIP 过滤:   丢弃编辑失败/漂移过大的样本
→ 45 万三元组 → 微调 SD（原图 latent 拼进输入通道）
```

**注意这个循环**：Lec 04 的 training-free 方法 P2P，在这里成了 training-based 方法的**数据工厂**。这个范式（用可控但慢的方法批量造数据，蒸馏成快的端到端模型）此后被反复使用（Emu Edit 的多任务数据、各商业模型的数据管线）。也因此，**instruction 模型的能力上限被造数据的 training-free 方法锚定**——P2P 做不好的编辑类型（非刚性、精细局部），第一代 instruct 模型同样做不好。

推理时的双 guidance（值得记）：图像条件与文本条件各一个 guidance scale $s_I, s_T$，

$$\tilde\varepsilon = \varepsilon(\varnothing,\varnothing) + s_I\big(\varepsilon(c_I,\varnothing)-\varepsilon(\varnothing,\varnothing)\big) + s_T\big(\varepsilon(c_I,c_T)-\varepsilon(c_I,\varnothing)\big)$$

$s_I$ 调"多像原图"、$s_T$ 调"多听指令"——保真-编辑 trade-off 在这里变成了两个显式旋钮。

### 3.2 从 Emu Edit 到统一商业模型（泛读）

- **Emu Edit**：多任务（编辑 + 检测 + 分割等）联合训练 + 任务 embedding，数据质量与任务覆盖大幅提升；
- **SeedEdit / GPT-Image / Gemini 系 / FLUX Kontext**：编辑能力融入大一统生成模型，指令理解显著变强（复杂组合指令、多轮编辑）。共同特点：好用、快、指令泛化强；共同短板：**像素级保真无保证**——背景纹理、人脸 identity、文字常有可感知漂移。机制上这是天然的：它们把编辑当**条件生成**（重新长出一张"应该像原图"的图），而非**轨迹操作**（在原图的生成轨迹上动手术）。没有显式的源轨迹锚定，保真只能靠训练数据的隐式约束。

## 4. 对比实验：盲评（课堂实践）

协议：取 PIE-Bench 子集 20 例，两套系统各跑一遍——

- A：Lec 02/03 inversion（Direct Inversion 回锚）+ Lec 04 P2P；
- B：任一 instruction 模型（课程环境用开源 InstructPix2Pix；有 API 条件可换更强的商业模型）。

匿名随机排列后全组盲评两个维度（1–5 分）：**指令达成度**、**非编辑区保真度**。预期结论（历届稳定复现）：B 在达成度上占优且从不"崩"，A 在保真度上显著占优但对超参敏感、偶发失败。**两条路线的 trade-off 亲手量出来**，比读十篇论文的 claim 都牢。

## 5. 讨论：互补而非替代（HW3 候选题孵化）

把本讲和 Lec 03/04 放在一起，一个自然的研究问题浮出来：

> instruction 模型的便利 + inversion 的保真，能不能同时要？

几个可想的形态（选题工作坊 Lec 10 会回收）：
1. instruction 模型出"编辑草稿"，inversion 管线做"保真精修"（级联）；
2. 把源图的 inversion 轨迹/特征作为 instruction 模型的**额外条件**注入（训练时就喂）；
3. 用 inversion+attention 管线造**更高保真的训练三元组**，重走 InstructPix2Pix 循环但抬高数据上限。

各形态的可行性、成本、与现有工作的距离——留作课后思考题，Lec 10 提交一段话分析。

## 6. 本讲小结

- adapter = 给冻结模型开旁路，zero-conv 保证"从不破坏开始学"；IP-Adapter 给外观开了专用通道；
- instruction tuning 的核心是数据管线，training-free 方法是它的数据工厂（能力上限被数据锚定）；
- instruction 模型 = 条件生成范式，无源轨迹锚定 → 保真无保证；inversion = 轨迹操作范式，保真强但慢且敏感；
- 两条路线互补，融合地带是活跃的选题区。

## 核心论文

1. ⭐ Zhang et al., 2023. *Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet)*
2. ⭐ Brooks et al., 2022. *InstructPix2Pix: Learning to Follow Image Editing Instructions*
3. Ye et al., 2023. *IP-Adapter: Text Compatible Image Prompt Adapter*
4. Mou et al., 2023. *T2I-Adapter*
5. Sheynin et al., 2023. *Emu Edit: Precise Image Editing via Recognition and Generation Tasks*

## 延伸阅读

- FLUX.1 Kontext 技术报告（商业统一编辑模型中公开细节较多的一个，衔接 Lec 09）
- MagicBrush（人工标注的编辑数据集：另一条造数据路线）

## 踩坑记录

- **坑 5-1**：ControlNet 推理时 `controlnet_conditioning_scale` 与 CFG 相互作用强；固定一个扫另一个，别同时动。
- **坑 5-2**：sketch 类条件对线稿风格敏感（铅笔稿 vs 矢量线条 vs edge map 训练分布不同）；用 SVG 渲染的线条测试时注意与该 ControlNet 训练用的条件类型对齐。
- **坑 5-3**：InstructPix2Pix 的双 guidance 默认值（$s_I{=}1.5, s_T{=}7.5$）是论文针对其数据调的；盲评实验要公平，两系统都允许 3 组超参内自选最优。
- **坑 5-4**：盲评必须打乱 A/B 顺序且评分者不知来源；组内实测不打乱时"知道哪个是自己复现的系统"会带来 ~0.5 分偏差。
