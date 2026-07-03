# Lec 06 · 架构代际变化 I：从 UNet 到 DiT

> **学习目标**
> 1. 掌握 DiT / MM-DiT 架构：patchify、token 化、文本-图像 token 联合 attention、FLUX 的双流/单流块；
> 2. 对照 Lec 04 §6 的依赖清单**逐条宣判**：UNet 编辑工具箱在 DiT 上哪里失效、为什么；
> 3. 精读 Stable Flow 与 KV-Edit，理解 token 时代编辑的新答案：vital layers、KV 缓存、V 注入；
> 4. 形成"新问题清单"——本讲的每个未解问题都是 HW3 候选题。

> 实践见 [notebook.md](notebook.md)。本讲只讲**架构**变化；采样范式（flow matching）的变化在 Lec 07，两讲合起来才是完整的"代际变化"。

---

## 1. 架构演化时间线

```
2022  SD1.5/2.x     UNet + 单 CLIP encoder + cross-attn     ← Lec 01-05 的全部世界
2023  SDXL          UNet 变大 + 双 text encoder              ← 第一次警报
2023  DiT/PixArt-α  Transformer 替代 UNet（类内 cross-attn 还在）
2024  SD3 / FLUX    MM-DiT：文/图 token 联合 attention        ← 世界观重置
```

**SDXL 是预演**：双 text encoder（CLIP ViT-L + OpenCLIP bigG 拼接）让"优化 text embedding"类方法（Null-text、prompt-tuning）遇到第一个问题——优化哪个？两个一起优化的自由度与耦合怎么处理？很多 SD1.5 代码直接不能跑。这只是接口层面的麻烦，真正的结构性变化在后面。

## 2. DiT 与 MM-DiT 解剖

### 2.1 token 化

$$z \in \mathbb R^{4\times64\times64} \xrightarrow{\ \text{patchify } 2\times2\ } \text{4096 tokens} \times d$$

空间结构从"特征图的形状"变成"token 的位置编码"（SD3/FLUX 用 2D RoPE）。没有卷积、没有分辨率金字塔、没有 encoder/decoder 不对称——**各向同性的块堆叠**（FLUX：19 个双流块 + 38 个单流块）。

### 2.2 MM-DiT：cross-attention 消失了

UNet 时代文本影响图像的通道是专门的 cross-attn 层（Q=图像, KV=文本）。MM-DiT 改为：**文本 token 与图像 token 拼成一个序列，做联合 self-attention**：

$$\text{Attn}\Big(\underbrace{[\,T_1..T_L;\ I_1..I_{4096}\,]}_{\text{一个序列}}\Big)\quad\Rightarrow\quad
\text{attention 矩阵天然分四块: } \begin{bmatrix} T{\to}T & T{\to}I \\ I{\to}T & I{\to}I \end{bmatrix}$$

文/图各有自己的投影权重（双流块）或共享（单流块），但 attention 是一锅炖的：每个图像 token 同时 attend 全部图像 token 和全部文本 token，权重在两种模态间**共同归一化**。"cross-attention"没有消失，而是化为联合矩阵中的 $I{\to}T$ 块——但它不再是一个可以整体 hook 的独立模块，且与 $I{\to}I$ 竞争同一份 softmax 质量。

（另一处变化：AdaLN——timestep/全局条件通过调制层参数注入，而非拼 token。对编辑影响较小，了解即可。）

## 3. 宣判：Lec 04 依赖清单逐条对质

| Lec 04 的依赖 | 判决 | 细节 |
|---|---|---|
| 独立 cross-attn 模块可 hook | **失效** | 只能 hook 联合 attention，再自己按 token 区段切出 $I{\to}T$ 块；P2P 的"替换 word 的 map"要重新定义（softmax 跨模态归一化，单独换一块会破坏归一化） |
| attention map 可 reshape 回 2D | **半失效** | $I{\to}I$ 块（4096×4096）仍可 reshape；但含文本段的行/列不再是纯空间对象 |
| 卷积 residual feature 可注入 | **失效** | 没有卷积特征图；PnP 的注入对象不存在，需在 token 表示或 attention 的 Q/K/V 上重新定义 |
| encoder/decoder 层级分工 | **失效→重测绘** | 各向同性堆叠下"只注 decoder"无意义；但层功能分化**依然存在**，只是分布不同且不再单调（Stable Flow 的核心发现，见 §4.1） |
| 显式 CFG 双分支 | **失效（FLUX.1-dev）** | guidance 蒸馏进模型（guidance 作为标量条件输入），没有 uncond 分支可优化——Null-text 的载体消失（Lec 07 展开） |

结论：**不是方法失效，是方法的"地址"失效**。布局/外观/细节三通道的物理量还在网络里，但住址全变了——token 时代编辑的第一件事是**重新测绘**。

## 4. 新答案：三个案例精读

### 4.1 Stable Flow：vital layers ⭐

**问题**：各向同性的 57 层里，该往哪层注入？

**测绘方法**：逐层做"移除该层→测输出图像的感知变化"，变化大的层 = **vital layers**。发现：vital layers 稀疏分布、**不单调**（并非越深越语义）——UNet 时代"浅层细节、深层语义"的直觉不可迁移，必须逐模型实测。

**编辑方法**：只在 vital layers 做 attention 注入（源分支的注意力信息注入编辑分支），其余层放开。真实图用 Euler 反向 ODE 反演 + **latent nudging**（反演起点上加微小扰动改善可编辑性）。一套 vital layers 同时支撑非刚性编辑、加物体、换物体、全局修改——某种意义上统一了 P2P/MasaCtrl 在 UNet 上分家的能力。

**方法论启示**：层测绘（layer probing）本身就是贡献。换任何新 backbone，第一步都是把这张"哪层管什么"的地图重新画出来。

### 4.2 KV-Edit：KV 缓存即背景 ⭐

**观察**：联合 self-attention 里，图像 token 的 **K/V 就是"图像内容的可检索表示"**。背景保持问题可以变成：**背景区域 token 的 K/V 在反演时缓存，编辑生成时原样复用**，只让前景（编辑区）token 重新计算——背景不是"被约束得像原图"，而是**在 attention 的意义上就是原图**。

这是 token 化带来的**新可能性**而不只是补救：UNet 的卷积特征做不到这种 token 粒度的精确外科手术（感受野纠缠）。也回答了 Lec 04 依赖清单的一个正面问题：token↔区域的对应性反而比卷积特征更干净。

### 4.3 RF-Edit（RF-Solver 的编辑部分）：V 注入

在 FLUX 特定块的 self-attention 中，把反演过程存下的 **V（value）特征**在编辑生成时替换/共享进来，实现结构保持——即 MasaCtrl 的"KV 换源"思想在 MM-DiT 上的对应物（该工作同时贡献高阶 ODE solver，属于 Lec 07 的内容；这里只看它的注入设计）。注意超参形态和 UNet 时代一致：注入哪些块（层范围）、注入几步（`inject` 步数）——**三设计轴（注入什么/哪层/哪步）在新架构下原封不动地回归**，只是每个轴上的答案换了。

## 5. 新问题清单（= 研究机会）

1. **token↔区域对应与语义定位**：$I{\to}T$ 块能否像 UNet cross-attn map 一样当"软分割"用？跨模态共同归一化带来的偏置如何校正？（notebook 实验直接触及）
2. **identity 住在哪**：K/V？V？特定块的 token 表示？KV-Edit 和 RF-Edit 给了两个经验答案，但缺系统研究——"DiT 的 token-level identity 表征"本身可以是一篇论文；
3. **P2P 式词级操作的 MM-DiT 版**：跨模态归一化下如何做 map 替换/加权而不破坏分布？
4. **层测绘的自动化与可迁移性**：vital layers 随模型/分辨率/步数变吗？能否有理论刻画而不是逐个 probe？
5. **结构化控制的接入点**：sketch/SVG 条件在 token 序列里怎么进最自然（拼 token？调制？专用 K/V？）——与组内方向直接相关。

## 6. 本讲小结

- MM-DiT：文/图 token 联合 attention，cross-attn 化为联合矩阵的一个块，与 $I{\to}I$ 竞争 softmax 质量；
- UNet 工具箱五条依赖逐条宣判：物理量还在、地址全变，第一要务是重新测绘；
- 三个新答案：vital layers（往哪注）、KV 缓存（背景即 KV）、V 注入（MasaCtrl 的转世）；三设计轴框架原样适用；
- token 化不只是破坏，也带来 UNet 做不到的新能力（token 粒度外科手术）。

## 核心论文

1. ⭐ Peebles & Xie, 2022. *Scalable Diffusion Models with Transformers (DiT)*
2. ⭐ Esser et al., 2024. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3)*（本讲读 MM-DiT 架构部分；flow 部分 Lec 07）
3. ⭐ Avrahami et al., 2024. *Stable Flow: Vital Layers for Training-Free Image Editing*
4. Zhu et al., 2025. *KV-Edit: Training-Free Image Editing for Precise Background Preservation*
5. Wang et al., 2024/2025 (ICML). *Taming Rectified Flow for Inversion and Editing (RF-Solver / RF-Edit)*（本讲读 RF-Edit 注入部分）

## 延伸阅读

- Chen et al., *PixArt-α*（高效 DiT 训练；类内 cross-attn 的过渡形态）
- FLUX.1 开源代码（双流/单流块的第一手结构参考，比任何转述都准）
- Dalva et al., *FluxSpace*（RF transformer 的解耦语义编辑方向）
- DiTCtrl（MM-DiT attention 控制在视频上的延伸，衔接 Lec 09 的多模态展望）

## 踩坑记录

- **坑 6-1**：显存量级换挡——FLUX.1-dev fp16 权重 ~24GB，加激活轻松溢出；课程实验统一用量化（fp8/NF4）或 offload，并在报告注明精度（量化会影响反演误差的测量，对比实验须同精度）。
- **坑 6-2**：hook 联合 attention 时，文本段与图像段的**边界索引**依赖具体实现（FLUX 文本在前 512 token；SD3 不同）；切 $I{\to}T$ 块前先打印序列布局确认，别抄别人代码里的 magic number。
- **坑 6-3**：4096×4096 的 $I{\to}I$ attention 矩阵单层单步 ~64MB（fp32）；存全层全步必爆，先定采样计划（哪些层哪些步）再跑。
- **坑 6-4**：FLUX 的 RoPE 在非训练分辨率上行为变化，1024 之外的分辨率做编辑实验前先验证纯生成质量。
- **坑 6-5**：diffusers 的 FLUX/SD3 pipeline 与 SD1.5 的 API 差异大（`FluxPipeline` 无经典 `unet` 属性，是 `transformer`）；Lec 01–04 的 utils 不能直接复用，课程 repo 单独维护 `utils_dit.py`。
