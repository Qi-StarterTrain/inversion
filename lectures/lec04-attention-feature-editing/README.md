# Lec 04 · 注意力与特征编辑（UNet 时代的编辑工具箱）

> **学习目标**
> 1. 建立 UNet 内部"哪里控制什么"的地图：cross-attn ≈ 语义布局，self-attn ≈ 结构外观，residual feature ≈ 空间细节；
> 2. 精读 Prompt-to-Prompt 与 MasaCtrl，能写出注入规则的伪代码，并能徒手实现 attention processor；
> 3. 用一张统一双分支框图组织 P2P / MasaCtrl / PnP，说清"注入什么、从哪层注入、注多久"三个设计轴；
> 4. 列出这套工具箱对 UNet 结构的依赖清单（Lec 06 崩塌的伏笔）。

> 实践见 [notebook.md](notebook.md)（attention map 可视化）。本讲与 Lec 03 合并支撑 HW1 的编辑环节。

---

## 1. UNet 解剖：编辑者的地图

SD1.5 的 UNet 去噪一步，信息流经三类可拦截部位：

```
z_t ──┬─ ResBlock(卷积特征 f)──┬─ Self-Attention(Q,K,V 均来自图像) ──┬─ Cross-Attention(Q来自图像, K,V来自文本) ──> ...
      │      空间细节/纹理      │        图内结构对应/外观传播          │           文本→空间的语义布局
      └── down blocks (64→8) ──┴── mid block ──┴── up blocks (8→64) ──┘
```

图占位：`assets/lec04-unet-map.png`（UNet 结构 + 三类拦截点标注，请自行截图贴入）

三个经验规律（notebook 里全部亲手验证）：

1. **Cross-attention map 是"软分割图"**：token $k$ 的 map $M[:, k]$ 高亮该词对应的空间区域。语义在 16×16 分辨率层最干净（8×8 太粗、32/64 太碎）。
2. **Self-attention 携带结构与外观的"图内对应关系"**：patch 之间谁像谁、外观从哪里传播到哪里。
3. **时间维度有分工**：早期步（高噪声）决定布局与形状，后期步（低噪声）决定纹理与细节——所以所有注入方法都有"注入到第 $\tau$ 步为止"的超参。

## 2. Prompt-to-Prompt (P2P) ⭐精读

**设定**：源 prompt $P$ 与目标 prompt $P^*$，双分支同噪声/同轨迹并行去噪；编辑分支的 cross-attention 被源分支**按词级规则**改写。

### 2.1 三种操作

记 $M_t$ / $M_t^*$ 为源/编辑分支在步 $t$ 的 cross-attention map：

**(a) Word Swap（换词）**，如 "cat" → "dog"：

$$\text{Edit}(M_t, M_t^*) = \begin{cases} M_t^* & t < \tau \\ M_t & t \ge \tau \end{cases}$$

早期步强制沿用源 map（锁定布局与形状），后期放开让新词自己长细节。$\tau$ 是"形状保持 vs 编辑自由"的旋钮（换 cat→dog 用大 $\tau$；换 cat→bicycle 形状差异太大，必须减小 $\tau$）。

**(b) Prompt Refinement（加词）**，如 "a cat" → "a cat wearing a hat"：建立词对齐映射 $A$（公共词一一对应），公共词沿用源 map、新词的 map 放行：

$$\big(\text{Edit}(M_t, M_t^*)\big)_{i,j} = \begin{cases} (M_t^*)_{i,j} & A(j) = \text{None（新词）} \\ (M_t)_{i,A(j)} & \text{否则} \end{cases}$$

**(c) Reweight（调强度）**：对指定词 $j^\*$ 的 map 乘系数 $c\in[-2,2]$，控制该概念的表达强度（"snowy" 加雪量）。

### 2.2 Local Blend（局部化）

纯 attention 替换仍可能全局漂移。P2P 的补丁：用编辑相关词的 attention map 阈值化出 mask $m_t$，每步做 latent 拼接：

$$z^{\text{edit}}_{t-1} \leftarrow m_t \odot z^{\text{edit}}_{t-1} + (1-m_t)\odot z^{\text{src}}_{t-1}$$

编辑只发生在 mask 内，背景直接抄源分支。**注意**：这一步与 Direct Inversion 的回锚（Lec 03 §4）在真实图像编辑时是黄金搭档——源分支先被拉回真轨迹，local blend 抄的才是"真背景"。

### 2.3 P2P 与 inversion 的接口

P2P 原文演示多在**生成图**上（$z_T$ 已知）。用于**真实图**时：$z_T$ 与源轨迹来自 Lec 02/03 的 inversion——inversion 质量直接决定 P2P 上限，这正是 HW1 把"inversion 方法 × P2P 编辑"做成矩阵实验的原因。

## 3. MasaCtrl：非刚性编辑

P2P 锁 cross-attention map = 锁**布局**，因此擅长换物体/风格（刚性编辑），做不了"让猫站起来"（非刚性：布局必须变）。

MasaCtrl 反其道：**布局放开，外观锁定**。做法是 mutual self-attention——编辑分支的 self-attention 里，Query 保留自己（新布局由目标 prompt 驱动生成），**Key/Value 换成源分支的**（外观/纹理从原图检索）：

$$\text{Attn} = \text{softmax}\Big(\frac{Q^{\text{edit}} (K^{\text{src}})^\top}{\sqrt d}\Big) V^{\text{src}}$$

直觉：Q 问"我这个新姿态的每个位置该长什么样"，KV 答"从原图里把对应外观搬过来"。

两个必要的限制（论文消融）：只在 **decoder 层 + 较晚的步**启用（早期步/encoder 层启用会把旧布局也带回来，编辑失效）；配合 cross-attention map 提取的前景 mask，避免前景外观污染背景。

**对照记忆**：P2P 换 cross-attn 的 **map**（布局通道）；MasaCtrl 换 self-attn 的 **K,V**（外观通道）。一个锁布局改外观，一个锁外观改布局——正交互补。

## 4. Plug-and-Play (PnP)：特征注入

第三个通道：把源分支 UNet **decoder 中层的 residual 卷积特征 $f^{(l)}_t$** 与 **self-attention map** 直接替换进编辑分支（cross-attention 不动，完全交给目标 prompt）。

- 特征注入层的选择是消融重点：太浅（高分辨率）→ 把源图纹理原样抄来，编辑不动；太深 → 结构约束不足。论文选 decoder 第 4 层特征 + 第 4–11 层 self-attention；
- 与 P2P 的差异：PnP 不需要源/目标 prompt 词级对齐（对 prompt 格式鲁棒，适合 caption 自动生成的场景），代价是可控粒度更粗（没有词级操作）。

## 5. 统一框架：双分支 + 三个设计轴

```
                    ┌──────────── source branch ────────────┐
 z_T ──(inversion)──┤  重放源轨迹（Direct Inv: 每步回锚 z*_t）  ├──┐
                    └────────────────────────────────────────┘  │ 注入 I(·)
                    ┌──────────── edit branch ──────────────┐   │
 z_T ───────────────┤  目标条件驱动去噪，接收注入              ├◄──┘
                    └────────────────────────────────────────┘
```

一切 training-free 编辑方法 = 在这张图上回答三个问题：

| 设计轴 | P2P | MasaCtrl | PnP |
|---|---|---|---|
| **注入什么** | cross-attn map | self-attn 的 K,V | residual feature + self-attn map |
| **哪些层** | 全部 cross-attn（16×16 为主力） | decoder 层 | decoder 特定层 |
| **哪些步** | $t < \tau$（早期） | 较晚步起 | 前段步 |
| 锁住的是 | 布局 | 外观 | 结构+外观 |
| 擅长 | 换物/风格/增删词 | 非刚性（姿态/动作） | 大幅语义转换 |

**方法选择速查**：改什么就放开什么通道，保什么就注入什么通道。这个框架也是读后续论文（包括 DiT 时代的新工作）的通用坐标系。

## 6. 依赖清单：这套工具箱押注了什么（Lec 06 伏笔）

| 依赖 | 具体假设 | DiT 时代的命运 |
|---|---|---|
| 存在独立的 cross-attention 模块 | 文本→图像有专门的 attention 层可 hook | MM-DiT 中消失（文/图 token 联合 self-attn）|
| attention map 可 reshape 回 2D | $M \in \mathbb R^{HW\times L}$，空间结构显式 | token 序列含文本段，reshape 语义改变 |
| 存在卷积 residual feature | PnP 的注入对象 | 无卷积，只有 token 流 |
| encoder/decoder 层级不对称 | "只注 decoder"这类选择有意义 | 各向同性堆叠，层功能分化需重新测绘 |
| 显式 CFG 双分支 | local blend/优化补偿的载体 | 蒸馏模型中消失 |

**先记住这张表**，Lec 06 逐条宣判并介绍新答案。

## 7. 本讲小结

- 三通道地图：cross-attn=布局、self-attn=结构外观、residual feature=细节；时间维早期定布局、后期定细节；
- P2P 换 map 锁布局，MasaCtrl 换 KV 锁外观，PnP 注特征锁结构——三者是"注入什么/哪层/哪步"三轴上的不同取点；
- 双分支 + 注入是 training-free 编辑的统一形态，inversion 决定其在真实图上的上限；
- 整套体系深度绑定 UNet + 显式 cross-attn + CFG——下一讲看它如何崩塌与重建。

## 核心论文

1. ⭐ Hertz et al., 2022. *Prompt-to-Prompt Image Editing with Cross Attention Control*
2. ⭐ Cao et al., 2023. *MasaCtrl: Tuning-Free Mutual Self-Attention Control*
3. Tumanyan et al., 2022. *Plug-and-Play Diffusion Features for Text-Driven Image-to-Image Translation*
4. Parmar et al., 2023. *Zero-shot Image-to-Image Translation (pix2pix-zero)*（泛读：编辑方向向量 + cross-attn guidance）

## 延伸阅读

- Chefer et al., *Attend-and-Excite*（attention 作为优化目标而非替换对象——第四种用法）
- Epstein et al., *Diffusion Self-Guidance*（用 attention/feature 定义可微编辑约束）

## 踩坑记录

- **坑 4-1**：diffusers 的 `AttnProcessor` 接口随版本变化（`__call__` 签名、head 维度排布）；课程锁定版本下先跑通官方示例再改造。
- **坑 4-2**：缓存 attention map 必须 `detach().cpu()` 且按需下采样——50 步 × 全层 × 8 头 的 map 轻松吃掉数十 GB。
- **坑 4-3**：cross-attn map 做可视化时记得对 head **求平均后再** softmax 归一化到 [0,1]；先归一再平均会洗掉对比度。
- **坑 4-4**：P2P refinement 的词对齐是 **tokenizer 级**而非单词级——"snowy" 可能被切成多个 token，对齐映射要在 token id 序列上建。
- **坑 4-5**：MasaCtrl 若在全部层/全部步启用 → 输出几乎等于原图。"编辑无效"多半是启用范围过宽，先按论文默认（decoder + 后半程步）复现。
- **坑 4-6**：双分支实现建议 batch 维拼接（src/edit 各占一半）保证严格同步；分开两次前向容易因随机数状态/精度差异不同步。
