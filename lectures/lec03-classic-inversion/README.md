# Lec 03 · 经典反演方法谱系（SD 时代，2022–2023）

> **学习目标**
> 1. 以 Lec 02 的误差三分解为坐标系，建立经典反演方法族谱；
> 2. 精读 Null-text Inversion 与 Direct Inversion，能写出核心目标函数与伪代码；
> 3. 能推导 Negative-Prompt Inversion 的"精确性"及其失效条件；
> 4. 理解每个方法"修哪个误差源、付出什么代价"，为 HW1 的横向对比打基础。

> 关键推导集中在 [notes/method-derivations.md](notes/method-derivations.md)。本讲结束后发布 [HW1](../../homeworks/hw1-inversion-zoo/README.md)。

---

## 0. 谱系总览

回忆 Lec 02 的核心矛盾：**编辑需要 CFG（$w>1$），CFG 破坏 inversion**。经典方法谱系就是对这个矛盾（外加离散化误差）的四类回答：

```
                         朴素 DDIM Inversion (Song et al., 2020)
                                      │
        ┌────────────────┬────────────┴───────────┬──────────────────┐
        ▼                ▼                        ▼                  ▼
   【优化派】        【免优化派】             【精确可逆派】      【误差搬运派】
  "把重建轨迹      "找解析近似替代            "重新设计更新式，    "误差不消灭，
   优化回去"        逐图优化"                 让反演在代数上       只隔离——别让它
        │                │                    严格成立"           污染编辑分支"
        ▼                ▼                        ▼                  ▼
  Null-text (2022)   NPI (2023)              EDICT (2022)      Direct Inversion /
  Prompt-tuning      ProxEdit 等             BDIA (2023)       PnP Inversion (2023)
  Inversion (2023)                           不动点迭代系
        │                                                            │
        └──────── 攻击 e_CFG ────────┘      └── 攻击 e_disc ──┘      └─ 绕开两者 ─┘
```

四派的哲学一句话概括：

| 派别 | 哲学 | 代价 |
|---|---|---|
| 优化派 | 误差可以被逐图优化补偿掉 | 慢（分钟级/图） |
| 免优化派 | 优化的结果有解析近似 | 近似有适用条件 |
| 精确可逆派 | 从更新式层面根除离散化误差 | 2× NFE / 辅助变量漂移 |
| 误差搬运派 | 重建误差与编辑解耦即可，无需消灭 | 依赖双分支编辑框架 |

## 1. 优化派：Null-text Inversion ⭐精读

### 1.1 两个核心设计

**设计一：Pivotal trajectory（枢轴轨迹）**。先用 $w=1$ 做朴素 DDIM inversion，得到轨迹 $\{z_t^*\}_{t=0}^{T}$。这条轨迹重建质量好（Lec 02 E2 已验证），把它当作"锚"——后续所有优化都以它为回归目标，而不是直接优化像素重建。

**设计二：只优化 null embedding**。$w>1$ 重建时，guided 预测

$$\tilde\varepsilon = \varepsilon_\theta(z_t, \varnothing_t) + w\big(\varepsilon_\theta(z_t, C) - \varepsilon_\theta(z_t, \varnothing_t)\big)$$

中有一个"不承载语义"的自由量：null embedding $\varnothing$。把它升级为**逐时间步可学习变量** $\varnothing_t$，从 $t=T$ 到 $t=1$ 顺序优化：

$$\min_{\varnothing_t}\ \big\|\, z_{t-1}\big(\bar z_t;\ \varnothing_t,\ C,\ w\big) - z_{t-1}^*\,\big\|_2^2$$

其中 $\bar z_t$ 是上一步优化后 guided 轨迹的当前点，$z_{t-1}(\cdot)$ 是一步 DDIM 采样。每步内层优化 ~10 次迭代，$\varnothing_t$ 用 $\varnothing_{t+1}$ 热启动。

### 1.2 为什么这样设计（三个"为什么"）

1. **为什么不直接优化 $z_T$？** 直接对 $z_T$ 做像素重建优化容易把 $z_T$ 推离高斯域（Lec 02 §3.2 的出域问题），且一处误差全程放大；逐步锚定把优化问题拆成 $T$ 个良态的小问题。
2. **为什么优化 $\varnothing$ 而不是条件 embedding $C$？** $C$ 承载编辑语义——动了 $C$，后面换 prompt 编辑就没有干净的语义接口了。$\varnothing$ 只负责"把轨迹掰回来"，语义通道保持无损。**这是"重建-可编辑性"解耦的关键一招。**
3. **为什么逐 $t$ 而不是共享一个 $\varnothing$？** Lec 02 notes §3.1 显示 CFG 偏移量 $(w-1)(\varepsilon_c-\varepsilon_\varnothing)$ 随 $t$ 变化，单一 $\varnothing$ 补不平整条轨迹（论文消融也证实逐步版本显著更好）。

### 1.3 伪代码

```python
# Phase 1: pivotal inversion (w=1)
z_star = ddim_invert(z0, C_src, cfg=1.0)          # trajectory {z*_t}, Lec 02 已实现

# Phase 2: null-text optimization (w=7.5)
null = get_null_embedding()                        # init from tokenizer("")
z_bar, null_list = z_star[T], []
for t in reversed(timesteps):                      # T -> 1
    null = null.clone().requires_grad_(True)
    opt = Adam([null], lr=1e-2)
    for _ in range(N_INNER):                       # ~10
        z_prev = ddim_step_cfg(z_bar, t, null, C_src, w=7.5)
        loss = F.mse_loss(z_prev, z_star[t-1])
        opt.zero_grad(); loss.backward(); opt.step()
        if loss < EARLY_STOP: break                # 论文技巧：early stop 省一半时间
    null_list.append(null.detach())
    z_bar = ddim_step_cfg(z_bar, t, null, C_src, w=7.5).detach()
# 编辑时：换 C_src -> C_tgt（或交给 P2P），null_list 原样重放
```

### 1.4 特性与局限

- **修什么**：$e_{\text{CFG}}$（主攻）；对 $e_{\text{disc}}$ 也有间接补偿（优化把它一起吸收了）。
- **代价**：每图 $T \times N_{\text{inner}}$ 次 UNet 前向 + 反传，分钟级。
- **重建-可编辑性旋钮**：内层步数/early-stop 阈值。优化过强 → 轨迹锚死，编辑改不动（Lec 02 §6 的预言在此兑现；HW1 要求展示这个 trade-off）。
- **隐含依赖**：显式的 CFG 双分支结构。这个依赖在 guidance-distilled 模型（FLUX.1-dev）上不成立——Lec 07 的开放问题。

## 2. 免优化派：Negative-Prompt Inversion (NPI)

### 2.1 一个近乎免费的观察

Null-text 优化收敛后的 $\varnothing_t^*$，实验上非常接近**源 prompt 的 embedding** $C_{\text{src}}$。于是干脆不优化，直接令 $\varnothing := C_{\text{src}}$（即把源 prompt 当负向 prompt 用）。

**为什么这是"精确"的**（完整推导见 notes §2）：重建时

$$\tilde\varepsilon = \varepsilon_\theta(z_t, C_{\text{src}}) + w\big(\varepsilon_\theta(z_t, C_{\text{src}}) - \varepsilon_\theta(z_t, C_{\text{src}})\big) = \varepsilon_\theta(z_t, C_{\text{src}})$$

**guidance 项恒等消零**——$w$ 任意大，重建走的都是与 $w=1$ 反演完全相同的速度场。重建精度直接回到朴素 inversion 的水平（只剩 $e_{\text{disc}}$ + $e_{\text{VAE}}$），零优化成本。

### 2.2 编辑时怎么用 & 何时失效

编辑：条件用 $C_{\text{tgt}}$、负向用 $C_{\text{src}}$，则 $\tilde\varepsilon = \varepsilon(C_{\text{src}}) + w(\varepsilon(C_{\text{tgt}}) - \varepsilon(C_{\text{src}}))$——guidance 方向恰好是"从源语义指向目标语义"的差分方向，物理意义反而更干净。

失效条件（HW1 失败案例分析的富矿）：
- 编辑分支的 $\tilde\varepsilon$ 仍是外推（$C_{\text{tgt}} \ne C_{\text{src}}$ 时 guidance 项不再为零），编辑幅度大时轨迹偏移回归；
- 没有任何逐图自由量 → 无法吸收 $e_{\text{disc}}$，少步数场景下明显不如 Null-text；
- 源 prompt 质量直接决定效果（caption 不准 = 负向方向不准）。

## 3. 精确可逆派：EDICT

### 3.1 思想：从 normalizing flow 借来仿射耦合

朴素反演不可精确逆的根源（Lec 02 notes §1）：更新式里 $\varepsilon_\theta$ 吃的是"要被更新的那个变量自己"。**仿射耦合（affine coupling）**的经典解法：维护两条序列 $x, y$，每次只更新其中一条，而 $\varepsilon_\theta$ 只吃**另一条**：

$$x^{\text{inter}} = a_t\, x_t + b_t\, \varepsilon_\theta(y_t, t) \qquad
y^{\text{inter}} = a_t\, y_t + b_t\, \varepsilon_\theta(x^{\text{inter}}, t)$$

每一步都是"已知量的仿射变换"→ 代数上**严格可逆**（反演就是按相反顺序解一次线性方程，notes §3 给出完整正反推导）。再加一步混合防两序列漂移：

$$x_{t-1} = p\, x^{\text{inter}} + (1-p)\, y^{\text{inter}}, \qquad y_{t-1} = p\, y^{\text{inter}} + (1-p)\, x_{t-1}$$

（混合同样是可逆仿射。）初始化 $x_T = y_T = z_T$。

### 3.2 特性与局限

- **修什么**：$e_{\text{disc}}$ 被**根除**（数学上精确，误差只剩浮点舍入）；且因为精确，反演时**可以直接带 $w>1$**——一并绕开了 $e_{\text{CFG}}$ 的反演端问题。
- **代价**：每步 2 次 UNet 前向（2× NFE）；混合系数 $p$ 影响稳定性（$p$ 太小两序列漂移、太大混合矩阵接近奇异，反演数值放大误差——HW1 选 EDICT 的同学重点消融这里）；实现细节多、易写错。
- 后续 BDIA 用双向积分近似达到类似的精确性且只需 1× NFE（泛读）。

## 4. 误差搬运派：Direct Inversion / PnP Inversion ⭐精读

### 4.1 换一个问题问

前三派都在问"怎么把重建误差做小"。Direct Inversion 问的是：**编辑真的需要重建误差小吗？**

编辑的标准形态（Lec 04 详细展开）是双分支：源分支重放原图轨迹、编辑分支被注入源信息。观察：源分支的作用只是**提供正确的源信息**（attention/feature），它自己"走没走准"完全可以强行修正——反正它不输出最终图像。

### 4.2 方法：三行代码

沿用朴素 $w=1$ 反演轨迹 $\{z_t^*\}$。编辑时双分支并行去噪，**每一步把源分支硬拉回 $z_t^*$**：

```python
for t in timesteps:                       # T -> 1
    z_src = ddim_step_cfg(z_src, t, ...)  # source branch
    z_edit = ddim_step_cfg(z_edit, t, ...)# edit branch (P2P/MasaCtrl 注入发生在这里面)
    z_src = z_star[t-1]                   # <- 全部创新：disparity 只加回源分支
```

重建误差（无论来自离散化还是 CFG）在源分支每步清零，**从不进入编辑分支**；编辑分支得到的是"完美源信息 + 自由的编辑动力学"。

### 4.3 特性与讨论

- **修什么**：不修，隔离。$e_{\text{disc}}$、$e_{\text{CFG}}$ 都被关在源分支里。
- **代价**：几乎没有（不增加 NFE、无优化、无超参）。前提是你的编辑方法本来就是双分支形态——它是编辑框架的补丁，不是独立的反演算法（单纯要"重建一张图"它帮不上忙）。
- 配套贡献 PIE-Bench（700 图 × 10 类编辑 + mask），成为编辑评测标准协议之一（Lec 10 用）。
- **方法论上的启示**：当一条线卷到极致（优化派/可逆派都在把重建误差往小做），**重新定义问题**（"误差不用小，隔离就行"）往往是性价比最高的创新。这一课比方法本身重要。

## 5. 横向对比

| 方法 | 攻击目标 | 额外 NFE | 逐图优化 | 反演可带 $w>1$ | 重建质量 | 可编辑性 | 实现难度 |
|---|---|---|---|---|---|---|---|
| 朴素 DDIM inv | — | 1× | 无 | ✗（崩） | 差（带 CFG 时） | 好 | ★ |
| Null-text | $e_{\text{CFG}}$ | 1× + 优化 | 分钟级 | （无需） | 很好 | 中（旋钮敏感） | ★★ |
| NPI | $e_{\text{CFG}}$ | 1× | 无 | （恒等消零） | 好 | 好 | ★ |
| EDICT | $e_{\text{disc}}$ | 2× | 无 | ✓ | 精确 | 好 | ★★★ |
| Direct Inv | 隔离全部 | ~2×（双分支本来就有） | 无 | 源分支无所谓 | （不适用） | 很好 | ★ |

## 6. 讨论：这条线为什么饱和了

把 2022–2024 的 inversion 论文按"误差项 × 手段"填进一张二维表，会发现每个格子都已有人：优化的/解析的/精确的/隔离的 × CFG 误差/离散化误差。此后的"新 inversion 算法"多为格子内的增量改进——这就是导论里"单纯提出更好的 inversion 竞争激烈"的具体含义。

但注意：**这张表的前提是 DDPM + UNet + 显式 CFG**。Lec 06/07 会看到，DiT + Flow + guidance distillation 把表的三个坐标轴全换了——每个格子都要重新回答，而且很多格子还是空的。谱系饱和的终点，恰是下一代研究的起点。

## 7. 本讲小结

- 四派 = 对"CFG 破坏 inversion + 离散化误差"的四种回答：优化补偿 / 解析近似 / 代数根除 / 误差隔离；
- Null-text 的精髓是 pivot 锚定 + 只动不承载语义的 $\varnothing_t$（重建与可编辑性解耦）；
- NPI 的精髓是一行恒等式：负向 prompt = 源 prompt ⟹ guidance 项消零；
- Direct Inversion 的精髓是重新定义问题：误差不必消灭，隔离即可；
- 谱系饱和的坐标系（DDPM/UNet/CFG）正在被下一代模型整体替换。

## 核心论文

1. ⭐ Mokady et al., 2022. *Null-text Inversion for Editing Real Images using Guided Diffusion Models*
2. ⭐ Ju et al., 2023. *PnP Inversion (Direct Inversion): Boosting Diffusion-based Editing with 3 Lines of Code*
3. Miyake et al., 2023. *Negative-Prompt Inversion*
4. Wallace et al., 2022. *EDICT: Exact Diffusion Inversion via Coupled Transformations*
5. Zhang et al., 2023. *Exact Diffusion Inversion via Bi-directional Integration Approximation (BDIA)*

## 延伸阅读

- Dong et al., *Prompt Tuning Inversion*（优化派变体：优化条件侧的插值 embedding）
- Han et al., *ProxEdit / Proximal Guidance*（NPI 的正则化改进）
- Garibi et al., *ReNoise*（不动点迭代系的代表性实现，衔接 Lec 02 notes §2 改进方向 B）

## 踩坑记录

- **坑 3-1**：Null-text 优化中 `z_bar` 忘记 `detach()` → 计算图跨时间步累积，显存爆炸。每个 $t$ 结束必须切断。
- **坑 3-2**：Null-text 的 $\varnothing_t$ 列表与采样时间步的**对应顺序**极易错位（反演升序、重放降序）；保存时带上 $t$ 做 key，不要靠 list 下标。
- **坑 3-3**：NPI 复现"重建不如论文"→ 九成是源 prompt 与反演 prompt 不一致，或负向 embedding 忘了替换 padding 部分。
- **坑 3-4**：EDICT 两序列用 fp16 漂移显著，官方实现用 fp64 做混合步；对拍先上高精度。
- **坑 3-5**：Direct Inversion 拉回源分支时用错轨迹方向（拉成 $z_{t}^*$ 而非 $z_{t-1}^*$），现象是"编辑结果整体发糊"——因为源信息滞后了一步。
