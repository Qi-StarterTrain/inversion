# Lec 07 · 架构代际变化 II：Flow Matching 与 Rectified Flow 的反演

> **学习目标**
> 1. 完整推导 Flow Matching：条件概率路径 + 边缘化技巧，写出直线插值下的训练目标；
> 2. 理解 Rectified Flow 与 reflow 为什么允许 20–30 步采样，并回收 Lec 01 的 $v$-prediction 桥梁；
> 3. 掌握 flow inversion = 反向解 ODE，完成其误差分析并与 DDIM inversion 系统对比；
> 4. 精读三条新答案：RF-Solver（高阶 solver）、FireFlow（免费二阶）、RF-Inversion（最优控制）；
> 5. 理解 guidance distillation 如何抽掉 Null-text 的载体（本讲最重要的开放问题）。

> 数学重讲。完整推导见 [notes/flow-derivations.md](notes/flow-derivations.md)；实验见 [notebook.md](notebook.md)。本讲结束后发布 [HW2](../../homeworks/hw2-flow-inversion/README.md)。

---

## 0. 时间约定（先统一，否则全程混乱）

本讲采用 RF/SD3/FLUX 社区惯例：**$t=0$ 是数据，$t=1$ 是噪声**，插值写作

$$x_t = (1-t)\, x_0 + t\, x_1, \qquad x_0 \sim p_{\text{data}},\ x_1 \sim \mathcal N(0, I)$$

- **采样**：$t: 1 \to 0$（噪声→图）；**反演**：$t: 0 \to 1$（图→噪声）。
- 与 DDPM 的 $t$（0=数据, $T$=噪声，离散）方向一致但连续归一；与 FM 原论文（$t{=}1$ 为数据）**方向相反**——读论文先查每篇的时间约定（坑 7-1）。

## 1. Flow Matching：换一种方式"学会生成"

### 1.1 目标形态

学一个速度场 $v_\theta(x, t)$，使 ODE

$$\frac{dx}{dt} = v_\theta(x, t)$$

从 $t{=}1$ 的噪声积分到 $t{=}0$ 得到数据分布。问题：真实的"边缘速度场" $v^*(x,t)$（把噪声分布连续搬运成数据分布的场）没有闭式，不能直接回归。

### 1.2 边缘化技巧（FM 的全部魔法）

**条件**路径却极其简单：固定一对 $(x_0, x_1)$，直线插值 $x_t = (1-t)x_0 + tx_1$ 的条件速度是常数：

$$\frac{dx_t}{dt}\Big|_{x_0, x_1} = x_1 - x_0$$

FM 的核心定理（notes §1 完整证明）：**回归条件速度的期望，梯度上等价于回归边缘速度**：

$$\boxed{\ \mathcal L_{\text{CFM}} = \mathbb E_{t,\, x_0,\, x_1}\ \big\|\, v_\theta\big((1-t)x_0 + t x_1,\ t\big) - (x_1 - x_0)\,\big\|^2\ }$$

最优解 $v_\theta^*(x,t) = \mathbb E[x_1 - x_0 \mid x_t = x]$——**边缘场是穿过 $x$ 的所有直线的平均方向**。训练形态与 DDPM 的 $\mathcal L_{\text{simple}}$ 一样"傻"：采一对 $(x_0,x_1)$，插值，回归一个向量。没有 ELBO、没有噪声调度表。

### 1.3 与 diffusion 的统一（Lec 01 伏笔回收）

Lec 01 notes §3 的 $v$-prediction：$v = \sqrt{\bar\alpha}\,\varepsilon - \sqrt{1-\bar\alpha}\,x_0$ 是轨迹对"角度时间"的速度。FM 只是把插值系数从 $(\cos\phi, \sin\phi)$ 换成 $(1-t,\ t)$、把速度定义为对 $t$ 的导数——**diffusion（PF-ODE 视角）与 FM 是同一类"沿概率路径回归速度"框架下的不同参数化**（notes §3 给出显式换元词典：$\varepsilon$-pred ↔ $v$-pred ↔ FM-velocity 三向换算）。这就是为什么本课程从第一讲就坚持 ODE 语言：到这里，两代模型说的是同一句话。

## 2. Rectified Flow：把轨迹拉直

FM 训练用直线**插值**，但学到的**边缘场**轨迹不是直线（多条穿越直线的平均导致弯曲）。Rectified Flow 的补充：

1. **1-rectified flow** = 上面的 FM（高斯-数据配对随机）；
2. **reflow**：用当前模型自己生成配对 $(x_0^{\text{gen}}, x_1)$（噪声与它生成的图配对），重训——每次 reflow 使轨迹更接近直线；
3. 轨迹越直 → 欧拉大步长误差越小 → **20–30 步甚至更少即可采样**。SD3/FLUX 属于此族（工程上配合时移调度 timestep shifting，坑 7-2）。

**对反演的意义（双刃剑）**：轨迹直 → 反向积分同样可以大步长，朴素反演的离散化误差**先天更小**——这是好消息；坏消息在 §4。

## 3. 朴素 Flow Inversion

采样欧拉步与反演欧拉步完全对称：

$$\text{采样: } x_{t-\Delta} = x_t - \Delta\, v_\theta(x_t, t) \qquad\qquad \text{反演: } x_{t+\Delta} = x_t + \Delta\, v_\theta(x_t, t)$$

```python
@torch.no_grad()
def flow_invert(x0, cond, sigmas):            # sigmas: t grid, ascending 0 -> 1
    x = x0.clone()
    for t_cur, t_next in zip(sigmas[:-1], sigmas[1:]):
        v = velocity(x, t_cur, cond)           # transformer forward (FLUX/SD3)
        x = x + (t_next - t_cur) * v           # Euler, forward in t
    return x                                   # x_1: "noise"
```

形式比 DDIM inversion 还干净（没有 $\bar\alpha$ 系数），且误差结构同源：仍是"用 $v(x_t, t)$ 近似区间内的真实速度"的一阶截断误差 + 往返不对称（notes §4 定量展开）。

## 4. 新的误差版图：什么变了

与 SD1.5-DDIM 对比，flow 时代反演的误差构成发生三个移动（HW2 的实验就是量化这三条）：

| 误差项 | SD1.5 + DDIM | FLUX/SD3 + RF |
|---|---|---|
| 离散化 $e_{\text{disc}}$ | 50 步、轨迹弯 | 步数少（20–30，单步 $\Delta$ 大 ~2×）但轨迹直；**单步误差↑与轨迹直化↓竞争**，净效应需实测；且轨迹并非处处直（两端弯、中段直），均匀步长浪费预算 |
| guidance 偏移 $e_{\text{CFG}}$ | 显式 CFG 双分支，可优化 $\varnothing$ | **SD3：仍有显式 CFG**（问题同前）；**FLUX.1-dev：guidance 蒸馏为标量条件**，没有 uncond 分支——$e_{\text{CFG}}$ 换了存在形式：外推没有了，但 distilled 场对 guidance 值敏感且**不可通过 Null-text 式优化补偿（载体消失）** |
| VAE 下界 $e_{\text{VAE}}$ | 4 通道 VAE | 16 通道 VAE，往返损失显著更小 → **下界降低，对反演算法的精度要求反而提高**（以前藏在 VAE 误差下面的缺陷现在露出来） |

**本讲核心开放问题**（承 Lec 03 §1.4 与 Lec 06 §3 的宣判）：

> Null-text 的载体是"可优化的 uncond 分支"。FLUX.1-dev 把 guidance 蒸馏进权重后，这个自由量没了。**"逐图优化补偿"这一整派在 guidance-distilled 模型上如何重建？** 优化什么？文本 token？guidance 标量的逐步调度？某层的调制参数？——目前没有公认答案，是 HW3 的高价值选题。

## 5. 三条新答案（精读）

沿用 Lec 02 notes §5 的"误差项→方法"框架给新工作定位：

### 5.1 RF-Solver：高阶展开（攻 $e_{\text{disc}}$，优化派手艺的数值版）

对 RF 的 ODE 用常数变易法写出**精确解**，其中神经网络项的积分用 **Taylor 展开**估计到高阶（实现上二阶）：一步内额外评估一次速度导数方向，单步截断误差从 $O(\Delta^2)$ 降到 $O(\Delta^3)$（notes §5 推导）。代价：**每步 2× NFE**。配套 RF-Edit（V 注入，Lec 06 §4.3 已讲）构成完整编辑管线。

### 5.2 FireFlow：免费的二阶（攻 $e_{\text{disc}}$，工程巧思）

观察：相邻两步的中点速度评估可以**复用**——把上一步算过的中点速度缓存下来当本步的高阶信息，达到**二阶精度、摊销后每步 1× NFE**。方法论启示：solver 设计里"评估点共享"这类免费午餐值得先找，再谈加算力。

### 5.3 RF-Inversion：最优控制视角（换问题问，Direct Inversion 的精神续作）

前两者把反演当数值问题（把 ODE 解准）。RF-Inversion 把它当**控制问题**：构造受控 ODE

$$\frac{dx}{dt} = v_\theta(x,t) + \gamma\,\big(u(x,t \mid y) - v_\theta(x,t)\big)$$

其中 $u(x,t\mid y) = \frac{y - x}{1 - t}$ 是"直线开往目标 $y$"的条件场——它恰是一个 **LQR 问题的最优控制器**（notes §6：目标函数、解、以及"受控场等价于一条 rectified SDE"的结论）。反演时目标是噪声端、编辑重建时目标是原图 $y_0$：$\gamma$（论文中编辑侧记 $\eta$）直接调"贴原图 vs 听模型/新 prompt"。

**定位**：零优化、零 attention 手术、不追求把 ODE 解到多准——**保真不再靠"反演精确"，而靠"生成时持续被拉向原图"**。这与 Direct Inversion"误差不消灭、只管理"同属一个哲学谱系，但手段从离散回锚升级为连续控制场。局限也同源：拉力过强伤可编辑性（$\gamma$ 是新的保真-编辑旋钮），且拉向的是像素/latent 意义的原图，对"保 identity 但大改姿态"类编辑不如注入类方法灵活。

### 5.4 一张表收束（含 inversion-free 路线）

| 方法 | 哲学 | NFE/步 | 逐图优化 | 主攻 |
|---|---|---|---|---|
| 朴素 Euler 反演 | — | 1× | 无 | — |
| RF-Solver | 把 ODE 解准 | 2× | 无 | $e_{\text{disc}}$ |
| FireFlow | 把 ODE 解准（免费） | ~1× | 无 | $e_{\text{disc}}$ |
| RF-Inversion | 不求准，持续拉回 | 1× | 无 | 绕开 |
| FlowEdit（延伸） | 干脆不反演：源图与目标图之间直接构造 ODE 路径 | 视实现 | 无 | 取消问题 |

注意谱系的"押韵"：解准派 ↔ EDICT/不动点；控制派 ↔ Direct Inversion；取消派 ↔ 统一模型的预告（Lec 09）。**四年两代模型，回答问题的哲学结构原样重演**——这是比任何单个方法都值得带走的观察。

## 6. 本讲小结

- FM = 回归条件直线速度，边缘化技巧保证等价；RF/reflow 把轨迹拉直换来少步采样；
- diffusion 与 FM 在 ODE 语言下统一（三种参数化可显式换算），inversion 的问题形式不变：反向积分 + 误差控制；
- 误差版图三移动：离散化（大步 vs 直轨迹）、guidance（外推问题→蒸馏问题，**优化派载体消失**）、VAE（下界降低、要求变高）;
- 三条新答案 = 解准派（RF-Solver/FireFlow）+ 控制派（RF-Inversion），哲学结构与 SD 时代押韵；
- 最大的开放地带：guidance-distilled 模型上的可优化补偿、以及非均匀步长/两端加密的反演调度。

## 核心论文

1. ⭐ Lipman et al., 2022. *Flow Matching for Generative Modeling*
2. ⭐ Liu et al., 2022. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*
3. ⭐ Esser et al., 2024. *SD3*（本讲读 rectified flow 训练与时移调度部分）
4. ⭐ Rout et al., ICLR 2025. *Semantic Image Inversion and Editing using Rectified Stochastic Differential Equations (RF-Inversion)*
5. Wang et al., ICML 2025. *Taming Rectified Flow for Inversion and Editing (RF-Solver/RF-Edit)*
6. Deng et al., 2024. *FireFlow: Fast Inversion of Rectified Flow for Image Semantic Editing*

## 延伸阅读

- Kulikov et al., 2024. *FlowEdit*（inversion-free 路线代表）
- Albergo & Vanden-Eijnden, *Stochastic Interpolants*（FM/RF 的统一理论框架，理论向同学读）
- 后续高阶 solver 系（Adams-Bashforth-Moulton 等多步法用于 RF 反演）——数值分析背景的同学可从这里找题

## 踩坑记录

- **坑 7-1**：时间方向约定三方混战（FM 原文 $t{=}1$ 为数据；RF/SD3/FLUX $t{=}0$ 为数据；DDPM 离散 $t$）。读代码以 `sigmas` 数组的首尾值判断方向，别信注释。
- **坑 7-2**：SD3/FLUX 的 `sigmas` 带**时移**（resolution-dependent shift），不是均匀网格；反演必须用与采样**完全相同**的网格（含 shift 参数），否则往返对不上——"重建莫名差 3dB"九成是这里。
- **坑 7-3**：FLUX.1-dev 的 `guidance` 是模型输入标量：反演与重建须用**同一 guidance 值**；扫描 guidance 对反演误差的影响时注意它不等价于 CFG scale，量级感觉完全不同（典型 2–4）。
- **坑 7-4**：FLUX 文本条件有 T5 + CLIP 两路，反演时两路都要与源描述一致；只换其一做"编辑"会得到诡异的中间态。
- **坑 7-5**：二阶 solver（RF-Solver/FireFlow/Heun）对拍时注意 NFE 口径：按"每步"还是"总量"对齐，论文间口径不一，HW2 报告统一按**总 NFE** 画横轴。
