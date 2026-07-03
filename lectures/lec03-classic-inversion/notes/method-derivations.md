# Lec 03 推导 Notes · 四派方法的数学细节

> 前置：Lec 02 notes（误差三分解、CFG 偏移分析）。沿用记号：$\tilde\varepsilon_w(z,t;\varnothing,C) = \varepsilon_\theta(z,t,\varnothing) + w(\varepsilon_\theta(z,t,C)-\varepsilon_\theta(z,t,\varnothing))$。

---

## §1 Null-text Inversion 的目标函数分析

### 1.1 逐步优化为什么是良态的

全局做法（对照组）：直接优化 $z_T$ 最小化端到端重建误差

$$\min_{z_T}\ \|\,\text{Sample}_w(z_T) - z_0\,\|^2$$

问题：(a) 需要对 50 步采样整体反传（显存/时间不可行，即使用 gradient checkpointing 也病态）；(b) 目标函数高度非凸，$z_T$ 容易被推离高斯域。

Null-text 的拆解：以 pivot 轨迹 $\{z_t^*\}$ 为锚，把一个 $T$ 步的全局问题拆成 $T$ 个**单步**问题：

$$\min_{\varnothing_t}\ \mathcal L_t = \big\|\, \text{DDIMStep}\big(\bar z_t;\, \tilde\varepsilon_w(\bar z_t, t; \varnothing_t, C)\big) - z_{t-1}^*\,\big\|^2$$

每个子问题只含**一次** UNet 前向的计算图。且注意 $\tilde\varepsilon_w$ 对 $\varepsilon_\theta(z,t,\varnothing)$ 是仿射的、DDIMStep 对 $\tilde\varepsilon$ 是仿射的——非凸性只来自 $\varnothing_t \mapsto \varepsilon_\theta(z,t,\varnothing_t)$ 这一段网络前向，实践上 10 步 Adam 足够。

### 1.2 完美补偿的存在性论证（非严格）

问：是否总存在 $\varnothing_t$ 使 $\mathcal L_t = 0$？

单步要求等价于：存在 $\varnothing_t$ 使

$$\tilde\varepsilon_w(\bar z_t, t; \varnothing_t, C) = \varepsilon^{\text{need}}_t \quad\text{其中 } \varepsilon^{\text{need}}_t \text{ 由 } (\bar z_t \to z^*_{t-1}) \text{ 的 DDIM 单步反解唯一确定}$$

整理（利用 $\tilde\varepsilon_w = (1-w)\varepsilon_\varnothing + w\varepsilon_C$）：

$$\varepsilon_\theta(\bar z_t, t, \varnothing_t) = \frac{w\,\varepsilon_\theta(\bar z_t,t,C) - \varepsilon^{\text{need}}_t}{w-1}$$

即需要 null 分支输出命中一个**指定向量**。$\varepsilon_\theta(z,t,\cdot)$ 作为 text-embedding 的函数值域足够丰富时（77×768 维自由量 vs 4×64×64 目标，过参数化），近似可达。**反解式同时解释了 early-stop 的必要性**：完美命中意味着 null 分支被塞进了大量图像特定信息，$\varnothing_t$ 偏离"中性"越远，编辑时（换 $C$）这套 $\varnothing_t$ 的搭配越失衡——这就是"过优化伤可编辑性"的机制。

**自查**：(a) 从 DDIM 单步式反解出 $\varepsilon^{\text{need}}_t$ 的显式表达式；(b) $w=1$ 时上面的整理式发生什么？由此说明 Null-text 为什么必须 $w>1$ 才有意义。

## §2 NPI 精确性的完整推导

### 2.1 命题

设反演用 $w=1$、条件 $C_s$（源 prompt）得到轨迹 $\{z_t^*\}$。若重建采样使用同样的 DDIM 离散化、同样的时间步、CFG 强度任意 $w$，且**负向 embedding 取 $C_s$**，则重建轨迹逐点满足与反演相同的更新场：

$$\tilde\varepsilon_w(z, t;\ \varnothing{=}C_s,\ C{=}C_s) = \varepsilon_\theta(z,t,C_s) + w\big(\varepsilon_\theta(z,t,C_s) - \varepsilon_\theta(z,t,C_s)\big) = \varepsilon_\theta(z,t,C_s)\quad\forall z,t,w$$

即 guided 场**恒等**退化为 $w=1$ 条件场。于是重建与反演的差异只剩下 Lec 02 的往返不对称项 $e_{\text{disc}}$（反演用 $\varepsilon(z_t,t)$ 近似 $\varepsilon(z_{t+1},t+1)$ 造成的那部分）——**NPI 的"精确"是指精确消除 $e_{\text{CFG}}$，不是精确重建**。论文与 Null-text 的对比表里 NPI 重建略逊于 Null-text，正是因为 Null-text 的优化把 $e_{\text{disc}}$ 也一并吸收了。

### 2.2 与 Null-text 的关系

Null-text 收敛解 $\varnothing_t^* \approx C_s$ 的直观解释：§1.2 的反解式中，若 $e_{\text{disc}}\approx 0$，则 $\varepsilon^{\text{need}}_t \approx \varepsilon_\theta(z_t^*, t, C_s)$（反演时的场），代入得

$$\varepsilon_\theta(\bar z_t, t, \varnothing_t) \approx \frac{w\,\varepsilon_\theta - \varepsilon_\theta}{w-1} = \varepsilon_\theta(\bar z_t, t, C_s)$$

即**最优 null 分支输出 ≈ 源条件分支输出**，取 $\varnothing_t = C_s$ 是它的一个自然原像。NPI 就是把这个观察从"实验发现"上升为"直接设定"。

**自查**：编辑时（条件 $C_{\text{tgt}}$、负向 $C_s$），写出 $\tilde\varepsilon_w$ 并说明其几何意义（提示：沿 $\varepsilon(C_{\text{tgt}})-\varepsilon(C_s)$ 方向外推），对比标准 CFG 的 $\varepsilon(C_{\text{tgt}})-\varepsilon(\varnothing)$ 方向，解释为什么前者对"保持非编辑内容"更友好。

## §3 EDICT 可逆性的代数验证

### 3.1 记号

单步 DDIM 系数：$a_t = \sqrt{\bar\alpha_{t-1}/\bar\alpha_t}$，$b_t = \sqrt{1-\bar\alpha_{t-1}} - a_t\sqrt{1-\bar\alpha_t}$（自查：验证 η=0 DDIM 步恰可写成 $z_{t-1} = a_t z_t + b_t \varepsilon_\theta(z_t,t)$）。

### 3.2 前向（去噪方向）一步

$$\begin{aligned}
x^{\text{inter}} &= a_t\, x_t + b_t\, \varepsilon_\theta(y_t, t) \\
y^{\text{inter}} &= a_t\, y_t + b_t\, \varepsilon_\theta(x^{\text{inter}}, t) \\
x_{t-1} &= p\, x^{\text{inter}} + (1-p)\, y^{\text{inter}} \\
y_{t-1} &= p\, y^{\text{inter}} + (1-p)\, x_{t-1}
\end{aligned}$$

### 3.3 反向（反演方向）：按相反顺序逐行反解

已知 $(x_{t-1}, y_{t-1})$，注意每行等式中"需要过网络的量"在反解时**恰好都是已知的**：

$$\begin{aligned}
y^{\text{inter}} &= \frac{y_{t-1} - (1-p)\, x_{t-1}}{p} \\
x^{\text{inter}} &= \frac{x_{t-1} - (1-p)\, y^{\text{inter}}}{p} \\
y_t &= \frac{y^{\text{inter}} - b_t\, \varepsilon_\theta(x^{\text{inter}}, t)}{a_t} \qquad (x^{\text{inter}} \text{ 已知！}) \\
x_t &= \frac{x_t^{\text{inter}} - b_t\, \varepsilon_\theta(y_t, t)}{a_t} \qquad (y_t \text{ 已知！})
\end{aligned}$$

四行全是已知量的仿射运算——**这就是"严格可逆"的全部内容**，没有任何近似假设。对比朴素反演：那里需要的 $\varepsilon_\theta(z_{t+1})$ 是未知的，只能近似；这里通过"交错更新 + 网络只吃另一条序列"把未知量结构性地消掉了。

### 3.4 稳定性：为什么需要混合步，以及 $p$ 的两难

无混合（$p=1$）时 $x, y$ 两序列只通过 $\varepsilon_\theta$ 弱耦合，数值误差使二者逐步漂移，$\varepsilon_\theta(y)$ 不再是 $\varepsilon_\theta(x)$ 的有效替身。混合步把二者往一起拉，但反解时混合的逆运算含 $1/p$：反演每步将 $(x,y)$ 间的差异放大 $O(1/p)$ 倍。故 $p$ 的选择是"前向漂移 vs 反向放大"的折中，论文默认 $p=0.93$。

**自查**：把 3.2 的混合两行写成 $2\times 2$ 矩阵 $M_p$ 作用于 $(x^{\text{inter}}, y^{\text{inter}})$，求 $M_p^{-1}$ 与其条件数关于 $p$ 的行为，解释上面的两难。

## §4 Direct Inversion 的形式化

双分支编辑（Lec 04 的统一框架）可写为：

$$z^{\text{src}}_{t-1} = \Phi\big(z^{\text{src}}_t\big), \qquad
z^{\text{edit}}_{t-1} = \Psi\big(z^{\text{edit}}_t;\ \mathcal I(z^{\text{src}}_t)\big)$$

$\mathcal I(\cdot)$ 是从源分支抽取的注入信息（attention/feature）。朴素做法中 $z^{\text{src}}_t$ 带着累积误差 $\delta_t = z^{\text{src}}_t - z^*_t$，污染通过 $\mathcal I$ 进入编辑分支。Direct Inversion 的修正：

$$z^{\text{src}}_{t-1} \leftarrow z^*_{t-1} \quad(\text{每步强制回锚})$$

等价视角：把重建误差 $\delta$ **只加回源分支**（"disparity 定向归还"）。此时 $\mathcal I$ 永远从真轨迹上抽取，编辑分支的动力学完全不被重建误差约束——重建与编辑在结构上解耦。

**自查**：(a) 若把回锚改为软约束 $z^{\text{src}}_{t-1} \leftarrow \lambda z^*_{t-1} + (1-\lambda) \Phi(z^{\text{src}}_t)$，$\lambda$ 扫 0→1 时预期编辑结果如何变化？(b) 为什么这一招对"单纯重建一张图"没有意义？

## §5 汇总：四派在 ODE 图像下的统一描述

以 Lec 01 notes §4 的 ODE 语言收束本讲：

| 方法 | ODE 图像下的动作 |
|---|---|
| Null-text | 逐步**修改速度场的可控分量**（null 分支），把 guided 轨迹掰回 pivot 轨迹 |
| NPI | **恒等式消去外推项**，使重建速度场 = 反演速度场 |
| EDICT | 换一个**代数上可逆的离散化格式**（代价：状态空间加倍） |
| Direct Inv | 不动速度场，**编辑时把源状态逐步投影回真轨迹** |

同一个问题的四个正交面。HW1 报告的方法部分请用这张表的语言组织。
