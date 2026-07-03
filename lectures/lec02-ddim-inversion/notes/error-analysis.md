# Lec 02 推导 Notes · Inversion 误差分析

> 前置：Lec 01 notes §4（DDIM 的 ODE 改写）。沿用记号 $\bar x = x/\sqrt{\bar\alpha}$，$\gamma = \sqrt{(1-\bar\alpha)/\bar\alpha}$。

---

## §1 反演更新式的两种推导

### 1.1 代数推导（对调时间方向）

η=0 采样式对任意相邻 $(s, t)$，$s<t$：

$$z_s = \sqrt{\bar\alpha_s}\,\hat x_0(z_t) + \sqrt{1-\bar\alpha_s}\,\varepsilon_\theta(z_t,t)$$

反演希望从 $z_t$ 得 $z_{t'}$（$t'>t$）。若我们**假装**上式对 $(t, t')$ 成立并用 $\varepsilon_\theta(z_t,t)$：

$$z_{t'} = \sqrt{\bar\alpha_{t'}}\,\hat x_0(z_t) + \sqrt{1-\bar\alpha_{t'}}\,\varepsilon_\theta(z_t,t)$$

严格地说应满足自洽方程 $z_t = \sqrt{\bar\alpha_t}\hat x_0(z_{t'}) + \sqrt{1-\bar\alpha_t}\varepsilon_\theta(z_{t'},t')$（未知量 $z_{t'}$ 在 $\varepsilon_\theta$ 里）。朴素式即以 $\varepsilon_\theta(z_t,t)$ 近似 $\varepsilon_\theta(z_{t'},t')$。

### 1.2 ODE 视角（更本质）

采样是 $\dfrac{d\bar x}{d\gamma} = \varepsilon_\theta$ 沿 $\gamma$ **减小**方向的欧拉法；反演即沿 $\gamma$ **增大**方向的欧拉法：

$$\bar z_{t'} = \bar z_t + (\gamma_{t'}-\gamma_t)\,\varepsilon_\theta(z_t, t)$$

两种推导给出同一公式（自查：代数验证等价）。ODE 视角的收益是可以直接引用数值分析结论。

## §2 离散化误差的定量刻画

欧拉法单步局部截断误差：

$$e_{\text{local}} = \frac{(\Delta\gamma)^2}{2}\,\Big\|\frac{d\varepsilon_\theta}{d\gamma}\Big\| + O(\Delta\gamma^3)$$

全局误差 $O(\Delta\gamma_{\max})$，一阶收敛。两个可操作的推论：

1. **误差热点在低噪声端**：$\hat x_0$ 与 $\varepsilon_\theta$ 在小 $t$ 区域随 $t$ 变化最剧烈（图像细节在此阶段成形），$\|d\varepsilon_\theta/d\gamma\|$ 大。改进方向 A：非均匀步长（低噪声端加密）。
2. **往返不对称**：反演用 $\varepsilon_\theta(z_t,t)$、采样用 $\varepsilon_\theta(z_{t'},t')$，一来一回并不严格互逆（即使无 CFG）。改进方向 B：不动点迭代——反演每步内迭代
   $$z_{t'}^{(k+1)} = \sqrt{\bar\alpha_{t'}}\,\hat x_0\big(z_t;\ \varepsilon_\theta(z_{t'}^{(k)}, t')\big) + \sqrt{1-\bar\alpha_{t'}}\,\varepsilon_\theta(z_{t'}^{(k)}, t')$$
   2–3 次通常即收敛（一类"精确化 DDIM inversion"工作的核心）。改进方向 C：构造代数上严格可逆的更新（EDICT 的耦合仿射变换，Lec 03）。

**自查**：为什么不动点迭代收敛很快？（提示：压缩映射，$\varepsilon_\theta$ 对输入的 Lipschitz 常数在多数区域较小。）

## §3 CFG 偏移的机制分析

设条件场 $\varepsilon_c$、无条件场 $\varepsilon_\varnothing$，guided 场 $\tilde\varepsilon_w = \varepsilon_\varnothing + w(\varepsilon_c-\varepsilon_\varnothing)$。

### 3.1 情形一：反演 $w=1$，重建 $w>1$（常用折中）

反演沿场 $\varepsilon_c$ 得轨迹 $\{z_t\}$ 与终点 $z_T$；重建从 $z_T$ 沿场 $\tilde\varepsilon_w$ 走。两场之差：

$$\tilde\varepsilon_w - \varepsilon_c = (w-1)(\varepsilon_c - \varepsilon_\varnothing)$$

对轨迹分叉做一阶估计（ODE 对速度场扰动的敏感性，Grönwall 型界）：

$$\|\hat z_t - z_t\| \;\lesssim\; (w-1)\int_{\gamma_t}^{\gamma_T} \|\varepsilon_c - \varepsilon_\varnothing\|\, e^{L(\gamma-\gamma_t)}\, d\gamma$$

要点：(a) 偏移量与 $(w-1)$ 成正比；(b) 被指数因子放大——**早期一点点分叉，后期兜不回来**；(c) $\|\varepsilon_c-\varepsilon_\varnothing\|$ 在语义强区域（主体）更大 → 主体漂移往往先于背景漂移。

> Null-text Inversion 的答案（Lec 03 精读）：既然 $\tilde\varepsilon_w$ 里有一个我们可控的自由量 $\varepsilon_\varnothing$（由 null embedding 产生），那就**逐步优化 null embedding**，使 guided 重建轨迹被"掰回"反演轨迹：$\min_{\varnothing_t} \|z_{t-1}^{\text{guided}} - z_{t-1}^{\text{inv}}\|^2$。先记住这个式子，下一讲从它出发。

### 3.2 情形二：反演也用 $w>1$

反演场 $\tilde\varepsilon_w$ 不对应任何真实分布的 PF-ODE；沿它反向积分，$z_T$ 系统性偏离 $\mathcal N(0,I)$。

**体检指标**（notebook 采用）：高维高斯 $z\in\mathbb R^d$ 有 $\|z\|\approx\sqrt d$（集中不等式）。定义 $r = \|z_T\|/\sqrt d$，反演后 $r$ 显著偏离 1（经验上 >1.1 或 <0.9）即轨迹已"出域"，重建大概率出现过饱和/伪影。

**自查**：(a) 推出 $\mathbb E\|z\|^2 = d$ 并说明集中性来源；(b) 为什么 $z_T$ 出域后重建常表现为**过饱和**？（提示：$\|z_T\|$ 偏大 ↔ 有效 CFG 进一步放大。）

## §4 三误差的实验分解协议

给定图像 $I$（配套 notebook 的 E1–E5 即按此协议）：

1. $e_{\text{VAE}}$：直接 $\mathcal D(\mathcal E(I))$ vs $I$；
2. $e_{\text{disc}}$：$w=1$ 反演+重建，扫步数 $N\in\{10,20,50,100,200\}$，误差对 E1 归一化后随 $N$ 的残余部分；
3. $e_{\text{CFG}}$：固定 $N=50$，扫 $w\in\{1,2,3,5,7.5\}$（反演 $w=1$），增量部分归因于 CFG。

报告模板要求画两张图：`error vs N (w=1)` 与 `error vs w (N=50)`，并标出 E1 水平线。

## §5 从误差分解到文献地图（通往 Lec 03）

| 误差项 | 攻击它的方法族 | 代表 |
|---|---|---|
| $e_{\text{disc}}$ | 高阶/隐式/精确可逆 | fixed-point 精确化、EDICT、BDIA |
| $e_{\text{CFG}}$（优化补偿） | 优化可控自由量 | Null-text、Prompt-tuning inversion |
| $e_{\text{CFG}}$（解析近似） | 免优化替代 | Negative-Prompt Inversion |
| 误差整体（绕开） | 误差解耦/搬运 | Direct Inversion / PnP Inversion |

Lec 03 将按此表逐一精读——先有误差分解，后有方法谱系，读文献就不会散。
