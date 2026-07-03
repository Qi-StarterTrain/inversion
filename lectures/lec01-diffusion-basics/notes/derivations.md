# Lec 01 推导 Notes

> 使用方式：先合上本文件，按 README 的骨架自己推；卡住再对照。每节末尾有【自查问题】。

记号约定：$\alpha_t = 1-\beta_t$，$\bar\alpha_t = \prod_{s=1}^t \alpha_s$，所有高斯为各向同性。

---

## §1 前向闭式解 $q(x_t|x_0)$

由 $x_t = \sqrt{\alpha_t}\, x_{t-1} + \sqrt{1-\alpha_t}\,\varepsilon_{t-1}$ 逐层展开两步：

$$x_t = \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \sqrt{\alpha_t(1-\alpha_{t-1})}\,\varepsilon_{t-2} + \sqrt{1-\alpha_t}\,\varepsilon_{t-1}$$

后两项是独立零均值高斯之和，方差相加：

$$\alpha_t(1-\alpha_{t-1}) + (1-\alpha_t) = 1 - \alpha_t\alpha_{t-1}$$

即两步合并为 $\sqrt{1-\alpha_t\alpha_{t-1}}\,\bar\varepsilon$。归纳到 $t$ 步：

$$\boxed{\ x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\quad \varepsilon\sim\mathcal N(0,I)\ }$$

**自查**：(a) 为什么两个高斯能合并？用了独立性的哪一步？(b) 若 $\beta_t$ 全为常数 $\beta$，$\bar\alpha_t$ 是什么形式？$t$ 多大时 SNR < 0.01？

## §2 反向真后验与 ELBO

### 2.1 真后验 $q(x_{t-1}|x_t,x_0)$

由贝叶斯公式：

$$q(x_{t-1}|x_t,x_0) \propto q(x_t|x_{t-1})\, q(x_{t-1}|x_0)$$

两个因子都是高斯，对指数部分关于 $x_{t-1}$ 配方（straightforward 但务必亲手配一次）：

$$q(x_{t-1}|x_t,x_0) = \mathcal N\big(\tilde\mu_t,\ \tilde\beta_t I\big),\qquad
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$$

$$\tilde\mu_t(x_t, x_0) = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\, x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\, x_t$$

用 §1 把 $x_0$ 换成 $\dfrac{x_t-\sqrt{1-\bar\alpha_t}\,\varepsilon}{\sqrt{\bar\alpha_t}}$，整理得：

$$\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon\Big)$$

——均值就是"从 $x_t$ 里按比例扣掉噪声"。这解释了为什么网络预测 $\varepsilon$ 就够了。

### 2.2 ELBO 骨架（只列关键步骤）

$$-\log p_\theta(x_0) \le \mathbb E_q\Big[\underbrace{D_{KL}(q(x_T|x_0)\,\|\,p(x_T))}_{L_T,\ \text{无参数}} + \sum_{t=2}^{T}\underbrace{D_{KL}\big(q(x_{t-1}|x_t,x_0)\,\|\,p_\theta(x_{t-1}|x_t)\big)}_{L_{t-1}} \underbrace{-\log p_\theta(x_0|x_1)}_{L_0}\Big]$$

$L_{t-1}$ 是两个同方差高斯的 KL → 均值的加权 MSE。把 $\tilde\mu_t$ 与 $\mu_\theta$ 都写成 $\varepsilon$ 形式，权重项丢掉（Ho et al. 的经验选择），即得：

$$\mathcal L_{\text{simple}} = \mathbb E\big[\|\varepsilon - \varepsilon_\theta(x_t,t)\|^2\big]$$

**自查**：(a) 丢掉权重相当于对不同 $t$ 重新加权，偏向哪个噪声区间？(b) $L_T$ 为什么可以忽略？

## §3 三种参数化换算

定义 $v \equiv \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1-\bar\alpha_t}\, x_0$。与 $x_t = \sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ 联立（把 $(x_t, v)$ 看作 $(x_0,\varepsilon)$ 的旋转）：

$$\varepsilon = \sqrt{1-\bar\alpha_t}\, x_t + \sqrt{\bar\alpha_t}\, v
\qquad
x_0 = \sqrt{\bar\alpha_t}\, x_t - \sqrt{1-\bar\alpha_t}\, v$$

几何解释：令 $\sqrt{\bar\alpha_t}=\cos\phi_t$，$\sqrt{1-\bar\alpha_t}=\sin\phi_t$，则 $x_t = \cos\phi\, x_0 + \sin\phi\,\varepsilon$，而 $v = \partial x_t/\partial\phi$ —— **$v$ 就是轨迹对"角度时间"的速度**。这正是它通向 flow matching 的原因（Lec 07 回收）。

**自查**：验证上面两个反解式（代回定义即可）。

## §4 DDIM 与 PF-ODE

### 4.1 DDIM 一般式的来源（思路）

DDIM 不从马尔可夫链出发，而是直接指定一族联合分布 $q_\sigma(x_{1:T}|x_0)$，要求边缘 $q_\sigma(x_t|x_0)$ 与 DDPM 相同（因此复用已训练的 $\varepsilon_\theta$）。其反向条件分布为：

$$q_\sigma(x_{t-1}|x_t,x_0)=\mathcal N\Big(\sqrt{\bar\alpha_{t-1}}\,x_0+\sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\cdot\frac{x_t-\sqrt{\bar\alpha_t}x_0}{\sqrt{1-\bar\alpha_t}},\ \sigma_t^2 I\Big)$$

（验证方式：对 $x_{t-1}$ 求边缘，检查确为 $\mathcal N(\sqrt{\bar\alpha_{t-1}}x_0,(1-\bar\alpha_{t-1})I)$——建议作为练习完成。）

采样时以 $\hat x_0$ 替代 $x_0$，即得 README 的三项式；$\sigma_t=0$ 时：

$$x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\varepsilon_\theta(x_t,t)$$

### 4.2 改写成 ODE 离散化形式 ⭐

除以 $\sqrt{\bar\alpha_{t-1}}$，令 $\bar x_t \equiv x_t/\sqrt{\bar\alpha_t}$（缩放坐标），$\gamma_t \equiv \sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$（噪声-信号比的平方根）：

$$\bar x_{t-1} - \bar x_t = (\gamma_{t-1} - \gamma_t)\,\varepsilon_\theta(x_t, t)$$

这就是欧拉法：**在坐标 $\bar x$、时间变量 $\gamma$ 下，DDIM 是 ODE**

$$\frac{d\bar x}{d\gamma} = \varepsilon_\theta\big(x(\gamma), \gamma\big)$$

**的一阶离散化**。三个直接推论：

1. **可逆性**：ODE 轨迹时间可逆 → 反向积分即 inversion（Lec 02 的全部依据）；
2. **误差结构**：DDIM inversion 的误差 = 欧拉法离散误差，步长（$\Delta\gamma$）越大误差越大，且 $\varepsilon_\theta$ 随 $t$ 变化越剧烈误差越大；
3. **统一视角**：flow matching 直接学 $dx/dt = v(x,t)$——与此处形式一致，只是坐标/时间参数化和训练方式不同（Lec 07）。

> 与 score-based 视角的联系：$\varepsilon_\theta(x_t,t) \approx -\sqrt{1-\bar\alpha_t}\,\nabla_{x_t}\log p_t(x_t)$，代入上式可整理为 Song et al. 的 probability flow ODE。选读，思路见原论文 §4。

**自查**：(a) 从 σ=0 的 DDIM 式出发，亲手完成到 $d\bar x/d\gamma$ 的改写；(b) 50 步采样中，$\gamma$ 在哪个时间段变化最剧烈？这对反演误差分布意味着什么（Lec 02 实验将验证）？

## §5 CFG 的几何图像

$$\tilde\varepsilon = \varepsilon_\varnothing + w(\varepsilon_c - \varepsilon_\varnothing) = (1-w)\,\varepsilon_\varnothing + w\,\varepsilon_c$$

$w>1$ 时是**外推点**，落在两个合法预测张成的线段之外。在 §4.2 的 ODE 图像里：CFG 采样走的是**人为拉扯过的速度场** $\tilde\varepsilon \ne \varepsilon$ 的轨迹。它生成质量更高，但该速度场不再对应任何真实数据分布的 PF-ODE——为 Lec 02 的"CFG 破坏 inversion"埋下全部伏笔。

**自查**：若 inversion 用 $w=1$、重建采样用 $w=7.5$，轨迹会发生什么？先猜，Lec 02 实验验证。
