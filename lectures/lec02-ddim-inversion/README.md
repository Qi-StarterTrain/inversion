# Lec 02 · DDIM Inversion——反演的起点与误差分析

> **学习目标**
> 1. 从 ODE 视角独立推导 DDIM inversion，明确其中的近似假设；
> 2. 定量分解重建误差三来源：离散化误差、CFG 轨迹偏移、VAE 往返损失；
> 3. 亲手复现"CFG=1 重建完美，CFG=7.5 重建崩坏"的核心实验；
> 4. 理解"inversion 质量"与"编辑能力"的区别与联系。

> 完整推导见 [notes/error-analysis.md](notes/error-analysis.md)，实验见 [notebook.md](notebook.md)。

---

## 1. 问题定义

给定真实图像 $I$，求噪声 latent $z_T$，使得**从 $z_T$ 出发按同样的采样器与条件采样，能（近似）回到 $I$**：

$$z_0 = \mathcal E(I) \xrightarrow{\ \text{inversion}\ } z_T \xrightarrow{\ \text{DDIM sampling}\ } \hat z_0 \approx z_0$$

为什么要它？拿到 $z_T$（以及沿途轨迹 $\{z_t\}$），真实图像就"住进"了生成模型的世界：改 prompt、动 attention、注入特征（Lec 03/04 的一切）都有了立足点。**重建质量是编辑保真度的上界**——重建都回不去，编辑更谈不上保住背景和 identity。

## 2. 朴素 DDIM Inversion 推导

Lec 01 已知 η=0 DDIM 是 ODE $\dfrac{d\bar x}{d\gamma} = \varepsilon_\theta$ 的欧拉离散化。ODE 反向积分即反演——离散形式上，把采样更新式

$$z_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0(z_t) + \sqrt{1-\bar\alpha_{t-1}}\,\varepsilon_\theta(z_t, t)$$

中的 $(t-1, t)$ 对调方向，得到反演更新：

$$\boxed{\ z_{t+1} = \sqrt{\bar\alpha_{t+1}}\ \frac{z_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta(z_t, t)}{\sqrt{\bar\alpha_t}} + \sqrt{1-\bar\alpha_{t+1}}\ \varepsilon_\theta(z_t, t)\ }$$

**注意藏在里面的近似**：严格反演 $t\to t+1$ 应使用 $\varepsilon_\theta(z_{t+1}, t+1)$（隐式方程，未知量在等式两边），朴素做法用 $\varepsilon_\theta(z_t, t)$ 替代——即假设**相邻两步的噪声预测近似相等**（局部线性化 / 一阶显式化）。这是离散化误差的根源：

- 步数越多（$\Delta\gamma$ 越小），假设越成立；
- 在 $\varepsilon_\theta$ 变化剧烈的时间段（低噪声端，小 $t$），误差越大；
- 更高阶/隐式的解法（fixed-point iteration、EDICT 的精确可逆构造等）都是围绕这个近似做文章——Lec 03 的谱系由此展开。

```python
@torch.no_grad()
def ddim_invert_step(z_t, eps, t_cur, t_next):
    """t_next > t_cur (going towards noise). Same formula as sampling,
    just with increasing timesteps. eps = eps_theta(z_t, t_cur)  <- the approximation."""
    a_cur, a_next = abar[t_cur], abar[t_next]
    x0_hat = (z_t - (1 - a_cur).sqrt() * eps) / a_cur.sqrt()
    return a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * eps
```

对比 Lec 01 的 `ddim_step`：**同一个公式，时间方向相反**。代码层面反演 = 把 timestep 序列升序跑一遍。

## 3. 误差三来源 ⭐

$$\underbrace{\|I - \mathcal D(\hat z_0)\|}_{\text{总重建误差}} \;\lesssim\; \underbrace{e_{\text{VAE}}}_{\text{往返下界}} + \underbrace{e_{\text{disc}}(N)}_{\text{离散化}} + \underbrace{e_{\text{CFG}}(w)}_{\text{轨迹偏移}}$$

### 3.1 VAE 往返损失 $e_{\text{VAE}}$

$\mathcal D(\mathcal E(I)) \ne I$。**与扩散完全无关的下界**，实验中必须先单独测量（否则会把 VAE 的锅算到 inversion 头上）。典型受害者：小字、密集纹理、人脸细节。

### 3.2 离散化误差 $e_{\text{disc}}$

即 §2 的近似。特性：随步数 $N$ 增大而减小（欧拉法一阶收敛）；集中在低噪声端。CFG=1 时，50 步反演 + 50 步重建通常已能做到视觉上近乎无损——**朴素 inversion 在无 guidance 时是够用的**。

### 3.3 CFG 轨迹偏移 $e_{\text{CFG}}$（真正的杀手）

编辑必须用 $w>1$ 才有足够的文本控制力，但（Lec 01 §5）$w>1$ 的 $\tilde\varepsilon$ 是外推方向：

- **反演时**若用 $w>1$：外推场本身放大误差且不稳定，每一步的偏移被后续步骤放大（误差累积），$z_T$ 偏离高斯分布（数值上表现为 norm 异常、重建出现过饱和/伪影）；
- **常用折中**：反演用 $w=1$（干净轨迹），重建/编辑用 $w=7.5$——但这样**前向和后向走的是两个不同的速度场**，轨迹从第一步就开始分叉，背景漂移、identity 丢失随之而来。

一句话总结本讲的核心矛盾：

> **编辑需要 CFG，CFG 破坏 inversion。**

Lec 03 的整个经典方法谱系（Null-text、NPI、EDICT、Direct Inversion…），都是对这个矛盾的不同回答。

## 4. 实验：亲眼看见崩坏

实验设计（详见 notebook）：对同一张真实照片——

| 实验 | 反演 $w$ | 重建 $w$ | 预期现象 |
|---|---|---|---|
| E1 | — | — | 仅 VAE 往返：测量下界 $e_{\text{VAE}}$ |
| E2 | 1 | 1 | 近乎完美重建（离散化误差为主） |
| E3 | 1 | 7.5 | 明显漂移：结构还在，细节/色彩/背景跑偏 |
| E4 | 7.5 | 7.5 | 通常更糟：伪影、过饱和 |
| E5 | E2 设置，步数 10/20/50/100 | 同左 | PSNR 随 $N$ 单调上升并饱和于 E1 水平 |

指标：PSNR、LPIPS（对 E1 归一化后再比较）。同时记录 $\|z_T\|/\sqrt{\dim}$ 偏离 1 的程度，作为"轨迹是否还像高斯"的体检指标。

## 5. Prompt 怎么选？

反演需要一个描述**原图**的 prompt（源 prompt）：

- 源 prompt 应如实描述原图内容——它定义了反演轨迹所处的条件流形；空 prompt 也可行（等价于无条件反演），但后续基于文本的编辑会缺少"锚点"；
- **常见错误**：直接拿编辑 prompt（目标描述）做反演——轨迹从一开始就在错误的条件下，重建必然偏移；
- 实践中源 prompt 可用 captioning 模型自动生成（BLIP 等），Lec 03 的 P2P 类编辑对源 prompt 与目标 prompt 的**词级对齐**还有额外要求（届时展开）。

## 6. 重建好 = 编辑好吗？

不等价，但强相关：

- 重建质量是保真编辑的**必要条件**（上界）；
- 但"重建完美"可能意味着轨迹被锚得太死，编辑时改不动（over-fitting to source）——Lec 03 会看到 Null-text 优化步数过多时正是这种表现；
- 因此评测永远要同时报**重建指标**与**编辑指标**（编辑符合度 + 未编辑区保真），只报单边都是耍流氓（Lec 10 展开）。

## 7. 本讲小结

- DDIM inversion = 同一更新公式反向跑，隐含 $\varepsilon_\theta(z_t,t)\approx\varepsilon_\theta(z_{t+1},t+1)$ 的一阶近似；
- 误差三分解：VAE 下界 + 离散化 + CFG 偏移；前两者可控，**CFG 是主要矛盾**；
- "编辑需要 CFG，CFG 破坏 inversion"——记住这句话，它组织了下一讲全部文献；
- 源 prompt 描述原图，不是编辑目标。

## 核心论文

1. Song et al., *DDIM* — §4.3（inversion 的原始提法）
2. Mokady et al., 2022. *Null-text Inversion* — §3 的误差分析部分本讲先读（方法部分 Lec 03 精读）
3. Dhariwal & Nichol, 2021. *Diffusion Models Beat GANs*（guidance 对分布的影响，选读）

## 延伸阅读

- SDEdit（加噪-去噪的对照组：为什么它保真差但从不"崩"？用三误差框架分析）
- 关于 inversion 中 $z_T$ 高斯性检验的讨论（notebook TODO-02-6）

## 踩坑记录

- **坑 2-1**：反演循环的 timestep 要**升序**，且 `set_timesteps` 后的子序列首尾（$t\approx 0$ 与 $t\approx T$）边界处理最易错——建议打印每步 `(t_cur, t_next, abar[t_cur])` 肉眼检查单调性。
- **坑 2-2**：E1（VAE 往返）忘了做 → 把 VAE 的锅算给 inversion，得出"inversion 很差"的错误结论。
- **坑 2-3**：fp16 反演误差显著大于 fp32；论文级对比实验统一 fp32（或至少 VAE 用 fp32）。
- **坑 2-4**：PSNR/LPIPS 计算前的图像域（[0,1] vs [-1,1]）、resize 插值方式不统一 → 指标不可比。写一个全课程共用的 `metrics.py`。
- **坑 2-5**：测试图若本身接近训练分布（如 SD 生成图），重建会"虚高"；务必用真实照片（Lec 00 的 TODO-00-4 就是为此）。
