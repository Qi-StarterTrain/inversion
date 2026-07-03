# Lec 01 · 扩散模型基础速通（inversion 视角）

> **学习目标**
> 1. 写出 DDPM 前向/反向过程，理解 $\varepsilon$ / $x_0$ / $v$ 三种参数化的等价关系；
> 2. **完整推导 DDIM 更新式，理解 η=0 时为什么是确定性的**（全课最重要的一页推导）；
> 3. 理解 CFG 的外推本质，并预判它将如何破坏 inversion（Lec 02 伏笔）；
> 4. 理解 latent diffusion 中 VAE latent 空间的性质。

> 本讲只在正文给出推导骨架，完整逐步推导见 [notes/derivations.md](notes/derivations.md)，**要求课后手推一遍**。

---

## 1. 前向过程：加噪

DDPM 定义马尔可夫加噪链，$\beta_t \in (0,1)$ 为噪声调度：

$$q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\ \sqrt{1-\beta_t}\, x_{t-1},\ \beta_t I\big)$$

记 $\alpha_t = 1-\beta_t$，$\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$，反复代入可得**闭式解**（推导见 notes §1）：

$$q(x_t \mid x_0) = \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\, x_0,\ (1-\bar\alpha_t) I\big)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \varepsilon,\ \ \varepsilon\sim\mathcal N(0,I)$$

**信噪比视角**：$\mathrm{SNR}(t) = \bar\alpha_t / (1-\bar\alpha_t)$ 单调递减；$t\to T$ 时 $x_T$ 接近纯噪声。扩散模型的一切都可以看作"在不同 SNR 水平上做去噪"。

> **inversion 视角**：闭式加噪 $x_0 \to x_t$ 是"往轨迹上扔"最粗暴的方式（SDEdit 就这么干），但随机的 $\varepsilon$ 意味着信息丢失、无法精确回来。我们后面要的是**确定性的、可逆的** $x_0 \leftrightarrow x_T$ 映射。

## 2. 反向过程与训练目标

反向真后验在给定 $x_0$ 时是高斯（notes §2 有完整推导）：

$$q(x_{t-1}\mid x_t, x_0) = \mathcal N\big(x_{t-1};\ \tilde\mu_t(x_t,x_0),\ \tilde\beta_t I\big)$$

模型学习 $p_\theta(x_{t-1}\mid x_t)$ 去逼近它。对 ELBO 做变分推导并化简（notes §2），最终训练目标惊人地简单：

$$\mathcal L_{\text{simple}} = \mathbb E_{x_0,\varepsilon,t}\big[\|\varepsilon - \varepsilon_\theta(x_t, t)\|^2\big]$$

即：**网络只做一件事——从 $x_t$ 里预测混进去的噪声。**

### 三种等价参数化

由 $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\varepsilon$，知道其中任意一个未知量即可解出另一个：

| 参数化 | 网络预测 | 换算关系 |
|---|---|---|
| $\varepsilon$-prediction | $\varepsilon_\theta$ | $\hat x_0 = \dfrac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta}{\sqrt{\bar\alpha_t}}$ |
| $x_0$-prediction | $\hat x_{0,\theta}$ | $\hat\varepsilon = \dfrac{x_t - \sqrt{\bar\alpha_t}\,\hat x_0}{\sqrt{1-\bar\alpha_t}}$ |
| $v$-prediction | $v_\theta$ | $v \equiv \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1-\bar\alpha_t}\,x_0$，反解见 notes §3 |

三者数学等价、数值行为不同。**必须掌握换算**：读代码时 `scheduler.config.prediction_type` 决定一切，抄公式前先看清模型是哪种参数化（踩坑 1-2）。$v$-prediction 还是通向 Lec 07 flow matching（预测速度场）的概念桥梁。

## 3. DDIM：本课程的基石 ⭐

DDPM 采样每步都注入新随机噪声——轨迹不可复现，谈不上"反演"。DDIM 的贡献：构造一族**非马尔可夫**前向过程，它们与 DDPM 有相同的边缘分布 $q(x_t|x_0)$（所以**不需要重新训练**），但采样式中随机性可调：

$$x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,
\underbrace{\frac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}}_{\hat x_0\ (\text{predicted } x_0)}
+ \underbrace{\sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\;\varepsilon_\theta(x_t,t)}_{\text{direction pointing to } x_t}
+ \underbrace{\sigma_t\, \varepsilon}_{\text{random noise}}$$

- $\sigma_t$ 取 DDPM 对应值 → 退化为 DDPM 采样；
- **$\sigma_t = 0$（η=0）→ 随机项消失，给定 $x_T$ 和条件，整条轨迹唯一确定。**

η=0 的 DDIM 更新式（**背下来，Lec 02 直接用**）：

$$\boxed{\ x_{t-1} = \sqrt{\bar\alpha_{t-1}}\ \hat x_0(x_t) + \sqrt{1-\bar\alpha_{t-1}}\ \varepsilon_\theta(x_t, t)\ }$$

**几何直觉**：每一步 = 先用当前噪声预测"跳到"估计的 $\hat x_0$，再沿预测噪声方向"回退"到 $t-1$ 时刻应有的噪声水平。整个采样是在 $(\hat x_0, \varepsilon)$ 坐标系里滑动混合比例。

### ODE 视角（Lec 02/07 的理论地基）

把 η=0 的 DDIM 看作对某个常微分方程的离散化：连续极限下，采样轨迹服从 **probability flow ODE (PF-ODE)**——一个与扩散 SDE 拥有相同边缘分布的确定性 ODE（形式与推导思路见 notes §4）。于是：

- **采样** = 从 $x_T$ 沿 ODE 积分到 $x_0$；
- **反演** = 沿同一条 ODE **反向积分**，$x_0 \to x_T$；
- DDIM inversion 的一切误差，本质都是 **ODE 数值积分误差**（Lec 02）；
- Flow Matching 直接学 ODE 的速度场（Lec 07）——到那时你会发现整个故事是同一个。

## 4. Classifier-Free Guidance（CFG）

条件生成质量不够时，训练时随机丢弃条件（学到 $\varepsilon_\theta(x_t, \varnothing)$），推理时做**线性外推**：

$$\tilde\varepsilon = \varepsilon_\theta(x_t, \varnothing) + w\big(\varepsilon_\theta(x_t, c) - \varepsilon_\theta(x_t, \varnothing)\big)$$

$w=1$ 为纯条件预测；常用 $w=7.5$（SD1.5）。

> **⚠️ 伏笔（Lec 02 的主角）**：$w>1$ 时 $\tilde\varepsilon$ 是**外推**出来的方向，不再是任何合法的噪声预测。用 $\tilde\varepsilon$ 做 inversion，前向（反演）与后向（采样）用到的方向场不一致，轨迹会系统性偏移——这正是朴素 DDIM inversion 在真实场景下崩坏的第一原因，也是 Null-text Inversion 全部动机所在。

## 5. Latent Diffusion：VAE 隐空间

SD 系列不在像素上扩散，而在 VAE latent 上：

```
Image 512×512×3 --VAE Encoder--> z 4×64×64 --diffusion--> ... --VAE Decoder--> Image
```

对编辑重要的三个性质：

1. **压缩有损**：$\mathcal D(\mathcal E(I)) \neq I$。VAE 往返本身就有误差（细小文字、人脸细节、高频纹理），这是 inversion 重建误差的**下界**——与扩散过程无关，再完美的 inversion 也救不回来（Lec 02 实验会单独测量这一项）；
2. **连续、平滑**：latent 小扰动 → 图像语义小变化，这是"在 latent 上编辑"可行的前提；
3. **空间对应性**：4×64×64 的 latent 与图像空间大致空间对齐（每个 latent 像素 ≈ 8×8 图像 patch），所以 latent 上的 mask/局部替换是有意义的。

## 6. 本讲小结

- 前向闭式加噪 $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\varepsilon$；训练 = 预测噪声；
- $\varepsilon$ / $x_0$ / $v$ 三种参数化等价可换算，读代码先查 `prediction_type`；
- **DDIM η=0 给出确定性采样，本质是 PF-ODE 的离散化——这是"反演"在数学上成立的根基**；
- CFG 是外推，$w>1$ 将破坏 inversion 的一致性（下讲主角）；
- VAE 往返误差是重建质量的下界。

## 实践：手写 20 行 DDIM sampler

见 [notebook.md](notebook.md)。要求不调用 `scheduler.step()`，直接按 boxed 公式实现，与 `DDIMScheduler` 输出逐 step 对拍（误差 < 1e-4）。

## 核心论文

1. Ho et al., 2020. *Denoising Diffusion Probabilistic Models* (DDPM) — §2, §3
2. Song et al., 2020. *Denoising Diffusion Implicit Models* (DDIM) — §4 精读
3. Song et al., 2020. *Score-Based Generative Modeling through SDEs* — §4 (PF-ODE)，选读
4. Ho & Salimans, 2022. *Classifier-Free Diffusion Guidance*
5. Rombach et al., 2022. *High-Resolution Image Synthesis with Latent Diffusion Models*

## 延伸阅读

- Lilian Weng, *What are Diffusion Models?*（博客，最好的入门推导参照）
- Salimans & Ho, 2022. *Progressive Distillation*（$v$-prediction 出处）

## 踩坑记录

- **坑 1-1**：diffusers 的 `timesteps` 是**降序**（如 `[981, 961, ..., 1]`）；自己写循环时 "下一步" 到底是 $t-\Delta$ 还是数组的下一个元素，反演时方向极易写反。建议变量命名用 `t_cur, t_next` 并注释清楚物理方向。
- **坑 1-2**：SD2.x / 部分模型是 $v$-prediction，SD1.5 是 $\varepsilon$-prediction。公式抄对了、模型参数化不对 → 生成一团灰雾。先查 `pipe.scheduler.config.prediction_type`。
- **坑 1-3**：`alphas_cumprod` 即 $\bar\alpha_t$（不是 $\alpha_t$）；`set_timesteps(50)` 后注意子序列索引与全表索引的区别。
- **坑 1-4**：VAE encode 记得乘 `vae.config.scaling_factor`（SD1.5 为 0.18215），decode 前除回去。忘乘 → latent 幅值不对，全流程玄学崩坏。
