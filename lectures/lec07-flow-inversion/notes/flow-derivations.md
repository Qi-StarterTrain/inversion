# Lec 07 推导 Notes · Flow Matching 与 RF 反演

> 前置：Lec 01 notes §3–4（v-prediction 几何、DDIM 的 ODE 改写）、Lec 02 notes §2–3（误差分析范式）。
> 时间约定：$t{=}0$ 数据、$t{=}1$ 噪声（与 README 一致）。

---

## §1 Flow Matching 核心定理

### 1.1 设定

条件路径：给定端点对 $(x_0, x_1)$，定义 $x_t = \psi_t(x_0, x_1) = (1-t)x_0 + tx_1$，条件速度 $u_t(x \mid x_0, x_1) = x_1 - x_0$（沿该直线处处相同）。

边缘路径：$p_t(x) = \mathbb E_{x_0, x_1}\big[\delta(x - \psi_t(x_0,x_1))\big]$。边缘速度场定义为满足连续性方程 $\partial_t p_t + \nabla\cdot(p_t v^*) = 0$ 的场，可写成条件期望：

$$v^*(x, t) = \mathbb E\big[\, x_1 - x_0 \mid x_t = x \,\big]$$

（自查：验证该定义满足连续性方程——对 $p_t$ 求 $\partial_t$，交换期望与散度。）

### 1.2 定理：CFM 与 FM 目标梯度相同

$$\mathcal L_{\text{FM}} = \mathbb E_{t, x\sim p_t}\|v_\theta(x,t) - v^*(x,t)\|^2, \qquad
\mathcal L_{\text{CFM}} = \mathbb E_{t, x_0, x_1}\|v_\theta(x_t,t) - (x_1 - x_0)\|^2$$

**证明**（标准的"回归到条件期望"论证）：展开两者的平方项，

$$\mathcal L_{\text{CFM}} = \mathbb E\|v_\theta\|^2 - 2\,\mathbb E\langle v_\theta(x_t,t),\ x_1{-}x_0\rangle + \text{const}$$

对交叉项用全期望律（先对 $x_t{=}x$ 取条件）：

$$\mathbb E\langle v_\theta(x_t,t), x_1{-}x_0\rangle = \mathbb E_{t,x\sim p_t}\big\langle v_\theta(x,t),\ \mathbb E[x_1{-}x_0 \mid x_t{=}x]\big\rangle = \mathbb E\langle v_\theta, v^*\rangle$$

与 $\mathcal L_{\text{FM}}$ 的展开逐项相同（仅差与 $\theta$ 无关的常数），故 $\nabla_\theta \mathcal L_{\text{CFM}} = \nabla_\theta \mathcal L_{\text{FM}}$。∎

**这一页就是 FM 的全部**：不可回归的边缘场，被"回归可采样的条件目标"平替。与 DDPM 的对应：DDPM 也在回归条件量（给定 $x_0$ 的噪声 $\varepsilon$），最优解同样是条件期望 $\mathbb E[\varepsilon \mid x_t]$——两个框架的"训练魔法"是同一个。

**自查**：(a) 补全交叉项推导中省略的一步；(b) 为什么最优 $v^*$ 是"穿过 $x$ 的所有直线的平均方向"？由此解释边缘轨迹为何弯曲。

## §2 Rectified Flow 与 reflow

### 2.1 边缘轨迹为什么弯

两条条件直线在中途相交时，边缘场在交点取平均方向——ODE 解不能交叉（唯一性），于是边缘轨迹绕行，形成弯曲。**弯曲度 ∝ 配对的"交叉程度"**。

### 2.2 reflow

用训好的模型生成配对：$x_1 \sim \mathcal N(0,I)$，$x_0^{\text{gen}} = \text{ODE}(x_1)$，以 $(x_0^{\text{gen}}, x_1)$ 重训。关键性质（Liu et al. 定理）：ODE 解轨迹互不交叉 ⟹ 新配对的直线交叉减少 ⟹ 轨迹更直；且 reflow 保持边缘分布不变。迭代趋向"直线传输"（与最优传输的联系：reflow 不减传输代价）。

**对反演的直接推论**：轨迹直 ⟹ $\partial v/\partial t$ 沿轨迹小 ⟹ 欧拉大步长可行、朴素反演误差小。**但**实际模型只做有限次 reflow（SD3/FLUX 是 1-rectified + 时移调度），轨迹**两端弯、中段直**（数据端与噪声端速度方向变化快）——非均匀步长（两端加密）是免费的改进空间（HW2 实验之一）。

## §3 三种参数化的换元词典（Lec 01 桥梁正式接通）

设 DDPM 侧 $x_t^{\text{DDPM}} = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$，RF 侧 $x_s^{\text{RF}} = (1-s)x_0 + s\,x_1$（$x_1 \leftrightarrow \varepsilon$）。两者相差一个**时间重参数 + 逐时刻缩放**：

$$s(t) = \frac{\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t} + \sqrt{1-\bar\alpha_t}}, \qquad
x^{\text{RF}}_{s(t)} = \frac{x^{\text{DDPM}}_t}{\sqrt{\bar\alpha_t} + \sqrt{1-\bar\alpha_t}}$$

（自查：代入验证。）在此对应下：

| 已知 | 换算 |
|---|---|
| $\varepsilon_\theta$（DDPM）$\to$ RF 速度 | $v = \dfrac{\varepsilon - x_0}{1}$ 其中 $x_0$ 由 $\hat x_0$ 公式给出；即 $v$ 是 $(\hat x_0 \to \varepsilon)$ 方向 |
| RF 速度 $\to$ $\hat x_0$ / $\hat\varepsilon$ | $\hat x_0 = x_s - s\,v_\theta(x_s,s)$，$\hat x_1 = x_s + (1-s)\,v_\theta(x_s,s)$ |
| $v$-prediction（角度参数化） | Lec 01 notes §3 的三角形式，是另一种时间重参数下的同一对象 |

**要点**：$\hat x_0 = x_s - s\,v$ 这行在实现里无处不在（预览、local blend、误差监控都靠它），HW2 直接用。

## §4 朴素 RF 反演的误差分析（Lec 02 范式重演）

反演欧拉步 $x_{s+\Delta} = x_s + \Delta\, v_\theta(x_s, s)$ 的局部截断误差：

$$e_{\text{local}} = \frac{\Delta^2}{2}\,\Big\|\frac{dv_\theta}{ds}\Big\|_{\text{沿轨迹}} + O(\Delta^3), \qquad \frac{dv_\theta}{ds} = \partial_s v_\theta + (\nabla_x v_\theta)\, v_\theta$$

与 DDIM 版（Lec 02 notes §2）逐项对照：

- 结构相同：一阶方法、误差由"速度场沿轨迹的变化率"驱动、往返不对称同样存在（反演用 $v(x_s,s)$ 近似区间真值）；
- 数值不同：$\Delta$ 大 ~2×（28 步 vs 50 步）使 $\Delta^2$ 项 ×4，但 $\|dv/ds\|$ 因轨迹直化而小；净效应依赖模型与图像内容，**必须实测**（HW2 主实验）；
- 分布不同：$\|dv/ds\|$ 集中在 $s\to 0$（数据端，细节成形）与 $s\to 1$ 附近，中段平坦——支持两端加密的步长调度。

guidance 的两种形态：
- **SD3（显式 CFG）**：$\tilde v_w = v_\varnothing + w(v_c - v_\varnothing)$，Lec 02 notes §3 的 Grönwall 分析逐字成立（把 $\varepsilon$ 换成 $v$），Null-text 式补偿**原则上可以移植**（练习：写出 SD3 版 null-optimization 目标）；
- **FLUX.1-dev（蒸馏）**：$v_\theta(x, s, c, g)$，$g$ 是标量输入。没有双分支 ⟹ 没有外推误差，但也没有可优化的 $\varnothing$。反演-重建用同一 $g$ 即自洽；误差主要回到纯数值项——**这解释了为什么 FLUX 时代 solver 类工作（RF-Solver/FireFlow）成为主流，而优化类沉寂**：不是优化派输了，是载体没了。

**自查**：(a) 从 $\tilde v_w$ 出发写出 SD3 上 pivot + null-optimization 的完整目标函数；(b) FLUX 上如果把 $g$ 升级为逐步可优化标量 $g_s$，自由度够补偿重建误差吗？维度上差多少？（这道自查就是 README §4 开放问题的定量入口。）

## §5 RF-Solver：常数变易 + Taylor

把速度分解 $v_\theta(x, s) $ 视为非线性项，对 ODE 用常数变易法写出区间 $[s, s+\Delta]$ 的**精确解**：

$$x_{s+\Delta} = x_s + \int_s^{s+\Delta} v_\theta\big(x_\tau, \tau\big)\, d\tau$$

（RF 无线性漂移项，"精确解"即速度的路径积分。）对被积函数在 $\tau = s$ 处 Taylor 展开：

$$\int_s^{s+\Delta} v_\theta\, d\tau = \Delta\, v_\theta(x_s, s) + \frac{\Delta^2}{2}\, \frac{dv_\theta}{ds}\Big|_{s} + O(\Delta^3)$$

一阶截断即欧拉；RF-Solver 保留二阶项，$\frac{dv_\theta}{ds}$ 用有限差分估计——需在区间内**额外评估一次**速度（2× NFE/步），单步误差 $O(\Delta^3)$、全局 $O(\Delta^2)$。

**与 Heun 的关系**（自查）：Heun（改进欧拉）同为二阶、同为 2× NFE；写出两者的差异（展开点与差分格式），并思考为什么在 RF 上实测表现可能不同（提示：$v_\theta$ 的平滑性各向异性）。

## §6 FireFlow：评估点复用

关键观察：二阶格式需要的"区间中点速度"，与**上一步**已经算过的评估点在网格上重合/接近——缓存复用即可，每步只需 1 次新评估，摊销 NFE ≈ 1×，精度保持二阶。

形式化（简化版）：设步 $k$ 结束时缓存了 $v^{\text{mid}}_{k}$；步 $k{+}1$ 用 $\{v(x_k, s_k),\ v^{\text{mid}}_k\}$ 组合出二阶更新并产生新的 $v^{\text{mid}}_{k+1}$。**代价**：首步无缓存需冷启动；缓存复用引入跨步误差耦合（一步的误差通过缓存传给下一步），稳定性分析比单步法微妙——"free lunch"不是完全免费，但实测在反演任务上性价比极高。

## §7 RF-Inversion：LQR 与受控场

### 7.1 问题设定

给定目标 $y$（反演时为噪声端样本，编辑重建时为原图 latent $y_0$），求控制 $u_s$ 最小化

$$\min_{u}\ \int \|u_s\|^2\, ds + \lambda\, \|x_{\text{end}} - y\|^2$$

线性动力学 + 二次代价 = LQR，闭式最优控制器（$\lambda\to\infty$ 极限）：

$$u^*(x, s \mid y) = \frac{y - x}{1 - s}$$

——"以恰好在 $s{=}1$ 到达 $y$ 的匀速直线开过去"。（自查：从 LQR 的 Riccati 方程或直接变分推出该式；注意它正是 §1 条件速度场在"终点给定"下的形式——控制论与 FM 的条件场在此汇合。）

### 7.2 受控场与插值

实际使用的场是模型场与控制器的插值：

$$\hat v(x, s) = v_\theta(x, s) + \gamma\,\big(u^*(x, s \mid y) - v_\theta(x, s)\big)$$

- $\gamma = 0$：纯模型场（自由生成/朴素反演）；$\gamma = 1$：纯直线开往 $y$（无视模型分布）；
- 论文证明该受控场等价于一条 **rectified SDE**——在"贴目标"与"贴模型分布"两个随机过程之间插值，为 $\gamma$ 的取值提供了分布层面的解释（而不只是启发式加权）；
- 编辑管线：反演阶段以噪声为目标施控得到 $x_1$；重建/编辑阶段以原图 $y_0$ 为目标、在**部分时间段**施加强度 $\eta$ 的控制（起止步数是第二组旋钮）——早停控制即"前段贴原图定结构、后段放开听新 prompt"。

### 7.3 与 Direct Inversion 的谱系对照（自查）

把 Direct Inversion 的"每步回锚 $z^*_t$"写成本节形式：它等价于什么样的 $\gamma$ 调度（提示：离散时间、分支选择性的 $\gamma \in \{0, 1\}$）？由此说明两者是同一哲学（误差管理而非误差消灭）在离散/连续、单分支/双分支上的不同实现。

## §8 汇总：两代 inversion 的同构表

| 问题 | SD 时代答案 | RF 时代答案 |
|---|---|---|
| 把轨迹积分准 | 不动点迭代 / EDICT | RF-Solver / FireFlow / 多步法 |
| 优化自由量补偿 | Null-text / prompt-tuning | **空缺**（SD3 可移植；FLUX 载体消失 → 开放问题） |
| 免优化解析替代 | NPI | （guidance 同值自洽在蒸馏模型上天然成立） |
| 误差管理而非消灭 | Direct Inversion 回锚 | RF-Inversion 受控场 |
| 取消反演 | （SDEdit 的粗糙版） | FlowEdit 源-目标直连 |

**用法**：读任何新的 RF 反演论文，先把它放进这张表的某个格子（或宣称新格子），再判断增量。空缺格 = 选题。
