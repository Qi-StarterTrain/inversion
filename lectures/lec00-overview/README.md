# Lec 00 · 导论与全景图

> **学习目标**
> 1. 明确 image editing 任务定义与三大范式（training-free / training-based / 统一模型）；
> 2. 建立五类编辑方法的全景认知，理解各自的质量-保真-可控-速度权衡；
> 3. 理解为什么本课程以 inversion 为主线；
> 4. 完成环境搭建与 repo 初始化。

---

## 1. 什么是 Image Editing？

给定一张**真实图像** $I$ 和一个**编辑意图** $c$（文本指令 / 草图 / mask / 参考图 / 布局……），生成编辑后的图像 $I'$，要求：

1. **编辑符合度（edit fidelity）**：$I'$ 满足编辑意图 $c$；
2. **保真度（faithfulness / identity preservation）**：$I'$ 中未被编辑的内容——背景、纹理、光照、主体身份——尽可能与 $I$ 保持一致。

这两个目标天然存在张力：改得越"狠"，越难保住原图；保得越死，编辑越不明显。**几乎所有编辑方法都是在这条 trade-off 曲线上找位置**，这也是后面所有评测（Lec 10）的基本框架。

一个关键区分：

- **生成（generation）**：从噪声出发，$z_T \sim \mathcal{N}(0, I) \to x_0$，模型的"舒适区"；
- **编辑（editing）**：从**真实图像**出发。真实图像并不天然位于模型的生成轨迹上——**如何让真实图像进入生成模型的世界，正是 inversion 要解决的问题**。

## 2. 编辑方法五大家族

| 方法家族 | 核心思想 | 编辑质量 | 保真度 | 可控性 | 速度 | 当前热度 |
|---|---|---|---|---|---|---|
| **Latent Inversion** | 真实图→latent→编辑→解码 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐ | ★★☆☆☆ |
| **Attention Manipulation** | 替换/操纵 attention map | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ★★☆☆☆ |
| **Feature Injection** | 注入源图中间特征 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ★★★★☆ |
| **Adapter**（ControlNet/IP-Adapter） | 训练轻量条件分支 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ★★★★★ |
| **Instruction-tuned** | 端到端指令编辑 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ★★★★★ |

三点重要认知：

**（1）SOTA 编辑系统通常是组合式的**：`inversion + feature injection + attention control (+ adapter)`。五个家族不是互斥的竞争者，而是可组装的模块。

**（2）"热度低" ≠ "做完了"**。inversion 热度下降的三个真实原因（Lec 02/03 详细展开）：
- 速度慢（Null-text 每图需数百步优化）；
- **模型代际变化**：SD1.5 → SDXL → DiT（FLUX/SD3）→ Flow Matching，旧方法大面积失效——这恰恰是新的研究机会（Lec 06/07）；
- instruction tuning 对工业界太方便。

**（3）高保真编辑的底座仍然是 inversion**。instruction 模型一次 forward 很方便，但在背景保持、identity 保持上仍明显落后于 inversion 路线——"换件衣服，脸和背景一个像素都别动"这种需求，目前仍是 inversion 系的主场。

## 3. 为什么以 inversion 为主线？

```
                  ┌─ Lec 01-03: DDPM/DDIM 理论 → 经典反演谱系   （理论线起点）
真实图像进入      │
生成模型的入口 ───┼─ Lec 04-05: 编辑工具箱（attention/feature/adapter）
= inversion       │
                  ├─ Lec 06-07: DiT + Flow 时代反演如何重建     （架构线转折）
                  │
                  └─ Lec 08-10: 效率 / 统一模型 / 选题          （通向研究前沿）
```

inversion 是一条能把"扩散模型基础 → 编辑方法 → 新一代架构"全部串起来的主线：
理解了 inversion 的误差来源，就理解了 DDIM 与 CFG 的本质；理解了 inversion 在 DiT/Flow 上为什么失效，就理解了新一代模型的结构差异；而 inversion + 结构化控制（sketch/SVG/layout）、inversion + concept blending，正是当前组合创新的活跃地带。

## 4. 术语速查表

| 术语 | 含义 | 首次出现 |
|---|---|---|
| latent / $z$ | VAE 压缩后的隐空间表示 | Lec 01 |
| DDIM inversion | 沿确定性采样轨迹反向积分，图 → 噪声 | Lec 02 |
| reconstruction | inversion 得到的 latent 重新采样回图像 | Lec 02 |
| CFG (classifier-free guidance) | 条件/无条件预测的线性外推 | Lec 01 |
| PF-ODE | probability flow ODE，扩散采样的确定性 ODE 形式 | Lec 01 |
| hook | 在网络前向中拦截/替换中间量的机制 | Lec 04 |
| DiT | Diffusion Transformer，无 UNet 的 backbone | Lec 06 |
| Flow Matching / RF | 学习速度场 $v(x,t)$，采样 = 解 ODE | Lec 07 |

## 5. 课前准备（第一次课后完成）

- [ ] **TODO-00-1** 按根目录 README 配置环境，跑通 `diffusers` 的 SD1.5 text-to-image 官方示例；
- [ ] **TODO-00-2** fork 课程 repo，按 lab 模板补齐 `project.yaml` / `TODO.md` / `CHANGELOG.md`；
- [ ] **TODO-00-3** 预读：DDIM 论文 Sec. 4（不要求看懂推导，带着"为什么 η=0 就能确定性采样"的问题来上 Lec 01）；
- [ ] **TODO-00-4** 自选 3 张你自己拍的真实照片（含 1 张人像），作为贯穿全课程的测试图。**全课程用同一组图**，方便纵向对比各讲方法。

## 6. 本讲小结

- 编辑 = 编辑符合度 × 保真度的 trade-off；
- 五大方法家族可组合，SOTA 多为混合方案；
- inversion 是真实图像进入生成模型的入口，也是高保真编辑的底座；
- 热度下降源于模型代际变化，而非问题解决——这正是研究机会。

## 核心论文（本讲仅需知道存在，暂不精读）

1. Meng et al., *SDEdit* — 最朴素的"加噪再去噪"编辑，可视为 inversion 的前身
2. Hertz et al., *Prompt-to-Prompt* — attention manipulation 代表
3. Brooks et al., *InstructPix2Pix* — instruction-tuned 代表
4. Zhang et al., *ControlNet* — adapter 代表

## 踩坑记录

- **坑 0-1**：`diffusers` 版本不锁定 → 后续所有 hook 实验接口对不上。第一次课就 lock 版本。
- **坑 0-2**：测试图分辨率五花八门 → 统一 resize/crop 到 512×512（SD1.5）；保留原图，Lec 06 起 DiT 实验会用 1024。
- **坑 0-3**：人像测试图注意肖像权，用自己或同意公开的照片，后续报告/论文可直接使用。
