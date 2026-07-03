# 总阅读清单

> 图例：⭐ 必精读（课上讲解 + 课后复推） · ○ 泛读（知道动机与结论） · △ 选读
> 各讲精读笔记以 `lecXX-<paper-short-name>.md` 命名放本目录。
> ⚠️ Lec 06–08 涉及近两年快速演进的工作，定稿各讲时请重新检索补充最新论文。

## 基础（Lec 01–02）

| 标记 | 论文 | 讲次 | 一句话定位 |
|---|---|---|---|
| ⭐ | DDPM (Ho et al., 2020) | 01 | 扩散训练目标的来源 |
| ⭐ | DDIM (Song et al., 2020) | 01/02 | 确定性采样与 inversion 的原点 |
| ○ | Score-Based SDE (Song et al., 2020) | 01 | PF-ODE 视角 |
| ○ | Classifier-Free Guidance (Ho & Salimans, 2022) | 01 | CFG，外推之源 |
| ○ | Latent Diffusion (Rombach et al., 2022) | 01 | VAE latent 空间 |
| △ | Progressive Distillation (Salimans & Ho, 2022) | 01 | v-prediction 出处 |
| ○ | SDEdit (Meng et al., 2021) | 00/02 | 加噪-去噪编辑，inversion 的对照组 |

## 经典反演（Lec 03）

| 标记 | 论文 | 定位 |
|---|---|---|
| ⭐ | Null-text Inversion (Mokady et al., 2022) | 优化派代表，CFG 补偿 |
| ⭐ | PnP Inversion / Direct Inversion (Ju et al., 2023) | 误差搬运派，源/编辑分支解耦 |
| ○ | Negative-Prompt Inversion (Miyake et al., 2023) | 免优化解析近似 |
| ○ | EDICT (Wallace et al., 2022) | 精确可逆，仿射耦合 |
| △ | BDIA (Zhang et al., 2023) | 精确可逆，双向积分 |
| △ | Prompt Tuning Inversion (Dong et al., 2023) | 优化派变体 |

## 编辑工具箱（Lec 04–05）

| 标记 | 论文 | 定位 |
|---|---|---|
| ⭐ | Prompt-to-Prompt (Hertz et al., 2022) | cross-attn 控制 |
| ⭐ | MasaCtrl (Cao et al., 2023) | mutual self-attn，非刚性编辑 |
| ○ | Plug-and-Play (Tumanyan et al., 2022) | feature injection |
| △ | pix2pix-zero (Parmar et al., 2023) | 编辑方向 + cross-attn guidance |
| ⭐ | ControlNet (Zhang et al., 2023) | adapter 结构条件 |
| ○ | T2I-Adapter / IP-Adapter | 轻量条件分支 / 图像 prompt |
| ○ | InstructPix2Pix (Brooks et al., 2022) | instruction tuning 数据范式 |
| △ | Emu Edit (Sheynin et al., 2023) | 多任务 instruction 编辑 |

## 新架构与 Flow（Lec 06–07）

| 标记 | 论文 | 定位 |
|---|---|---|
| ⭐ | DiT (Peebles & Xie, 2022) | Diffusion Transformer 起点 |
| ○ | PixArt-α (Chen et al., 2023) | 高效 DiT 文生图，类内 cross-attn 过渡形态 |
| ⭐ | SD3 (Esser et al., 2024) | MM-DiT 架构（Lec 06）+ rectified flow 训练（Lec 07） |
| ○ | FLUX.1 开源代码与技术资料 | 当前主力开源 DiT/RF 模型；双流/单流块结构 |
| ⭐ | Stable Flow (Avrahami et al., 2024) | vital layers 测绘 + attention 注入 + latent nudging |
| ○ | KV-Edit (Zhu et al., 2025) | 背景 token 的 KV 缓存复用，精确背景保持 |
| △ | FluxSpace (Dalva et al., 2024) | RF transformer 解耦语义编辑 |
| ⭐ | Flow Matching (Lipman et al., 2022) | FM 理论 |
| ⭐ | Rectified Flow (Liu et al., 2022) | 直线化轨迹与 reflow |
| ⭐ | RF-Inversion (Rout et al., ICLR 2025) | 最优控制视角（LQR）的 RF 反演，免优化 |
| ○ | RF-Solver / RF-Edit (Wang et al., ICML 2025) | 精确 ODE 解 + 高阶 Taylor 降误差；V 注入编辑 |
| ○ | FireFlow (Deng et al., 2024) | 一阶成本达到二阶精度的 RF 反演 solver |
| △ | FlowEdit (Kulikov et al., 2024) | inversion-free：源-目标分布间直接构造 ODE 路径 |
| △ | UniEdit-Flow / DiTCtrl 等 (2025) | MM-DiT 编辑与视频延伸 |

## 效率与统一模型（Lec 08–09）

| 标记 | 论文 | 定位 |
|---|---|---|
| ○ | LCM (Luo et al., 2023) / SDXL-Turbo (Sauer et al., 2023) / Lightning | 少步蒸馏三代表 |
| ○ | Consistency Models (Song et al., 2023) | 一致性函数原始定义 |
| △ | TurboEdit 系（2024，同名不止一篇，精读前核对） | 少步专用编辑 |
| △ | invertible consistency distillation 系 / feed-forward inversion 近作（开课前重新检索） | 可逆性内化 / 一次前向反演 |
| △ | pSp / e4e (2021) | GAN inversion encoder 经验，历史对照 |
| ⭐ | FLUX.1 Kontext (Batifol et al., 2025) | in-context 条件化编辑 |
| ○ | OmniGen (Xiao et al., 2024) / OmniGen2 技术报告 (2025) | 统一模型与解耦双通路的修正 |
| ○ | Qwen-Image / Qwen-Image-Edit 技术报告 (2025) | 语义-外观双通路条件 |
| △ | Step1X-Edit / UltraEdit | 编辑数据规模化 |

## 评测（Lec 10）

| 标记 | 论文 | 定位 |
|---|---|---|
| ⭐ | PIE-Bench (Ju et al., 2023) | 编辑评测协议 |
| △ | LPIPS (Zhang et al., 2018) | 感知距离 |
