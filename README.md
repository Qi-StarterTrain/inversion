# 扩散模型反演与图像编辑 Tutorial

**Diffusion Inversion & Image Editing: From DDIM to Flow Matching**

面向已有深度学习基础、初步接触过扩散模型的研究生。课程以 **inversion（反演）** 为主线，贯穿三条脉络：

- **理论线**：ε-prediction → DDIM 确定性采样 → ODE 视角 → Flow Matching / Rectified Flow
- **架构线**：UNet + Cross-Attention → SDXL 双编码器 → DiT token 化 → 统一编辑模型
- **任务线**：重建（reconstruction）→ 保真编辑（faithful editing）→ 结构化可控编辑

**课程目标**：完成课程后，你应当能够

1. 独立完整推导 DDIM inversion 与 Flow inversion；
2. 读懂并复现主流 training-free 编辑论文（P2P / Null-text / MasaCtrl / PnP 等）；
3. 识别 DiT / Flow 时代 inversion 与编辑的开放问题，形成自己的选题（一页 research proposal）。

---

## 课程路线图

| 讲次 | 主题 | 数学强度 | 实践 | 状态 |
|---|---|---|---|---|
| [Lec 00](lectures/lec00-overview/) | 导论与全景图 | ☆ | 环境搭建 | ✅ |
| [Lec 01](lectures/lec01-diffusion-basics/) | 扩散模型基础速通（inversion 视角） | ★★★ | 手写 DDIM sampler | ✅ |
| [Lec 02](lectures/lec02-ddim-inversion/) | DDIM Inversion 与误差分析 | ★★★ | 重建误差曲线实验 | ✅ |
| [Lec 03](lectures/lec03-classic-inversion/) | 经典反演方法谱系（SD 时代） | ★★ | → HW1 | ✅ |
| [Lec 04](lectures/lec04-attention-feature-editing/) | 注意力与特征编辑（UNet 工具箱） | ★★ | attention map 可视化 | ✅ |
| [Lec 05](lectures/lec05-adapter-instruction/) | Adapter 与 Instruction Tuning | ★ | 保真度盲评 | ✅ |
| [Lec 06](lectures/lec06-unet-to-dit/) | 架构代际变化 I：UNet → DiT | ★★ | DiT attention 可视化 | ✅ |
| [Lec 07](lectures/lec07-flow-inversion/) | 架构代际变化 II：Flow Matching 反演 | ★★★ | → HW2 | ✅ |
| [Lec 08](lectures/lec08-fast-inversion/) | 快速反演与少步模型 | ★★ | 速度-保真散点图 | ✅ |
| [Lec 09](lectures/lec09-unified-editing/) | 统一编辑模型与 inversion 的未来 | ★ | 研讨辩论 | ✅ |
| [Lec 10](lectures/lec10-evaluation-topics/) | 评测方法与前沿选题工作坊 | ★ | → HW3 / proposal | ✅ |

## 作业

| 作业 | 内容 | 对应讲次 | 交付物 |
|---|---|---|---|
| [HW1](homeworks/hw1-inversion-zoo/) | 三种经典 inversion 复现与对比 | Lec 03 后 | notebook + 对比报告 |
| [HW2](homeworks/hw2-flow-inversion/) | FLUX/SD3 上的 flow inversion | Lec 07 后 | notebook + 误差分析 |
| [HW3](homeworks/hw3-mini-project/) | 前沿方向 mini-project | Lec 10 后 | 代码 repo + 4 页技术报告 + 组会报告 |

## Repo 结构

```
inversion-tutorial/
├── README.md                  # 本文件
├── lectures/                  # 每讲一个目录
│   └── lecXX-*/
│       ├── README.md          # 讲义正文（本课程主体内容）
│       ├── notes/             # 数学推导 notes（数学重讲才有）
│       └── notebook.md        # 教学 notebook 大纲（实现要点 + 踩坑）
├── homeworks/                 # 作业规格
├── papers/                    # 论文精读笔记与总阅读清单
│   └── reading-list.md
└── assets/                    # 图片（自行截图贴入）
```

## 环境说明

```bash
# Python >= 3.10, CUDA GPU with >= 16GB VRAM (SD1.5 experiments)
# FLUX/SD3 experiments (Lec 06-08) need >= 24GB or quantization
pip install torch torchvision diffusers transformers accelerate
pip install lpips scikit-image matplotlib
```

> ⚠️ **踩坑 #0**：`diffusers` 的 scheduler / attention processor 接口在大版本间变化很大，
> 直接影响本课程所有 hook 类实验。请全组统一版本并写入 `requirements.txt`
> （lock 具体版本号），不要各自 `pip install -U`。

## 使用建议

- **自学**：按讲次顺序阅读 `README.md`，数学重讲（Lec 01/02/07）先读讲义再读 `notes/`，推导务必手推一遍。
- **组内教学**：每讲 1.5–2h；讲义正文为主，推导 notes 留作课后作业核对；notebook 大纲用于课上 live coding。
- **公式渲染**：GitHub 原生支持 `$...$` / `$$...$$`，本地阅读建议 VS Code + Markdown Preview Enhanced。

## 约定

- 中文讲解 + 英文代码/注释；
- 每讲末尾统一有【本讲小结】【核心论文】【延伸阅读】【踩坑记录】四节；
- 发现讲义错误请提 Issue 或 PR，修订记入 `CHANGELOG.md`。
