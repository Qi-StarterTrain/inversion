# CHANGELOG

## v0.1 (2026-07-03)
- 初始化 repo 结构（lectures / homeworks / papers / assets）
- 完成：README、Lec 00（导论）、Lec 01（扩散基础，含推导 notes + notebook）、Lec 02（DDIM inversion 与误差分析，含 notes + notebook）、HW1 规格、总阅读清单
- 占位（🚧）：Lec 03–10 结构化大纲、HW2/HW3 预告

## v0.2 (2026-07-03)
- 完成 Lec 03：经典反演谱系正文（四派：优化/免优化/精确可逆/误差搬运）+ notes/method-derivations.md（Null-text 目标函数分析、NPI 精确性推导、EDICT 可逆性代数验证、Direct Inversion 形式化、四派 ODE 统一视角）
- 完成 Lec 04：注意力与特征编辑正文（UNet 三通道地图、P2P/MasaCtrl/PnP 精读、双分支统一框架、UNet 依赖清单）+ notebook.md（AttnStore 可视化 + 最小 P2P）
- 前 5 讲（Lec 00–04）+ HW1 构成可发布的第一单元

## v0.3 (2026-07-03)
- 完成 Lec 05：Adapter 与 Instruction Tuning（ControlNet zero-conv 精读、IP-Adapter 解耦通道、InstructPix2Pix 数据循环与双 guidance、盲评协议、互补性讨论与 HW3 选题孵化）
- 完成 Lec 06：UNet→DiT（MM-DiT 解剖、Lec 04 依赖清单逐条宣判、Stable Flow / KV-Edit / RF-Edit 三案例精读、新问题清单）+ notebook.md（联合 attention 四块切分可视化、跳块测绘）
- 更新 papers/reading-list.md：Lec 06–07 论文列表经检索核实定稿（Stable Flow、KV-Edit、RF-Inversion、RF-Solver、FireFlow、FlowEdit 等）

## v0.4 (2026-07-03)
- 完成 Lec 07：Flow Matching 与 RF 反演（时间约定统一、CFM 边缘化定理、reflow、三参数化换元词典、误差版图三移动、guidance distillation 开放问题、RF-Solver/FireFlow/RF-Inversion 三案例精读、两代反演同构表）+ notes/flow-derivations.md（CFM 定理完整证明、RF 反演误差定量分析、常数变易+Taylor 推导、LQR 最优控制器推导、Direct Inversion↔RF-Inversion 谱系对照自查）+ notebook.md
- 完成 HW2 定稿：两代反演系统对比协议（总 NFE 对齐、逐步局部误差曲线、guidance 形态对比、编辑连通性检查、三个选做方向其一可直通 HW3）
- Lec 07 案例部分经检索核实（RF-Inversion ICLR 2025 的 LQR 形式、RF-Solver ICML 2025、FireFlow）

## v0.5 (2026-07-03) — 全课程定稿
- 完成 Lec 08：快速反演与少步模型（蒸馏对轨迹的三重改变、快速反演三路线地图、"反演内化为训练目标"趋势判断、Pareto 前沿读图训练；论文列表刻意从简并注明开课前重新检索）
- 完成 Lec 09：统一编辑模型（Kontext in-context / OmniGen2 解耦双通路 / Qwen-Image-Edit 语义-外观双编码三案例；核心命题"功能内化、显式性消灭"逐条对账表；MasaCtrl→KV-Edit→Kontext 三年演化线；统一表示下反演的三个开放问题；辩论协议）
- 完成 Lec 10：评测（指标四维、三条纪律、PIE-Bench 协议、文献陷阱清单）+ 选题工作坊（六方向统一模板：核心问题/两周最小实验/锚点/风险；proposal 模板与两步过滤流程）
- 完成 HW3 定稿（证伪导向评分、W2 转向红线、常见死法清单）
- 更新 reading-list.md Lec 08–09 段（Kontext、OmniGen2、Qwen-Image-Edit 经检索核实）
- 全部 11 讲 + 3 作业定稿；时效性内容（Lec 06–09 论文列表）已标注开课前复检点
