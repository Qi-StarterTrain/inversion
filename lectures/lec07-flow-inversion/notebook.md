# Lec 07 Notebook · FLUX/SD3 上的 Flow Inversion

> 目标：实现朴素 flow inversion 并重建；对比 Euler / 二阶 solver；观察时移网格与 guidance 值的影响。
> 交付：`lec07_flow_inversion.ipynb`；本 notebook 是 HW2 的热身（管线相同、规模缩小）。

## 结构

```
1. Setup: FLUX.1-dev（量化）或 SD3-medium；utils_dit.py
2. 网格检查：打印 pipeline 的 sigmas（含 shift），确认非均匀（坑 7-2）
3. flow_invert / flow_sample：对称欧拉循环（README §3 骨架）
4. E2'：重建实验（同一 guidance 值往返），对照 Lec 02 E2
5. Solver 对比：Euler vs Heun（自实现）vs（选做）RF-Solver 官方实现
6. guidance 扫描：g ∈ {1, 2, 3.5, 5} 对重建误差的影响（FLUX）
7. x0-preview：用 notes §3 的 hat_x0 = x_s - s*v 做反演过程逐步预览动图
```

## 核心代码骨架

```python
def get_sigmas(pipe, num_steps, resolution):
    """FLUX/SD3 use shifted timesteps; MUST reuse the exact grid for invert & sample."""
    pipe.scheduler.set_timesteps(num_steps)     # shift handled inside per resolution
    return pipe.scheduler.sigmas                # descending 1 -> 0 typically; flip for inversion

@torch.no_grad()
def flow_invert(x0, cond, sigmas_asc, g=3.5):
    x = x0.clone()
    for s_cur, s_next in zip(sigmas_asc[:-1], sigmas_asc[1:]):
        v = velocity(pipe, x, s_cur, cond, guidance=g)   # transformer forward
        x = x + (s_next - s_cur) * v
    return x

@torch.no_grad()
def heun_step(x, s_cur, s_next, cond, g):
    d = s_next - s_cur
    v1 = velocity(pipe, x, s_cur, cond, guidance=g)
    x_pred = x + d * v1
    v2 = velocity(pipe, x_pred, s_next, cond, guidance=g)
    return x + d * 0.5 * (v1 + v2)              # 2nd order, 2x NFE

def x0_preview(x, s, v):
    return x - s * v                             # notes §3; decode for visualization
```

## 实验清单

- [ ] **TODO-07-1** 打印并绘制 sigmas 网格（横轴步序、纵轴 s），标注 shift 参数；改分辨率重画一次，确认 resolution-dependent
- [ ] **TODO-07-2** E2' 重建：N ∈ {8, 16, 28, 50}，PSNR/LPIPS 曲线（对 16 通道 VAE 下界归一化——先测 E1'！），与 Lec 02 E5 的 SD1.5 曲线**画在同一张图**（横轴统一为总 NFE）
- [ ] **TODO-07-3** Euler vs Heun 同总 NFE 对比：Heun@14 步 vs Euler@28 步，谁的重建好？结合 notes §4 解释
- [ ] **TODO-07-4** guidance 扫描（FLUX）：反演/重建同 g，g 对重建误差的影响曲线；再做一组"反演 g=1、重建 g=3.5"的错配实验，观察蒸馏模型下错配的代价
- [ ] **TODO-07-5** 非均匀步长初探：手工构造"两端加密"的 28 步网格（保持总 NFE），与官方网格对比重建——notes §2.2 的预言成立吗？
- [ ] **TODO-07-6** x0-preview 动图：反演过程每 4 步解码一帧，直观感受"图像如何退成噪声"；与 SD1.5 的对应动图并排（素材来自 Lec 02 traj）

## 踩坑记录

- **坑 nb7-1**：`sigmas` 首尾常含 0 或 1 的边界值，反演翻转后注意去重/对齐，否则首步 $\Delta = 0$ 白算一次 NFE。
- **坑 nb7-2**：FLUX 的 latent 打包（pack/unpack 到 token 序列）在 pipeline 内部完成；自写循环时确认 `velocity` 的输入输出是同一表示（packed 或 unpacked），混用则 shape 能对上但结果全错。
- **坑 nb7-3**：E1'（16 通道 VAE 往返）比 SD1.5 好很多，PSNR 上限高；两代对比图必须各自归一化到各自 VAE 下界，直接比裸 PSNR 会系统性高估 FLUX 反演质量。
- **坑 nb7-4**：量化模型下 Heun 的二阶优势可能被量化噪声吃掉；TODO-07-3 若结果反直觉，先用 bf16 小分辨率复核。
