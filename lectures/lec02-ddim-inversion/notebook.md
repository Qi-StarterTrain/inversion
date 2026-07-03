# Lec 02 Notebook · Inversion 重建误差实验

> 目标：实现朴素 DDIM inversion，按 notes §4 协议完成 E1–E5 误差分解实验。
> 交付：`lec02_inversion_errors.ipynb` + 两张误差曲线图 + 200 字结论。

## 结构

```
1. Setup: 复用 Lec 01 的 pipe / abar / encode_prompt（建议抽成 utils.py 全课程共用）
2. metrics.py: psnr / lpips，统一 [0,1] 域、统一 resize
3. E1: VAE round-trip baseline
4. ddim_invert(): 升序 timestep 循环
5. E2-E4: (w_inv, w_rec) 组合实验
6. E5: 步数扫描
7. z_T 高斯性体检: r = ||z_T|| / sqrt(d)
```

## 核心代码骨架

```python
@torch.no_grad()
def ddim_invert(z0, text_emb, num_steps=50, cfg=1.0):
    """z0 (clean latent) -> z_T. Ascending timesteps."""
    pipe.scheduler.set_timesteps(num_steps)
    ts = pipe.scheduler.timesteps.flip(0)        # ascending now
    z, traj = z0.clone(), [z0.clone()]
    for i, t in enumerate(ts):
        t_next = ts[i + 1] if i + 1 < len(ts) else t  # 末步处理见坑 nb2-1
        eps = predict_eps(z, t, text_emb, cfg)   # cfg=1 -> pure conditional
        a_cur, a_next = abar[t], abar[t_next]
        x0_hat = (z - (1 - a_cur).sqrt() * eps) / a_cur.sqrt()
        z = a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * eps
        traj.append(z.clone())
    return z, traj   # traj 留给 Lec 03/04 用（source trajectory）
```

## 实验清单

- [ ] **TODO-02-1** E1：对 5 张测试图测 VAE 往返 PSNR/LPIPS，建立下界表
- [ ] **TODO-02-2** E2：`(w_inv=1, w_rec=1, N=50)` 重建，视觉+指标确认"近乎无损"
- [ ] **TODO-02-3** E3/E4：`(1, 7.5)` 与 `(7.5, 7.5)`，保存对比图（原图|E2|E3|E4 四联图）
- [ ] **TODO-02-4** E5：`N ∈ {10,20,50,100,200}` 扫描，画 `PSNR vs N` 并标 E1 水平线
- [ ] **TODO-02-5** 画 `PSNR vs w_rec (w_inv=1, N=50)`，验证误差随 $(w-1)$ 增长
- [ ] **TODO-02-6** 对 E2 与 E4 的 $z_T$ 计算 $r=\|z_T\|/\sqrt d$；对 E4 逐步画 $r_t$ 曲线，找到"出域"发生的时间段
- [ ] **TODO-02-7** （选做）实现 notes §2 的不动点迭代（K=3），对比 E2 的 PSNR 提升
- [ ] **TODO-02-8** 200 字结论：三误差中哪项主导？与 notes 的预测一致吗？

## 预期结果参考

| 实验 | 预期（512², SD1.5, fp32） |
|---|---|
| E1 | PSNR ~26–32（取决于图像内容） |
| E2 (N=50) | 距 E1 差距 < 1–2 dB |
| E3 | 明显掉落，视觉可见漂移 |
| E4 | 通常最差，常见过饱和 |
| E5 | 单调上升，N≈100 后饱和于 E1 附近 |

数值仅为量级参考，偏离不必慌，但**趋势**必须复现；趋势不对先查坑列表。

## 踩坑记录

- **坑 nb2-1**：升序序列的**末步**（$t\approx 981 \to T$）处理：可选择停在最大训练步（本骨架做法）或外推到 $T$；组内统一即可，但报告必须写明，否则 E5 曲线不可比。
- **坑 nb2-2**：`traj` 存 50 步 latent ≈ 50×4×64×64，fp32 下无压力，但 Lec 04 存 attention map 时会爆显存——从现在养成 `detach().cpu()` 的习惯。
- **坑 nb2-3**：E3/E4 的四联图必须同一 `seed`/设置只改变量；对照实验一次只动一个旋钮。
- **坑 nb2-4**：lpips 网络默认输入 [-1,1]，与 psnr 的 [0,1] 域不同——`metrics.py` 里写死转换，别在 notebook 里手工换。
- **坑 nb2-5**：反演时 `predict_eps` 若默认带了 CFG=7.5（复制 Lec 01 代码忘改），E2 直接复现失败。检查默认参数。
