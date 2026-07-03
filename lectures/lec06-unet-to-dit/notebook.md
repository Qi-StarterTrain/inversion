# Lec 06 Notebook · MM-DiT 联合 Attention 可视化

> 目标：hook FLUX（或 SD3）的联合 attention，切出四个块并可视化；亲手验证"cross-attn 化为 I→T 块"与"层功能分化不单调"两个论断。
> 交付：`lec06_mmdit_attention.ipynb`，含 I→T 词热力图、层扫描网格、与 Lec 04 SD1.5 结果的对照页。

## 结构

```
1. Setup: FLUX.1-dev（量化加载）或 SD3-medium；utils_dit.py
2. 打印序列布局：确认文本段/图像段边界索引（坑 6-2）
3. Hook 联合 attention：按采样计划缓存指定 块×步 的 attention（坑 6-3）
4. 可视化 A：I→T 块的词热力图（对照 Lec 04 TODO-04-1 同 prompt 的 SD1.5 结果）
5. 可视化 B：跨层扫描——同一词的 I→T 热力图随块深度的变化（验证"不单调"）
6. 可视化 C：跨模态质量分配——每个图像 token 分给文本段 vs 图像段的注意力总量比，按层画曲线
7. （选做）朴素层测绘：跳过第 k 个块生成，网格展示感知变化（Stable Flow §3.1 的最小复现）
```

## 核心代码骨架

```python
# FLUX: transformer blocks expose attention via processors, similar spirit to UNet
# but sequence = [text_tokens(512); image_tokens(4096)] in double-stream blocks.
TXT_LEN = 512                      # FLUX.1; verify by printing shapes! (坑 6-2)

class JointAttnProbe:
    def __init__(self, store, block_idx, plan):
        self.store, self.idx, self.plan = store, block_idx, plan
    def maybe_store(self, probs, t):           # probs: [B*h, L_total, L_total]
        if (self.idx, int(t)) not in self.plan:
            return
        p = probs.detach().float().cpu()
        i2t = p[:, TXT_LEN:, :TXT_LEN]         # image->text block  [B*h, 4096, 512]
        self.store[(self.idx, int(t))] = i2t.mean(0)   # head-average now, save memory

def word_heatmap_flux(store, token_idx, res=64):
    maps = torch.stack(list(store.values()))   # [N, 4096, 512]
    m = maps.mean(0)[:, token_idx]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m.reshape(res, res)                 # 4096 = 64x64 (patchify 2x2 of 128^2? verify per model)
```

> reshape 的 `res` 依赖模型 latent 分辨率与 patch size，先 `assert maps.shape[1] == res*res`，不对就打印实际 token 数反推（不同分辨率/模型不同）。

## 实验清单

- [ ] **TODO-06-1** 打印一个前向的完整序列布局（文本段长度、图像 token 数、双流/单流块分界），写进报告
- [ ] **TODO-06-2** I→T 词热力图：与 Lec 04 的 SD1.5 cross-attn map 同 prompt 对照——"软分割"性质还在吗？更好还是更差？
- [ ] **TODO-06-3** 跨层扫描（至少 8 个块，覆盖双流与单流）：热力图质量随深度的变化是否单调？标出你观察到的"好层"
- [ ] **TODO-06-4** 跨模态质量比曲线：图像 token 的注意力有多少分给了文本段？随层/随步怎么变？由此讨论"单独替换 I→T 块会破坏什么"
- [ ] **TODO-06-5** （选做）跳块测绘：跳过单个块生成同 seed 图像，用 LPIPS 对完整生成排序各块重要性；与 TODO-06-3 的"好层"对比——vital layers 和"I→T 干净的层"是同一批吗？
- [ ] **TODO-06-6** 回答：如果要在 FLUX 上实现 P2P 的 word-swap，你的方案里 softmax 归一化怎么处理？（不要求实现，给出设计并指出风险）

## 踩坑记录

- **坑 nb6-1**：量化模型（NF4/fp8）下 attention probe 拿到的数值分布与 fp16 不同；可视化结论不受影响，但**数值**对比（如质量比曲线）注明精度。
- **坑 nb6-2**：FLUX 部分实现走 fused/flash attention 不暴露概率矩阵；probe 需强制走 eager 路径（性能会掉，实验规模相应缩小）。
- **坑 nb6-3**：head 平均前先确认 head 维排布（`[B*h, L, L]` vs `[B, h, L, L]`），reshape 错了热力图呈规律性条纹——看到条纹先查这里。
- **坑 nb6-4**：采样计划建议 `4 块 × 4 步` 起步（~每张图 16 个矩阵），确认管线无误后再扩大。
