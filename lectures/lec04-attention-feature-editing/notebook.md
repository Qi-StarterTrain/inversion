# Lec 04 Notebook · Attention Map 可视化 + 最小 P2P

> 目标：徒手写 attention processor，可视化 cross/self attention；在此基础上实现最小可用的 P2P word-swap。
> 交付：`lec04_attention_vis.ipynb`，含三张图：词-空间热力图网格、层×步网格、P2P 编辑四联图。

## 结构

```
1. Setup: 复用 utils.py（pipe / encode_prompt / ddim 循环）
2. AttnStore: 自定义 attention processor，缓存 cross-attn 概率矩阵
3. 可视化 A：给定 prompt 中每个词的空间热力图（16×16 层，按步平均）
4. 可视化 B：固定一个词，画 层(8/16/32/64) × 步(t=800/600/400/200) 网格
5. 最小 P2P：word-swap（cat -> dog），带/不带 map 替换的对照
6. （选做）self-attn PCA 可视化：观察"结构对应"
```

## 核心代码骨架

```python
class AttnStore:
    """Minimal attention processor that stores cross-attn probs."""
    def __init__(self, store, name):
        self.store, self.name = store, name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, **kwargs):
        is_cross = encoder_hidden_states is not None
        q = attn.to_q(hidden_states)
        ctx = encoder_hidden_states if is_cross else hidden_states
        k, v = attn.to_k(ctx), attn.to_v(ctx)
        q, k, v = map(attn.head_to_batch_dim, (q, k, v))
        probs = attn.get_attention_scores(q, k, attention_mask)  # [B*h, HW, L or HW]
        if is_cross and probs.shape[1] == 256:                   # 16x16 layers only
            self.store.append((self.name, probs.detach().cpu())) # 坑 4-2
        out = attn.batch_to_head_dim(torch.bmm(probs, v))
        return attn.to_out[1](attn.to_out[0](out))

def install(pipe, store):
    procs = {}
    for name in pipe.unet.attn_processors:
        procs[name] = AttnStore(store, name) if "attn2" in name else AttnProcessor()
    pipe.unet.set_attn_processor(procs)   # attn2 = cross, attn1 = self (SD1.5 惯例)

def word_heatmap(store, token_idx, res=16):
    maps = torch.stack([p for _, p in store])          # [N, B*h, 256, 77]
    m = maps.mean(dim=(0, 1))[:, token_idx]            # 头平均+层步平均, 坑 4-3
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m.reshape(res, res)
```

最小 P2P（word-swap）要点：双分支 batch 拼接（坑 4-6）；processor 中把编辑样本的 cross-attn probs 在 $t<\tau$ 时替换为源样本的（同一 batch 内切片替换即可）；对照组 = 同 seed 不替换。

## 实验清单

- [ ] **TODO-04-1** 生成图上跑 AttnStore，画 "a cat sitting on a wooden bench" 每个实义词的热力图；确认"cross-attn map ≈ 软分割"
- [ ] **TODO-04-2** 层×步网格：验证讲义三个经验规律（16×16 最干净；早期定布局）
- [ ] **TODO-04-3** 最小 P2P：cat→dog word swap，扫 $\tau \in \{0.2, 0.4, 0.6, 0.8\}T$，观察形状保持 vs 编辑自由
- [ ] **TODO-04-4** 真实图：接 Lec 02 的 inversion（w=1）+ 本节 P2P，直观感受"重建误差如何限制编辑上限"（与 Lec 03 Direct Inversion 回锚做 before/after）
- [ ] **TODO-04-5** （选做）self-attn 前 3 主成分伪彩色图，观察结构分组
- [ ] **TODO-04-6** 回答：为什么 TODO-04-3 中 cat→bicycle 需要比 cat→dog 更小的 τ？用"布局锁定"语言解释

## 踩坑记录

- **坑 nb4-1**：`probs.shape[1]` 判层分辨率的写法依赖 512² 输入（256=16×16）；换分辨率记得同步改。
- **坑 nb4-2**：`get_attention_scores` 在新版 diffusers 中可能走 fused 路径不返回显式概率矩阵；课程锁定版本可用，若升级需自己 `softmax(q@k.T/sqrt(d))`。
- **坑 nb4-3**：token_idx 用 `tokenizer.encode` 手动数位置，注意 BOS 占第 0 位、多 token 词（坑 4-4）。
- **坑 nb4-4**：P2P 替换发生在 processor 内部，异常时 hook 未清理会污染后续 cell——每个实验前 `set_attn_processor(AttnProcessor())` 复位。
