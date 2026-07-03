# Lec 01 Notebook · 手写 DDIM Sampler

> 目标：不调用 `scheduler.step()`，直接按讲义 boxed 公式实现 η=0 DDIM 采样，
> 并与官方 `DDIMScheduler` 逐 step 对拍（max abs diff < 1e-4）。
> 交付：`lec01_ddim_sampler.ipynb`，含对拍结果截图。

## 结构

```
1. Setup: load SD1.5 (fp16), fix seed
2. Encode prompt (with & without CFG)
3. Hand-written DDIM loop        <- 核心，~20 行
4. Diff check vs DDIMScheduler
5. (选做) eta>0 对比、步数 10/20/50 对比
```

## 核心代码骨架

```python
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

NUM_STEPS, CFG = 50, 7.5
pipe.scheduler.set_timesteps(NUM_STEPS)
timesteps = pipe.scheduler.timesteps            # descending, e.g. [981, 961, ...]
abar = pipe.scheduler.alphas_cumprod.to("cuda") # \bar{alpha}, indexed by full t

@torch.no_grad()
def ddim_step(z_t, eps, t_cur, t_next):
    """One deterministic DDIM step: t_cur -> t_next (t_next < t_cur when sampling).
    z_{next} = sqrt(abar_next) * x0_hat + sqrt(1 - abar_next) * eps
    """
    a_cur  = abar[t_cur]
    a_next = abar[t_next] if t_next >= 0 else torch.tensor(1.0, device=z_t.device)
    x0_hat = (z_t - (1 - a_cur).sqrt() * eps) / a_cur.sqrt()
    return a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * eps

@torch.no_grad()
def sample(prompt, seed=42):
    text_emb = encode_prompt(pipe, prompt)      # [uncond; cond], 见 notebook 第 2 节
    z = torch.randn(1, 4, 64, 64, generator=torch.Generator("cuda").manual_seed(seed),
                    device="cuda", dtype=torch.float16)
    z = z * pipe.scheduler.init_noise_sigma     # DDIM: =1, 但养成习惯
    for i, t in enumerate(timesteps):
        t_next = timesteps[i + 1] if i + 1 < len(timesteps) else torch.tensor(-1)
        eps_u, eps_c = pipe.unet(torch.cat([z, z]), t,
                                 encoder_hidden_states=text_emb).sample.chunk(2)
        eps = eps_u + CFG * (eps_c - eps_u)     # CFG extrapolation
        z = ddim_step(z, eps, t, t_next)
    return decode_latent(pipe, z)               # 记得 /0.18215 再 vae.decode
```

## 对拍要求

同一 seed、同一 prompt，分别跑手写循环与 `pipe(...)`（或手写循环中换用 `scheduler.step()`），
逐 step 记录 `(z_ours - z_ref).abs().max()`，画成曲线。全程 < 1e-4 视为通过
（fp16 下允许 1e-3 量级，报告中注明 dtype）。

## 实验清单

- [ ] **TODO-01-1** 完成 `encode_prompt` / `decode_latent`（注意 scaling_factor）
- [ ] **TODO-01-2** 完成手写 DDIM 循环并对拍通过
- [ ] **TODO-01-3** 步数 10 / 20 / 50 / 100 对比同一 seed 的生成结果，观察收敛
- [ ] **TODO-01-4** （选做）实现 η>0，观察同 seed 下多样性
- [ ] **TODO-01-5** 回答：`ddim_step` 里若把 `eps` 误用为纯 `eps_c`（无 CFG），图像发生什么变化？为什么？

## 踩坑记录

- **坑 nb1-1**：`timesteps` 是张量且在 CPU，索引 `abar[t]` 前注意设备与 dtype。
- **坑 nb1-2**：最后一步 `t_next` 越界 → 约定 `t=-1` 表示干净图（$\bar\alpha=1$），如骨架所示。
- **坑 nb1-3**：fp16 下 `a_cur.sqrt()` 精度损失可感知；对拍不过先切 fp32 排除数值问题，再回 fp16。
- **坑 nb1-4**：`encoder_hidden_states` 拼接顺序必须与 `chunk(2)` 解包顺序一致（uncond 在前是 diffusers 惯例），写反 = 负向引导，图会"反着长"。
