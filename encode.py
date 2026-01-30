import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from config import EncoderConfig


class Encoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.timestamps = cfg.timestamp
        self.beta_start = cfg.beta_start
        self.beta_end = cfg.beta_end

        self.register_buffer('betas', 
                             torch.linspace(cfg.beta_start, cfg.beta_end, cfg.timestamp))
        
        self.register_buffer('alphas', 1. - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, axis=0))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod' , torch.sqrt(1. - self.alphas_cumprod))

    def extract(self, a, t, x_shape):
        batch_size = t.shape[0]
        out = a.gather(-1, t.cpu())

        return out.reshape(batch_size, *((1,) * (len(x_shape)-1))).to(t.device)

    def q_sample(self, x0, t, noise = None):

        if noise is None:
            noise = torch.randn_like(x0)
        
        sqrt_alpha_bar_t = self.extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alpha_bar_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
    
        # 공식 적용!
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise


if __name__ == "__main__":
    plot_steps = [0, 50, 200, 500, 999]


    encoder = Encoder(cfg = EncoderConfig(timestamp=1000, 
                                        beta_start=0.0001,
                                        beta_end=0.02))
    x_0 = torch.zeros(16, 3, 32, 32)

    plt.figure(figsize=(15, 3))
    for i, step in enumerate(plot_steps):
        t = torch.tensor([step]) # 시간을 텐서로 만듦
        
        # 노이즈 섞기!
        x_t = encoder.q_sample(x_0, t)
        
        # 시각화
        ax = plt.subplot(1, len(plot_steps), i + 1)
        # 이미지를 0~1로 클리핑해서 보여줌
        show_img = x_t[0].permute(1, 2, 0).clip(0, 1).numpy()
        plt.imshow(show_img)
        plt.title(f"t = {step}")
        plt.axis("off")

    plt.show()