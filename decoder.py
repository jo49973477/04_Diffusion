import torch
import torch.nn as nn
import math
from config import DecoderConfig

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        """
        dim: 임베딩 차원 (예: 32, 128, 256 ...)
        보통 U-Net의 채널 수와 맞춰줌.
        """
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        Input t: [Batch_Size] (예: [0, 50, 1000]) - 정수 텐서
        Output: [Batch_Size, dim] - 실수 벡터
        """
        device = t.device
        half_dim = self.dim // 2
        
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        
        return embeddings
    
class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.up = up 
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        
        if up:
            # 이미지를 2배로 키움 (Transposed Conv)
            self.conv1 = nn.Conv2d(2 * in_ch, out_ch, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            # 이미지를 반으로 줄임 (Conv stride=2)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
            
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, t):

        h = self.conv1(x)
        h = self.relu(self.bn1(h))
        
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        
        h = self.conv2(h)
        h = self.relu(self.bn2(h))
        
        return self.transform(h)


# 🏰 2. 메인 U-Net (지휘 본부)
class SimpleUNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        image_channels = cfg.image_channels
        down_channels = cfg.down_channels
        up_channels = cfg.up_channels
        out_dim = cfg.out_dim
        time_emb_dim = cfg.time_emb_dim

        # 시간 임베딩 (아까 만든 거!)
        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # 초기 Conv (이미지 -> 64)
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        # 📉 Down Path (내려가기)
        self.downs = nn.ModuleList([
            Block(down_channels[i], down_channels[i+1], time_emb_dim) \
            for i in range(len(down_channels)-1)
        ])
        
        # 📈 Up Path (올라가기)
        self.ups = nn.ModuleList([
            Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True) \
            for i in range(len(up_channels)-1)
        ])
        
        # 최종 출력 (채널 -> 3)
        self.output = nn.Conv2d(up_channels[-1], out_dim, 1)

    def forward(self, x, t):

        t = self.time_mlp(t)
        x = self.conv0(x)
        
        # 3. Down (내려가면서 Skip Connection 저장)
        residual_inputs = [] # 텔레포트 시킬 정보들 저장소
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)
            
        # 4. Up (올라가면서 저장된 정보 붙이기)
        for up in self.ups:
            residual_x = residual_inputs.pop()
            x = torch.cat((x, residual_x), dim=1) 
            x = up(x, t)
            
        # 5. 최종 출력 (예측된 노이즈)
        return self.output(x)