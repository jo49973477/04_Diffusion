import torch
import matplotlib.pyplot as plt

def load_checkpoint(checkpoint_path, model, optimizer):
    print(f"📂 체크포인트 로딩 중...: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path)
    
    # 모델과 옵티마이저, 스케줄러의 상태(State)를 복구!
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # 훈련했던 에폭과 Loss 정보도 복구
    start_epoch = checkpoint['epoch'] + 1
    loss = checkpoint['loss']
    
    print(f"✅ {start_epoch} 에폭부터 다시 시작합니다!")
    return start_epoch


@torch.no_grad() # 생성할 땐 미분 필요 없음! (메모리 절약)
def sample(model, encoder, img_size, batch_size=16, device="cuda"):
    model.eval() 
    
    x = torch.randn((batch_size, 3, img_size, img_size), device=device)
    
    print(f"🎨 그림 그리기 시작! (Batch size: {batch_size})")

    for i in reversed(range(encoder.timestamps)):
        t = torch.full((batch_size,), i, device=device, dtype=torch.long)
        
        predicted_noise = model(x, t)
        
        alpha = encoder.alphas[i]
        beta = encoder.betas[i]
        sqrt_one_minus_alpha_bar = encoder.sqrt_one_minus_alphas_cumprod[i]
        
        
        noise_correction = (1 - alpha) / sqrt_one_minus_alpha_bar * predicted_noise
        x = (1 / torch.sqrt(alpha)) * (x - noise_correction)
        
        if i > 0:
            noise = torch.randn_like(x)
            sigma = torch.sqrt(beta) 
            x = x + sigma * noise
            
        if i % 100 == 0:
            print(f"⏳ {i}단계 남음...")

    print("✨ 그림 완성!")
    
    return (x.clamp(-1, 1) + 1) / 2

# ------------------------------------------------------------------
# 🖼️ 결과 확인 (Visualization)
# ------------------------------------------------------------------
def show_images(images, title,  rows=2, cols=8):
    fig = plt.figure(figsize=(cols*2, rows*2))
    plt.title(title)
    for i in range(rows * cols):
        if i >= len(images): break
        ax = fig.add_subplot(rows, cols, i+1)
        img = images[i].permute(1, 2, 0).cpu().numpy()
        ax.imshow(img)
        ax.axis('off')
    plt.show()