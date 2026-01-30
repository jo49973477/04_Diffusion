import os

import torch
import torch.nn as nn
import torch.optim as optim

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
import hydra

from config import MainConfig
from encode import Encoder
from decoder import SimpleUNet
from utils import load_checkpoint


def train(decoder, encoder, dataloader, cfg, optimizer, device="cuda", start_epoch = 0):

    mse_loss = nn.MSELoss() 

    decoder.to(device)
    decoder.train() 

    print(f"🚀 훈련 시작! (Device: {device})")

    for epoch in range(start_epoch, cfg.epochs):
        epoch_loss = 0.0
        
        for step, (images, _) in enumerate(dataloader):\
        
            x_0 = images.to(device)
            batch_size = x_0.shape[0]

            t = torch.randint(0, encoder.timestamps, (batch_size,), device=device).long()
            
            noise = torch.randn_like(x_0).to(device)
            
            x_t = encoder.q_sample(x_0, t, noise)

            predicted_noise = decoder(x_t, t)

            loss = mse_loss(predicted_noise, noise)
            
            optimizer.zero_grad() # 이전 기울기 초기화
            loss.backward()       # 역전파 (오차의 원인을 찾아서)
            optimizer.step()      # 가중치 수정 (공부!)

            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{cfg.epochs}] Loss: {avg_loss:.6f}")

        save_path = f"checkpoints/model_epoch_{epoch}.pt"
        os.makedirs("checkpoints", exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': decoder.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'config': main_cfg
        }, save_path)

if __name__ == "__main__":
    # setting the configuration parameters
    hydra.initialize(version_base=None, config_path="conf")
    cfg = hydra.compose(config_name="config")
    raw_config = OmegaConf.to_container(cfg, resolve=True)
    main_cfg = MainConfig(**raw_config)

    # initialising the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # preparing for the dataset
    IMG_SIZE = main_cfg.trainer.img_size

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), 
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) 
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform)
    trainloader = DataLoader(trainset, 
                             batch_size=main_cfg.trainer.batch_size, 
                             shuffle=True, 
                             num_workers=2)
    
    
    

    # preparing for the encoder and decoder
    encoder = Encoder(cfg = main_cfg.encoder)
    decoder = SimpleUNet(cfg = main_cfg.decoder)

    optimizer = optim.Adam(decoder.parameters(), lr=main_cfg.trainer.learning_rate)

    start_epoch = 0
    if main_cfg.trainer.checkpoint != "None":
        start_epoch = load_checkpoint(resume_path = main_cfg.trainer.checkpoint, 
                                      model= decoder, 
                                      optimizer = optimizer)
        


    train(decoder, encoder, trainloader, main_cfg.trainer, optimizer, device, start_epoch)
