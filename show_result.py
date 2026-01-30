import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
import hydra

from config import MainConfig
from utils import *
from encode import Encoder
from decoder import SimpleUNet

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# setting the configuration parameters
hydra.initialize(version_base=None, config_path="conf")
cfg = hydra.compose(config_name="config")
raw_config = OmegaConf.to_container(cfg, resolve=True)
main_cfg = MainConfig(**raw_config)

# preparing for the dataset
IMG_SIZE = main_cfg.trainer.img_size

# preparing for the encoder and decoder
encoder = Encoder(cfg = main_cfg.encoder).to(device)
decoder = SimpleUNet(cfg = main_cfg.decoder).to(device)

checkpoint = torch.load("checkpoints/model_epoch_19.pt", weights_only=False)
decoder.load_state_dict(checkpoint['model_state_dict'])


images = sample(decoder, encoder, IMG_SIZE, 16, device)
show_images(images, "SEXSEX")