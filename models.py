"""Model definitions and batch transforms, CPU by default and optional CUDA."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from data import SEED, SIZE, NAMES

BATCH, EPOCHS = 128, 12
DEVICE = 'cuda' if torch.cuda.is_available() and os.getenv('SCENE_BASE_GPU') == '1' else 'cpu'
MEAN = torch.tensor([.485,.456,.406])
STD = torch.tensor([.229,.224,.225])

def setup():
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if DEVICE == 'cuda':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

def batch(x, indices, augment=False):
    a = x[indices].float().div_(255)
    if augment:
        flip = torch.rand(len(a)) < .5
        a[flip] = a[flip].flip(2)
    return a.sub_(MEAN).div_(STD).permute(0,3,1,2).to(DEVICE)

def compact():
    layers, prev = [], 3
    for i, width in enumerate([16,32,64,96,128]):
        layers.extend([nn.Conv2d(prev,width,3,stride=2 if i==0 else 1,padding=1,bias=False),
                       nn.BatchNorm2d(width),nn.ReLU()])
        if i < 4:
            layers.append(nn.MaxPool2d(2))
        prev = width
    layers.extend([nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(128,6)])
    return nn.Sequential(*layers).to(memory_format=torch.channels_last)

class TinyViT(nn.Module):
    """Use a separate random draw for each encoder layer and mean pooling."""
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3,64,16,stride=16)
        self.pos = nn.Parameter(.02*torch.randn(1,(SIZE//16)**2,64))
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(64,4,128,.1,'gelu',batch_first=True,norm_first=True)
            for _ in range(3)])
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64,len(NAMES))

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1,2)
        return self.head(self.norm(self.blocks(tokens + self.pos)).mean(1))

def backbone(pretrained):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = resnet18(weights=weights)
    net.fc = nn.Identity()
    return net.requires_grad_(False).eval().to(memory_format=torch.channels_last)

@torch.no_grad()
def extract(name, x, ix):
    if name == 'rgb':
        return (x[ix].numpy().reshape(len(ix),4,SIZE//4,4,SIZE//4,3)
                .mean(axis=(2,4)).reshape(len(ix),48)/255)
    setup()
    net = backbone(name == 'transfer').to(DEVICE)
    return np.concatenate([net(batch(x,b)).cpu().numpy() for b in ix.split(BATCH)]).astype('float64')