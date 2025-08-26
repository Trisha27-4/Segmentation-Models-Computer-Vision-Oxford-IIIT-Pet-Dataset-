import numpy as np
import pandas as pd
import torch as pt
from PIL import Image, ImageEnhance
import os
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss
from torch.optim import Adam
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
# from imutils import paths
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn as nn
import torch

INPUT_IMAGE_HEIGHT,  INPUT_IMAGE_WIDTH = 64, 64


import torch as pt
import torch.nn.functional as F
from torchvision.transforms import CenterCrop

class Block(pt.nn.Module):
    def __init__(self, inChannels, outChannels):
        super().__init__()
        self.conv1 = pt.nn.Conv2d(inChannels, outChannels, 3, padding=1)
        self.bn1 = pt.nn.BatchNorm2d(outChannels)
        self.relu1 = pt.nn.ReLU(inplace=True)
        
        self.conv2 = pt.nn.Conv2d(outChannels, outChannels, 3, padding=1)
        self.bn2 = pt.nn.BatchNorm2d(outChannels)
        self.relu2 = pt.nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        return x

class Encoder(pt.nn.Module):
    def __init__(self, channels=(3, 64, 128, 256, 512, 1024)):
        super().__init__()
        self.encBlocks = pt.nn.ModuleList([
            Block(channels[i], channels[i + 1])
            for i in range(len(channels) - 1)
        ])
        self.pool = pt.nn.MaxPool2d(2)

    def forward(self, x):
        blockOutputs = []
        for block in self.encBlocks:
            x = block(x)
            blockOutputs.append(x)
            x = self.pool(x)
        return blockOutputs

class Decoder(pt.nn.Module):
    def __init__(self, decChannels=(512, 256, 128, 64, 32), skipChannels=(256, 128, 64, 32, 32)):
        super().__init__()
        self.upconvs = pt.nn.ModuleList([
            pt.nn.ConvTranspose2d(decChannels[i], decChannels[i + 1], 2, 2)
            for i in range(len(decChannels) - 1)
        ])
        self.decBlocks = pt.nn.ModuleList([
            Block(decChannels[i + 1] + skipChannels[i], decChannels[i + 1])
            for i in range(len(decChannels) - 1)
        ])

    def forward(self, x, encFeatures):
        for i in range(len(self.upconvs)):
            x = self.upconvs[i](x)
            encFeat = self.crop(encFeatures[i], x)
            x = pt.cat([x, encFeat], dim=1)
            x = self.decBlocks[i](x)
        return x

    def crop(self, encFeatures, x):
        _, _, H, W = x.shape
        return CenterCrop([H, W])(encFeatures)

class UNet(pt.nn.Module):
    def __init__(self, encChannels=(3, 32, 64, 96),
                 decChannels=(96, 64, 32),
                 nbClasses=3, retainDim=True,
                 outSize=(64,64)):  # or use INPUT_IMAGE_WIDTH if defined
        super().__init__()
        self.encoder = Encoder(encChannels)
        skipChannels = encChannels[1:-1][::-1]
        self.decoder = Decoder(decChannels, skipChannels)
        self.head = pt.nn.Conv2d(decChannels[-1], nbClasses, 1)
        self.retainDim = retainDim
        self.outSize = outSize

    def forward(self, x):
        encFeatures = self.encoder(x)
        bottleneck = encFeatures[-1]
        skips = encFeatures[:-1][::-1]
        decFeatures = self.decoder(bottleneck, skips)
        map = self.head(decFeatures)
        if self.retainDim:
            map = F.interpolate(map, self.outSize)
        output = F.softmax(map, dim=1)
        return output
    
class ConvAutoencoder(nn.Module):
    def __init__(self, encoder_channels=[3, 64, 256, 512, 1024]):
        super(ConvAutoencoder, self).__init__()

        self.encoder_channels = encoder_channels
        self.decoder_channels = encoder_channels[::-1]  # e.g., [512, 256, 64, 3]

        self.encoder_blocks = nn.ModuleList()
        for i in range(len(encoder_channels) - 1):
            block = nn.Sequential(
                nn.Conv2d(encoder_channels[i], encoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(encoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(encoder_channels[i+1], encoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(encoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)  # Downsample
            )
            self.encoder_blocks.append(block)

        self.decoder_blocks = nn.ModuleList()
        for i in range(len(self.decoder_channels) - 1):
            block = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # Upsample
                nn.Conv2d(self.decoder_channels[i], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.decoder_channels[i+1], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True)
            )
            self.decoder_blocks.append(block)

        self.output_layer = nn.Conv2d(self.decoder_channels[-1], 3, kernel_size=1)

    def forward(self, x):
        for block in self.encoder_blocks:
            x = block(x)

        for block in self.decoder_blocks:
            x = block(x)

        return torch.sigmoid(self.output_layer(x))

class Segmentor(nn.Module):
    def __init__(self, encoder_model, channels=[3, 64, 256, 512, 1024], num_classes = 3, out_size=(INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH)):
        super(Segmentor, self).__init__()

        self.encoder_blocks = encoder_model
        self.decoder_channels = channels[::-1]  # e.g., [512, 256, 64, 3]

        self.decoder_blocks = nn.ModuleList()
        for i in range(len(self.decoder_channels) - 1):
            block = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # Upsample
                nn.Conv2d(self.decoder_channels[i], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.decoder_channels[i+1], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True)
            )
            self.decoder_blocks.append(block)

        self.output_layer = nn.Conv2d(self.decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x):
        for block in self.encoder_blocks:
            x = block(x)

        for block in self.decoder_blocks:
            x = block(x)

        return torch.sigmoid(self.output_layer(x))



class CLIP_Network(nn.Module):
    def __init__(self, clip_model):
        super(CLIP_Network, self).__init__()


        self.initial_interpolation = (8, 8)

        self.clip_model = clip_model
        self.visual = self.clip_model.visual

        for param in self.visual.parameters():
            param.requires_grad = False

        self.decoder_channels = [768, 256, 64, 256]
        num_classes = 3

        # Feature dimension from CLIP ViT-B/32 is 768
        self.clip_feature_dim = 768

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.decoder = nn.ModuleList()

        for i in range(len(self.decoder_channels) - 1):
            block = nn.Sequential(
                        nn.ConvTranspose2d(self.decoder_channels[i], self.decoder_channels[i+1], kernel_size=3, stride=2, padding=1, output_padding=1),
                        nn.BatchNorm2d(self.decoder_channels[i+1]),
                        nn.ReLU(inplace=False),

                        nn.ConvTranspose2d(self.decoder_channels[i+1], self.decoder_channels[i+1], kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(self.decoder_channels[i+1]),
                        nn.ReLU(inplace=False),

                        nn.ConvTranspose2d(self.decoder_channels[i+1], self.decoder_channels[i+1], kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(self.decoder_channels[i+1]),
                        nn.ReLU(inplace=False),

                        nn.ConvTranspose2d(self.decoder_channels[i+1], self.decoder_channels[i+1], kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(self.decoder_channels[i+1]),
                        nn.ReLU(inplace=False)
                    )

            self.decoder.append(block)


        self.decoder.append(nn.Conv2d(self.decoder_channels[-1], num_classes, kernel_size=1, stride=1, padding=0))




    def extract_spatial_features(self, x):
        """
        Extract spatial features from the CLIP visual encoder.
        Input: x (B, 3, 128, 128)
        Output: (B, 768, 4, 4)
        """

        with pt.no_grad():
            x = self.visual.conv1(x)  # (B, 768, 7, 7)
            x = x.reshape(x.shape[0], x.shape[1], -1)  # (B, 768, 49)
            x = x.permute(0, 2, 1)  # (B, 49, 768)

            # Step 2: positional embeddings
            x = x + self.visual.positional_embedding[1:50]
            x = self.visual.ln_pre(x)

            # Step 3: transformer blocks
            for block in self.visual.transformer.resblocks:

                x = block(x)
                if x is None:
                    print(f"Block returned None!")
                    break


            # Step 4: reshape to spatial
            x = x.permute(0, 2, 1)
            x = x.reshape(x.shape[0], x.shape[1], 7, 7)  # (B, 768, 7, 7)

        return x

    def forward(self, x):
        """
        Input: x (B, 3, 224, 224)
        Output: (B, 3, 128, 128)
        """

        x = self.extract_spatial_features(x)  # (B, 768, 7, 7)

        x = F.interpolate(x, (14, 14), mode="nearest")

        for i, block in enumerate(self.decoder):
            # x = self.up(x)
            x = block(x)
            if torch.isnan(x).any():
                print(f"NaN in input to decoder block {i}")



        # x = self.output_layer(x)
        x = F.interpolate(x, (INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH), mode="nearest")
        return x
    
def create_heatmap_3d(point, volume_size, sigma=2, device='cpu'):
    """
    Args:
        point: tuple (x, y, z) — center of the Gaussian
        volume_size: tuple (D, H, W)
        sigma: standard deviation of the Gaussian
        device: device to place tensor on
    Returns:
        3D heatmap tensor of shape [D, H, W]
    """
    x, y, z = point
    d, h, w = volume_size

    z_grid, y_grid, x_grid = torch.meshgrid(
        torch.arange(d, device=device),
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing='ij'
    )

    heatmap = torch.exp(-((x_grid - x) ** 2 + (y_grid - y) ** 2 + (z_grid - z) ** 2) / (2 * sigma ** 2))
    return heatmap

class ConvAutoencoder(nn.Module):
    def __init__(self, encoder_channels=[6, 64, 256, 512, 1024]):
        super(ConvAutoencoder, self).__init__()

        self.encoder_channels = encoder_channels
        self.decoder_channels = encoder_channels[::-1]  # e.g., [512, 256, 64, 3]

        self.encoder_blocks = nn.ModuleList()
        for i in range(len(encoder_channels) - 1):
            block = nn.Sequential(
                nn.Conv2d(encoder_channels[i], encoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(encoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(encoder_channels[i+1], encoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(encoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)  # Downsample
            )
            self.encoder_blocks.append(block)

        self.decoder_blocks = nn.ModuleList()
        for i in range(len(self.decoder_channels) - 1):
            block = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # Upsample
                nn.Conv2d(self.decoder_channels[i], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.decoder_channels[i+1], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True)
            )
            self.decoder_blocks.append(block)

        self.output_layer = nn.Conv2d(self.decoder_channels[-1], 1, kernel_size=1)

    def forward(self, x):
        for block in self.encoder_blocks:
            x = block(x)

        for block in self.decoder_blocks:
            x = block(x)

        return torch.sigmoid(self.output_layer(x))


import torch
import torch.nn as nn
import torch.nn.functional as F


class Segmentor(nn.Module):
    def __init__(self, encoder_model, channels=[6, 64, 256, 512, 1024], num_classes = 3, out_size=(INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH)):
        super(Segmentor, self).__init__()

        self.encoder_blocks = encoder_model
        self.decoder_channels = channels[::-1]  # e.g., [512, 256, 64, 3]

        self.decoder_blocks = nn.ModuleList()
        for i in range(len(self.decoder_channels) - 1):
            block = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # Upsample
                nn.Conv2d(self.decoder_channels[i], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.decoder_channels[i+1], self.decoder_channels[i+1], kernel_size=3, padding=1),
                nn.BatchNorm2d(self.decoder_channels[i+1]),
                nn.ReLU(inplace=True)
            )
            self.decoder_blocks.append(block)

        self.output_layer = nn.Conv2d(self.decoder_channels[-1], 3, kernel_size=1)

    def forward(self, x):
        for block in self.encoder_blocks:
            x = block(x)

        for block in self.decoder_blocks:
            x = block(x)

        return torch.sigmoid(self.output_layer(x))
