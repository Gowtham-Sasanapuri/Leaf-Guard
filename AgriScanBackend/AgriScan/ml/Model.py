import torch
import torch.nn as nn
from torchvision.transforms import v2
from torch.utils.data import DataLoader,Dataset
import os
import torch.optim as optim
import cv2 as cv

class Model(nn.Module):
    def __init__(self,num_labels):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3,32,kernel_size=5),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32,64,kernel_size=5),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64,128,kernel_size=5),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128,256,kernel_size=5),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.block5 = nn.Sequential(
            nn.Conv2d(256,256,kernel_size=5),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.last = nn.AdaptiveMaxPool2d(1)
        self.final = nn.Linear(256,num_labels)
    
    def forward(self,x):
        out1 = self.block1(x)
        out2 = self.block2(out1)
        out3 = self.block3(out2)
        out4 = self.block4(out3)
        out5 = self.block5(out4)

        adapt = self.last(out5)
        adapt = torch.flatten(adapt,1)
        result = self.final(adapt)

        return result