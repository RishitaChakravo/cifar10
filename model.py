import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out
    
class CNN6(nn.Module):
    def __init__(self, input, output):
        super().__init__()
        self.convlayers = nn.Sequential(
            ResidualBlock(input, 64),
            nn.MaxPool2d(2),

            ResidualBlock(64, 128),
            nn.MaxPool2d(2),

            ResidualBlock(128, 256),
            nn.MaxPool2d(2),

            ResidualBlock(256, 512),
            nn.MaxPool2d(2),
        )

        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512*2*2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output)
        )

    def forward(self, x):
        x = self.convlayers(x)
        x = self.linear(x)
        return x