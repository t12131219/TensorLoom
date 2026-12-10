from torch import nn


class TinyConvNet(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, image):
        features = self.conv(image)
        activated = self.relu(features)
        return self.pool(self.relu(activated))
