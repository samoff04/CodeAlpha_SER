from torch import nn


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class EmotionCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.AvgPool2d(2),
            block(1, 16),
            block(16, 32),
            block(32, 64),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 2 * 4, classes),
        )

    def forward(self, x):
        return self.network(x)