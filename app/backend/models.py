import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

def squash(x, dim=-1):
    """
    Non-linear activation function for capsules.
    Squashes vector lengths to be between 0 and 1 while preserving direction.
    """
    squared_norm = (x ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1 + squared_norm)
    return scale * x / torch.sqrt(squared_norm + 1e-8)


class PrimaryCaps(nn.Module):
    """
    Primary capsule layer that groups standard convolution outputs into capsules.
    """
    def __init__(self, in_channels, num_capsules, capsule_dim, kernel_size=9, stride=2, padding=0):
        super().__init__()
        self.capsules = nn.Conv2d(
            in_channels,
            num_capsules * capsule_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim

    def forward(self, x):
        x = self.capsules(x)
        batch_size = x.size(0)
        # Reshape to (batch_size, num_capsules, capsule_dim, -1)
        x = x.view(batch_size, self.num_capsules, self.capsule_dim, -1)
        # Permute to (batch_size, spatial, num_capsules, capsule_dim)
        x = x.permute(0, 3, 1, 2)
        # Flatten spatial and num_capsules: (batch_size, num_routes, capsule_dim)
        x = x.contiguous().view(batch_size, -1, self.capsule_dim)
        return squash(x)


class DigitCaps(nn.Module):
    """
    Digit capsule layer that uses dynamic routing agreement to compute outputs.
    """
    def __init__(self, num_routes, in_dim, out_dim, num_classes=1):
        super().__init__()
        self.num_routes = num_routes
        self.num_classes = num_classes
        self.out_dim = out_dim

        # Routing weight parameter W of shape (1, num_routes, num_classes, out_dim, in_dim)
        self.W = nn.Parameter(
            0.01 * torch.randn(1, num_routes, num_classes, out_dim, in_dim)
        )

    def forward(self, x):
        batch_size = x.size(0)

        # Expand input shape to (batch_size, num_routes, 1, in_dim, 1) for matrix multiplication
        x = x.unsqueeze(2).unsqueeze(-1)
        W = self.W.repeat(batch_size, 1, 1, 1, 1)

        # Compute u_hat: (batch_size, num_routes, num_classes, out_dim)
        u_hat = torch.matmul(W, x).squeeze(-1)

        # Routing coefficients initialized to zero
        b_ij = torch.zeros(batch_size, self.num_routes, self.num_classes).to(x.device)

        # 3 Routing iterations
        for iteration in range(3):
            c_ij = F.softmax(b_ij, dim=2)
            # Weighted sum over routing nodes: (batch_size, num_classes, out_dim)
            s_j = (c_ij.unsqueeze(-1) * u_hat).sum(dim=1)
            v_j = squash(s_j)

            if iteration < 2:
                # Agreement calculation
                agreement = (u_hat * v_j.unsqueeze(1)).sum(dim=-1)
                b_ij = b_ij + agreement

        return v_j.squeeze(1)


class CapsNet(nn.Module):
    """
    Full Capsule Network baseline model.
    """
    def __init__(self):
        super().__init__()
        # Convolution feature extractor layers
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, stride=2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=9, stride=2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=9, stride=2)

        # Primary capsules
        self.primary_caps = PrimaryCaps(
            in_channels=256,
            num_capsules=8,
            capsule_dim=16,
            kernel_size=9,
            stride=2,
            padding=0
        )

        # Determine number of routes dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 224, 224)
            x = F.relu(self.conv1(dummy))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            x = self.primary_caps(x)
            num_routes = x.size(1)

        self.digit_caps = DigitCaps(
            num_routes=num_routes,
            in_dim=16,
            out_dim=16,
            num_classes=1
        )

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.primary_caps(x)
        x = self.digit_caps(x)

        lengths = torch.sqrt((x ** 2).sum(dim=1))
        return lengths


class ResCapsNet(nn.Module):
    """
    Hybrid ResNet18 + CapsNet model.
    """
    def __init__(self):
        super().__init__()
        # Load a standard ResNet18 backbone, configured for 1-channel grayscale
        backbone = models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # Feature extractor matching the ResCapsNet checkpoints
        self.feature_extractor = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4
        )

        # Primary capsules following the feature extractor
        self.primary_caps = PrimaryCaps(
            in_channels=512,
            num_capsules=8,
            capsule_dim=16,
            kernel_size=3,
            stride=2,
            padding=1
        )

        # Determine routes dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 224, 224)
            x = self.feature_extractor(dummy)
            x = self.primary_caps(x)
            num_routes = x.size(1)

        self.digit_caps = DigitCaps(
            num_routes=num_routes,
            in_dim=16,
            out_dim=16,
            num_classes=1
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.primary_caps(x)
        x = self.digit_caps(x)

        lengths = torch.sqrt((x ** 2).sum(dim=1))
        return lengths


def get_resnet18():
    """
    Helper function to instantiate the modified ResNet18 baseline model.
    """
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model
