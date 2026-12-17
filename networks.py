import torch
import torch.nn as nn
import torch.nn.functional as F


class AppearanceMLP(nn.Module):

    def __init__(self, input_dim=35, hidden_dim=64, num_layers=3):
        super(AppearanceMLP, self).__init__()

        layers = []
        current_dim = input_dim

        for i in range(num_layers - 1):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, 3))
        layers.append(nn.Sigmoid())

        self.net = nn.Sequential(*layers)

    def forward(self, appearance_embedding, view_dir, distance=None):
        inputs = [appearance_embedding, view_dir]
        if distance is not None:
            inputs.append(distance)

        x = torch.cat(inputs, dim=-1)
        return self.net(x)


class RefinementUNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=3, base_dim=32):
        super(RefinementUNet, self).__init__()

        self.enc1 = self._conv_block(in_channels, base_dim)
        self.enc2 = self._conv_block(base_dim, base_dim * 2)
        self.enc3 = self._conv_block(base_dim * 2, base_dim * 4)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = self._conv_block(base_dim * 4, base_dim * 8)

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = self._conv_block(base_dim * 8 + base_dim * 4, base_dim * 4)

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = self._conv_block(base_dim * 4 + base_dim * 2, base_dim * 2)

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = self._conv_block(base_dim * 2 + base_dim, base_dim)

        self.final = nn.Conv2d(base_dim, out_channels, 1)

    def _conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def _crop_and_concat(self, upsampled, bypass):
        _, _, H1, W1 = upsampled.size()
        _, _, H2, W2 = bypass.size()

        diff_h = H2 - H1
        diff_w = W2 - W1

        if diff_h > 0 or diff_w > 0:
            h_start = diff_h // 2
            w_start = diff_w // 2
            bypass = bypass[:, :, h_start:h_start + H1, w_start:w_start + W1]

        elif diff_h < 0 or diff_w < 0:
            upsampled = F.interpolate(upsampled, size=(H2, W2), mode='bilinear', align_corners=False)

        return torch.cat([bypass, upsampled], dim=1)

    def forward(self, x):
        orig_size = x.shape[2:]

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = self._crop_and_concat(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = self._crop_and_concat(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self._crop_and_concat(d1, e1)
        d1 = self.dec1(d1)

        if d1.shape[2:] != orig_size:
            d1 = F.interpolate(d1, size=orig_size, mode='bilinear', align_corners=False)

        residual = torch.tanh(self.final(d1)) * 0.1
        return torch.clamp(x + residual, 0, 1)


class SimpleRefinementNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=3, hidden_dim=64):
        super(SimpleRefinementNet, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, hidden_dim, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        self.conv4 = nn.Conv2d(hidden_dim, out_channels, 3, padding=1)

        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.bn3 = nn.BatchNorm2d(hidden_dim)

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.relu(self.bn3(self.conv3(out)))
        out = self.conv4(out)

        out = torch.tanh(out) * 0.1
        return torch.clamp(identity + out, 0, 1)