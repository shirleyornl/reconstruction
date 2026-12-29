import argparse
import math
import torch
from torch import nn
import torch.nn.functional as F

def initialize(layer, gain=1.0):
    """DDPM++ use very small output weights on residual branches"""
    nn.init.xavier_uniform_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer

def norm(channels):
    groups = min(32, channels // 4)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)

# fixed sinusodial features
class PositionalEmbedding(nn.Module):
    """"convert a scaler noise label into 64 fixed sinusodial features"""
    def __init__(self, num_channels=64, max_positions=10000):
        super().__init__()
        if num_channels < 4 or num_channels % 2:
            raise ValueError("Use an even embedding width of at lease 4")
        half = num_channels // 2
        i = torch.arange(half, dtype=torch.float32)
        frequencies = max_positions ** (-i / (half - 1))
        self.register_buffer("frequencies", frequencies)
    def forward(self, t):
        angles = t.reshape(-1, 1) * self.frequencies
        return torch.cat((angles.cos(), angles.sin()), dim=1)

class NoiseEmbedding(nn.Module):
    def __init__(self, noise_channels=64, emb_channels=256):
        super().__init__()
        self.position = PositionalEmbedding(noise_channels)
        self.fc1 = initialize(nn.Linear(noise_channels, emb_channels))
        self.fc2 = initialize(nn.Linear(emb_channels, emb_channels))

    def forward(self, noise_labels):
        cosine, sine = self.position(noise_labels).chunk(2, dim=1)
        features = torch.cat((sine, cosine), dim=1)
        hidden = F.silu(self.fc1(features))
        return F.silu(self.fc2(hidden))

class Downsample(nn.Module):
    def forward(self, x):
        return F.avg_pool2d(x, kernel_size=2, stride=2)

class Upsample(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="nearest")

#one attention head. each spatial location is one token. exchange information across spatial locations
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = norm(channels)
        self.qkv = initialize(nn.Conv2d(channels, 3 * channels, 1), math.sqrt(0.2))
        self.project = initialize(nn.Conv2d(channels, channels, 1), 1e-5)

    def forward(self, x):
        b, c, h, w = x.shape
        #interleaved Q,K,V channels, each becomes [B, H*W, C]
        features = self.qkv(self.norm(x)).reshape(b, c, 3, h * w)
        q, k, v = features.transpose(1, 3).unbind(dim=2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(c)
        weights = scores.float().softmax(dim=-1).to(v.dtype)
        context = (weights @ v).transpose(1, 2).reshape(b, c, h, w)
        return (x + self.project(context)) / math.sqrt(2)

#perform noise-conditioned residual transformations   
class UNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, emb_channels=256,dropout=0.1, attention=False, up=False, down=False):
        super().__init__()
        if up and down:
            raise ValueError("Choose one resampling direction")
        self.resize = Upsample() if up else Downsample() if down else nn.Identity()
        self.norm1 = norm(in_channels)
        self.conv1 = initialize(nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.condition = initialize(nn.Linear(emb_channels, out_channels))
        self.norm2 = norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = initialize(nn.Conv2d(out_channels, out_channels, 3, padding=1), 1e-5)
        self.shortcut = nn.Identity()
        if up or down or in_channels != out_channels:
            self.shortcut = initialize(nn.Conv2d(in_channels, out_channels, 1))
        self.attention = AttentionBlock(out_channels) if attention else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(self.resize(F.silu(self.norm1(x))))
        # one learned offset per image and channels, shared over all pixels
        h = h + self.condition(emb)[:, :, None, None].to(h.dtype)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        residual = self.shortcut(self.resize(x))
        return self.attention((residual + h) / math.sqrt(2))
    
#assemble the encode, botleneck and decoder
class SongUNet(nn.Module):
    """compute F_theta(scaled_image, noise_labels), with one label per image"""
    def __init__(self, img_resolution=256, in_channels=1, out_channels=1, model_channels=64, channel_mult=(1, 2, 2, 2, 2), num_blocks=4, attn_resolutions=(16,), dropout=0.1):
        super().__init__()
        if not channel_mult or num_blocks < 1 or min(channel_mult) < 1:
            raise ValueError("Use postitivev channel multipliers and block count")
        if img_resolution < 1 or img_resolution % (2 ** (len(channel_mult) - 1)):
            raise ValueError("Resolution must divide evenly through all downsampling steps")
        self.input_shape = (in_channels, img_resolution, img_resolution)
        emb_channels = 4 * model_channels
        self.noise = NoiseEmbedding(model_channels, emb_channels)

        def block(cin, cout, **options):
            return UNetBlock(cin, cout, emb_channels, dropout, **options)

        # keep track of the channel count of every saved encoder feature
        c = model_channels
        self.stem = initialize(nn.Conv2d(in_channels, c, 3, padding=1))
        skip_widths = [c]
        self.encoder = nn.ModuleList()
        levels = list(enumerate(channel_mult))

        for level, multiplier in levels:
            resolution = img_resolution // (2 ** level)
            width = model_channels * multiplier
            if level > 0:
                self.encoder.append(block(c, c, down=True))
                skip_widths.append(c)
            for _ in range(num_blocks):
                self.encoder.append(block(c, width, attention=resolution in attn_resolutions))
                c = width
                skip_widths.append(c)

        self.middle1 = block(c, c, attention=True)
        self.middle2 = block(c, c)

        self.decoder = nn.ModuleList()
        for level, multiplier in reversed(levels):
            resolution = img_resolution // (2 ** level)
            width = model_channels * multiplier
            stage = nn.ModuleList()
            if level < len(levels) - 1:
                stage.append(block(c, c, up=True))
            else:
                stage.append(nn.Identity())

            #one extra skip per level comes from the stem or downsampling
            for index in range(num_blocks + 1):
                attend = index == num_blocks and resolution in attn_resolutions
                stage.append(block(c + skip_widths.pop(), width, attention=attend))
                c = width
            self.decoder.append(stage)

        self.head = nn.Sequential(norm(c), nn.SiLU(), initialize(nn.Conv2d(c, out_channels, 3, padding=1), 1e-5))

    def forward(self, x, noise_labels):
        if x.shape[1:] != self.input_shape or noise_labels.numel() != x.shape[0]:
            raise ValueError(f"Expected [B,{self.input_shape}] and one noise label per image")
        emb = self.noise(noise_labels)
        x = self.stem(x)
        skips = [x]
        for layer in self.encoder:
            x = layer(x, emb)
            skips.append(x)

        x = self.middle1(x, emb)
        x = self.middle2(x, emb)

        for stage in self.decoder:
            upsample, *layers = stage
            if isinstance(upsample, UNetBlock):
                x = upsample(x, emb)
            for layer in layers:
                x = torch.cat((x, skips.pop()), dim=1)
                x = layer(x, emb)
        return self.head(x)

    
def test_network(full=False):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = torch.tensor([0.0, 0.5])
    pos = PositionalEmbedding()(t)
    assert pos.shape == (2, 64)
    torch.testing.assert_close(pos[0], torch.cat((torch.ones(32), torch.zeros(32))))
    emb = NoiseEmbedding()(t)
    assert emb.shape == (2, 256)
    x = torch.randn(2, 16, 8, 8)
    torch.testing.assert_close(Downsample()(Upsample()(x)), x)
    assert AttentionBlock(16)(x).shape == x.shape
    assert UNetBlock(16, 32, down=True)(x, emb).shape == (2, 32, 4, 4)
    assert UNetBlock(16, 8, up=True)(x, emb).shape == (2, 8, 16, 16)
    print("Individual blocks passed")

    if full:
        net = SongUNet()
        batch, size = 1, 256
    else:
        net = SongUNet(img_resolution=32, model_channels=16,
                       channel_mult=(1, 2, 2), num_blocks=1, attn_resolutions=(8,))
        batch, size = 2, 32
    net.to(device).train()
    inputs = torch.randn(batch, 1, size, size, device=device, requires_grad=True)
    labels = torch.randn(batch, device=device)
    output = net(inputs, labels)
    assert output.shape == inputs.shape and torch.isfinite(output).all()
    # Dummy objective for gradient testing only.
    F.mse_loss(output, torch.randn_like(output)).backward()
    assert torch.isfinite(inputs.grad).all() and inputs.grad.abs().max() > 0
    for name, param in net.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    print("Device:", device)
    print("Trainable parameters:", f"{sum(p.numel() for p in net.parameters()):,}")
    print("Output shape:", output.shape)
    print("Forward and backward tests passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Test the full foam model")
    test_network(parser.parse_args().full)



