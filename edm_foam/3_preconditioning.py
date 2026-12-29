import math
import torch
from torch import nn

class EDMPrecond(nn.Module):
    def __init__(self, model, sigma_data=0.936296):
        super().__init__()
        if not math.isfinite(sigma_data) or sigma_data <= 0:
            raise ValueError("sigma_data must be finite and positive")
        self.model = model
        self.sigma_data = float(sigma_data)

    def forward(self, z, sigma):
        # z is noisy image. each image gets one positive noise level
        z = z.float()
        sigma = torch.as_tensor(sigma, device=z.device, dtype=torch.float32)
        sigma = sigma.reshape(-1, 1, 1, 1)
        if sigma.shape[0] == 1:
            sigma = sigma.expand(z.shape[0], 1, 1, 1)
        if sigma.shape[0] != z.shape[0]:
            raise ValueError("Provide one shared sigma or one sigma per image")
        if not (torch.isfinite(sigma) & (sigma > 0)).all():
            raise ValueError("sigma must be finite and positive for log(sigma)")

        # four EDM coefficients. each has shape [B,1,1,1]
        denom = sigma.square() + self.sigma_data ** 2
        c_skip = self.sigma_data ** 2 / denom
        c_out = sigma * self.sigma_data / denom.sqrt()
        c_in = 1.0 / denom.sqrt()
        c_noise = sigma.log() / 4.0

        #SongUNet expects a scaled image and a vector of B noise labels
        prediction = self.model(c_in * z, c_noise.flatten())
        return c_skip * z + c_out * prediction.float()
    
def test_preconditioning(full=False):
    from importlib import import_module
    SongUNet = import_module("2_network").SongUNet
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if full:
        net = SongUNet()
        size = 256
    else:
        net = SongUNet(img_resolution=32, model_channels=16,
                       channel_mult=(1, 2, 2), num_blocks=1, attn_resolutions=(8,))
        size = 32

    denoiser = EDMPrecond(net).to(device).eval()
    z = torch.randn(2, 1, size, size, device=device)
    sigma = torch.tensor([0.5, 1.0], device=device)
    sigma_data = denoiser.sigma_data
    with torch.no_grad():
        output = denoiser(z, sigma)
        assert output.shape == z.shape and torch.isfinite(output).all()
        # Check each image separately using scalar arithmetic.
        for i, s in enumerate([0.5, 1.0]):
            scale = math.sqrt(s*s + sigma_data**2)
            image = z[i:i+1]
            label = torch.tensor([math.log(s) / 4], device=device)
            expected = (sigma_data**2 / scale**2) * image + (s * sigma_data / scale) * net(image / scale, label)
            torch.testing.assert_close(output[i:i+1], expected, atol=1e-5, rtol=1e-4)
    print("Device:", device)
    print("Output shape:", output.shape)
    print("EDM preconditioning test passed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Test the 256x256 model")
    test_preconditioning(parser.parse_args().full)
