"""EDM weighted mean squared error for normalized foam images"""
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

class EDMLoss(nn.Module):
    def __init__(self, P_mean=-1.2, P_std=1.2):
        super().__init__()
        self.P_mean = P_mean
        self.P_std = P_std

    def forward(self, denoiser, clean_x):
        # read the same clean data scale used by EDMPrecond
        model = denoiser.module if isinstance(denoiser, DDP) else denoiser
        sigma_data = model.sigma_data

        #1. draw one log0normal noise level per image
        batch_size = clean_x.shape[0]
        r = torch.randn(batch_size, 1, 1, 1, device=clean_x.device)
        sigma = torch.exp(self.P_mean + self.P_std * r)

        #2. draw independent gaussian noise for every pixel
        epsilon = torch.randn_like(clean_x)
        z = clean_x + sigma * epsilon

        #3 call EDMPrecond through the DDP wraper when present
        denoised = denoiser(z, sigma)

        #4 weight each image's squared error by 1/c_out **2
        weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
        squared_error = (denoised - clean_x) ** 2

        #5 return one scalar for loss.backward()
        return (weight * squared_error).mean()

def test_loss(full=False, real=False):
    from importlib import import_module
    SongUNet = import_module("2_network").SongUNet
    EDMPrecond = import_module("3_preconditioning").EDMPrecond
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # With sigma=1 and a zero prediction, the loss is easy to verify.
    class ZeroDenoiser(nn.Module):
        sigma_data = 0.936296

        def forward(self, z, sigma):
            assert sigma.shape == (2, 1, 1, 1)
            torch.testing.assert_close(sigma, torch.ones_like(sigma))
            return torch.zeros_like(z)

    probe = ZeroDenoiser()
    x = torch.tensor([1.0, 0.0]).reshape(2, 1, 1, 1)
    actual = EDMLoss(P_mean=0, P_std=0)(probe, x)
    expected = 0.5 * (1 + 1 / probe.sigma_data ** 2)
    torch.testing.assert_close(actual, torch.tensor(expected))
    print("Weighted MSE check passed")

    if full or real:
        net = SongUNet()
        size, batch = 256, 1
    else:
        net = SongUNet(img_resolution=32, model_channels=16,
                       channel_mult=(1, 2, 2), num_blocks=1, attn_resolutions=(8,))
        size, batch = 32, 2

    if real:
        dataset = import_module("1_dataset")
        train_loader, _ = dataset.create_dataloaders(batch_size=batch, num_workers=0)
        clean_x = next(iter(train_loader)).to(device)
    else:
        clean_x = 2 * torch.rand(batch, 1, size, size, device=device) - 1

    denoiser = EDMPrecond(net).to(device).train()
    print("Device:", device)
    print("Clean image shape:", clean_x.shape)
    print("sigma_data:", denoiser.sigma_data)
    if denoiser.sigma_data != 0.936296:
        raise ValueError("Check the foam sigma_data default in 3_preconditioning.py")
    loss_fn = EDMLoss()
    loss = loss_fn(denoiser, clean_x)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    for name, p in denoiser.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert any(p.grad.abs().max() > 0 for p in denoiser.parameters() if p.requires_grad)
    print("Weighted loss:", loss.item())
    print("Forward and backward tests passed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Use the full 256x256 model")
    parser.add_argument("--real", action="store_true", help="Use the full model and one training image")
    args = parser.parse_args()
    test_loss(args.full, args.real)
