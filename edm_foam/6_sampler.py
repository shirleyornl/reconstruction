"""Generate foam from Gaussian noise with the trained EMA model"""
from pathlib import Path
from importlib import import_module
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

@torch.no_grad()
def sample(net, noise, steps=40, low=0.002, high=80., rho=7, trace=None):
    #decreasing positive noise levels followed by zero
    if steps < 2 or not 0 < low < high or rho <=0:
        raise ValueError("Invalid sampling schedule")
    levels = np.linspace(high**(1/rho), low**(1/rho), steps)**rho
    #initialize the noisy image
    x = noise.double() * levels[0]
    levels = np.append(levels, 0.)
    for i in range(steps):
        s, t = levels[i], levels[i+1]
        if trace is not None and i in (0, steps//4, steps//2, 3*steps//4, steps-1):
            trace.append((s, x[0,0].clone()))
        #Euler prediction using the denoised estimate at the current level
        slope = (x - net(x.float(), float(s))) / s
        predicted = x + (t - s) * slope
        if t > 0:
            #Heun correction averages the slopes at both ends
            slope2 = (predicted - net(predicted.float(), float(t))) / t
            x = x + (t - s) * (slope + slope2) / 2
        else:
            x = predicted # avoid log(0) in EDMPrecond
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite sample")
    if trace is not None:
        trace.append((0., x[0,0].clone()))
    return x.float()

def plot(frames, shape, path, title):
    fig, axes = plt.subplots(*shape, figsize=(3.3*shape[1], 3.5*shape[0]), layout="constrained")
    fig.suptitle(title)
    for ax, (label, image, limit) in zip(axes.flat, frames):
        ax.imshow(image.cpu().numpy(), cmap="gray", vmin=-limit, vmax=limit)
        ax.set_title(label)
        ax.axis("off")
    fig.savefig(path, dpi=160)
    plt.close(fig)

@torch.no_grad()
def main():
    #locate trained model
    run = Path.home() / "reconstruction/results/edm_foam/run_6245507"
    #locate checkpoint
    state = torch.load(run/"best_ema.pt", map_location="cpu", weights_only=True)
    SongUNet = import_module("2_network").SongUNet
    EDMPrecond = import_module("3_preconditioning").EDMPrecond
    net = EDMPrecond(SongUNet(), sigma_data=state["sigma_data"])
    net.load_state_dict(state["ema"], strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else"cpu")
    net.to(device).eval()
    print("EMA epoch", state["epoch"], "device", device)
    seeds = range(42, 46)
    noise = torch.stack([torch.randn(1,256,256,generator=torch.Generator().manual_seed(seed)) for seed in seeds]).to(device)
    trace = []
    images = sample(net, noise, trace=trace).cpu()
    out = run / "sampling_40"
    out.mkdir(exist_ok=True)
    np.save(out/"samples.npy", images.numpy())
    plot([(f"Seed {seed}", image[0], 1) for seed,image in zip(seeds,images)], (2,2), out/"samples.png", "Foam EDM   /   40 steps")
    # Wider display limits for high noise prevent saturation of early images (2,3), out/"trajectory.png", "Seed 42   /   display range ±max(1, 2.5σ)")
    plot([(f"σ = {s:.3g}", image, max(1, 2.5*s)) for s,image in trace], (2,3), out/"trajectory.png", "Seed 42   /   display range ±max(1, 2.5σ)")
    print("Raw range", images.min().item(), images.max().item())
    print("Results", out)

if __name__ == "__main__":
    main()