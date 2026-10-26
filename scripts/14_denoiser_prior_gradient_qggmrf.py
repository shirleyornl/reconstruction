
import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt

A_PATH = "A_parallel_params.npz"
X_PATH = "phantom_00008_groundtruth.npy"
Y_PATH = "phantom_00008_sinogram.npy"
W_PATH = "phantom_00008_weights.npy"

OUT_DIR = "14_recon_dpgr_results"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# Reconstruction parameters
OUTER_ITERS = 1500
OUTER_LR = 0.05

# MAP denoiser parameters
INNER_ITERS = 10
INNER_LR = 0.03
INNER_TOL = 1e-3
INNER_CHECK_EVERY = 20

SIGMA_N = 0.02
NU = SIGMA_N ** 2

# qGGMRF parameters matching ADMM
SIGMA_X = 0.02
P = 2.0
Q = 1.2
T = 1.0

PRINT_EVERY = 100

print("PyTorch:", torch.__version__)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# Load sparse CT system matrix
A = np.load(A_PATH)

row_idx = torch.tensor(A["row_idx_all"], dtype=torch.long, device=device)
col_idx = torch.tensor(A["col_idx_all"], dtype=torch.long, device=device)
aval = torch.tensor(A["val_all"], dtype=DTYPE, device=device)

Nx = int(A["Nx"])
Ny = int(A["Ny"])
V = int(A["NViews"])
C = int(A["NChannels"])

A.close()

# Load the same saved measurements and weights as ADMM
x_true = torch.tensor(np.load(X_PATH), dtype=DTYPE, device=device)
y = torch.tensor(np.load(Y_PATH), dtype=DTYPE, device=device)
weights = torch.tensor(np.load(W_PATH), dtype=DTYPE, device=device)

assert x_true.shape == (Ny, Nx)
assert y.shape == (V, C)
assert weights.shape == y.shape
assert torch.all(torch.isfinite(weights) & (weights > 0)).item()

print("Loaded saved noisy sinogram and weight matrix.")
print("Image shape:", x_true.shape)
print("Sinogram shape:", y.shape)
print("Denoiser variance:", NU)

# Forward projection
def forward_model(x):
    x_flat = x.reshape(-1)
    y_flat = torch.zeros(V * C, dtype=DTYPE, device=device)
    y_flat.index_add_(0, row_idx, aval * x_flat[col_idx])
    return y_flat.reshape(V, C)


# Backprojection
def adjoint_operation(y_in):
    y_flat = y_in.reshape(-1)
    x_flat = torch.zeros(Nx * Ny, dtype=DTYPE, device=device)
    x_flat.index_add_(0, col_idx, aval * y_flat[row_idx])
    return x_flat.reshape(Ny, Nx)


# qGGMRF regularization energy
def qggmrf_prior(x):
    eps = 1e-8

    dx = x[:, 1:] - x[:, :-1]
    dy = x[1:, :] - x[:-1, :]
    d1 = x[1:, 1:] - x[:-1, :-1]
    d2 = x[1:, :-1] - x[:-1, 1:]

    def rho(d):
        a = torch.abs(d) + eps
        r = (a / (T * SIGMA_X + eps)) ** (Q - P)
        return ((a / (SIGMA_X + eps)) ** P) * (r / (1.0 + r)) / P

    return (
        0.28 * rho(dx).sum()
        + 0.28 * rho(dy).sum()
        + 0.22 * rho(d1).sum()
        + 0.22 * rho(d2).sum()
    )


# Weighted data fidelity
def data_fidelity(x):
    residual = forward_model(x) - y
    return 0.5 * torch.sum(weights * residual**2)


# Synchronize GPU for accurate timing
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# Inner Adam: qGGMRF MAP denoiser
def denoise_qggmrf(v, z_init=None):
    v = v.detach()
    if z_init is None:
        z = v.clone().detach().requires_grad_(True)
    else:
        z = z_init.clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam([z], lr=INNER_LR)
    mismatch = float("inf")

    for it in range(1, INNER_ITERS + 1):
        optimizer.zero_grad()

        loss = (torch.sum((z - v)**2) / (2 * NU) + qggmrf_prior(z))

        loss.backward()
        optimizer.step()

        if it % INNER_CHECK_EVERY == 0 or it == INNER_ITERS:
            prior_grad = torch.autograd.grad(qggmrf_prior(z), z)[0]

            with torch.no_grad():
                denoiser_grad = (v - z) / NU

                mismatch = (torch.norm(denoiser_grad - prior_grad) / (torch.norm(prior_grad) + 1e-12)).item()

            if mismatch < INNER_TOL:
                break

    return z.detach(), mismatch, it


# Initialize reconstruction the same way as ADMM
with torch.no_grad():
    x0 = torch.clamp(adjoint_operation(y), min=0.0)

x = x0.clone().detach().requires_grad_(True)

outer_optimizer = torch.optim.Adam([x], lr=OUTER_LR)

rmse_history = []
mismatch_history = []
inner_steps_history = []
data_history = []
prior_history = []
total_history = []

inner_seconds = 0.0
z_previous = None
# Start measuring reconstruction time
sync()
start_time = time.perf_counter()

# Outer DPGR loop
for k in range(1, OUTER_ITERS + 1):
    outer_optimizer.zero_grad()

    # Step 1: Weighted data-fidelity gradient
    with torch.no_grad():
        residual = forward_model(x) - y
        grad_data = adjoint_operation(weights * residual)

    # Step 2: Apply qGGMRF MAP denoiser
    sync()
    inner_start = time.perf_counter()

    z, mismatch, inner_steps = denoise_qggmrf(x.detach(), z_init=z_previous)
    z_previous = z.detach()
    sync()
    inner_seconds += time.perf_counter() - inner_start

    # Step 3: Denoiser-based prior gradient
    with torch.no_grad():
        grad_prior = (x - z) / NU

        # Step 4: Combine gradients
        grad_total = grad_data + grad_prior
        x.grad = grad_total.detach().clone()

    # Step 5: Outer Adam update
    outer_optimizer.step()

    # Step 6: Nonnegative projection
    with torch.no_grad():
        x.clamp_(min=0.0)
        rmse = torch.sqrt(torch.mean((x - x_true)**2))
        data_loss = data_fidelity(x)
        prior_loss = qggmrf_prior(x)
        total_loss = data_loss + prior_loss

    rmse_history.append(rmse.item())
    mismatch_history.append(mismatch)
    inner_steps_history.append(inner_steps)
    data_history.append(data_loss.item())
    prior_history.append(prior_loss.item())
    total_history.append(total_loss.item())

    if k == 1 or k % PRINT_EVERY == 0 or k == OUTER_ITERS:
        sync()
        elapsed = time.perf_counter() - start_time

        print(
            f"DPGR {k}/{OUTER_ITERS} | "
            f"Total {total_loss.item():.6e} | "
            f"Data {data_loss.item():.6e} | "
            f"Prior {prior_loss.item():.6e} | "
            f"RMSE {rmse.item():.6f} | "
            f"Inner mismatch {mismatch:.3e} | "
            f"Inner steps {inner_steps} | "
            f"Elapsed {elapsed:.2f} s",
            flush=True
        )

sync()
end_time = time.perf_counter()

total_time = end_time - start_time
time_per_iteration = total_time / OUTER_ITERS

# Final reconstruction
x_recon = x.detach().cpu().numpy()
x_true_np = x_true.detach().cpu().numpy()

with torch.no_grad():
    data_final = data_fidelity(x)
    prior_final = qggmrf_prior(x)
    total_final = data_final + prior_final

    rmse_final = torch.sqrt(torch.mean((x - x_true)**2))
    relative_rmse = torch.norm(x - x_true) / torch.norm(x_true)
    relative_sino_error = torch.norm(forward_model(x) - y) / torch.norm(y)

print("\nFinal DPGR results:")
print("Outer iterations:", OUTER_ITERS)
print("RMSE:", rmse_final.item())
print("Relative image RMSE:", relative_rmse.item())
print("Relative sinogram error:", relative_sino_error.item())
print("Data loss:", data_final.item())
print("Original qGGMRF prior loss:", prior_final.item())
print("Original MBIR objective (diagnostic):", total_final.item())
print("Final inner mismatch:", mismatch_history[-1])
print("Total inner Adam steps:", sum(inner_steps_history))

print(f"\nTotal DPGR optimization time: {total_time:.2f} seconds")
print(f"Total DPGR optimization time: {total_time / 60:.2f} minutes")
print(f"Average time per outer iteration: {time_per_iteration:.4f} seconds")
print(f"Cumulative denoiser time: {inner_seconds:.2f} seconds")
print(f"Denoiser fraction: {100 * inner_seconds / total_time:.1f}%")

# Save reconstruction and convergence history
np.save(os.path.join(OUT_DIR, "x_recon.npy"), x_recon)

np.savez(
    os.path.join(OUT_DIR, "convergence.npz"),
    total=np.array(total_history),
    data=np.array(data_history),
    prior=np.array(prior_history),
    rmse=np.array(rmse_history),
    inner_mismatch=np.array(mismatch_history),
    inner_steps=np.array(inner_steps_history)
)

np.savez(
    os.path.join(OUT_DIR, "timing.npz"),
    total_seconds=total_time,
    denoiser_seconds=inner_seconds,
    outer_iterations=OUTER_ITERS,
    total_inner_steps=sum(inner_steps_history)
)

# Save DPGR reconstruction
plt.figure(figsize=(6, 5))
plt.imshow(x_recon, cmap="gray", vmin=0, vmax=1)
plt.colorbar()
plt.title(
    f"DPGR + qGGMRF\n"
    f"$\\sigma_x$ = {SIGMA_X}, RMSE = {rmse_final.item():.5f}"
)
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "dpgr_reconstruction.png"), dpi=200)
plt.show()
plt.close()

# Save ground truth
plt.figure(figsize=(6, 5))
plt.imshow(x_true_np, cmap="gray", vmin=0, vmax=1)
plt.colorbar()
plt.title("TomoBank Ground Truth")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ground_truth.png"), dpi=200)
plt.show()
plt.close()

# Save absolute reconstruction error
absolute_error = np.abs(x_recon - x_true_np)

plt.figure(figsize=(6, 5))
plt.imshow(absolute_error, cmap="hot", vmin=0)
plt.colorbar(label="Absolute Error")
plt.title("DPGR Reconstruction Absolute Error")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "absolute_error.png"), dpi=200)
plt.show()
plt.close()

# Plot RMSE
plt.figure(figsize=(7, 5))
plt.plot(rmse_history)
plt.xlabel("DPGR iteration")
plt.ylabel("RMSE")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "rmse.png"), dpi=200)
plt.show()
plt.close()

# Plot original MBIR objective for comparison
plt.figure(figsize=(7, 5))
plt.semilogy(total_history, label="Total")
plt.semilogy(data_history, label="Data")
plt.semilogy(prior_history, label="qGGMRF")
plt.xlabel("DPGR iteration")
plt.ylabel("Original MBIR loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss.png"), dpi=200)
plt.show()
plt.close()

print("Results saved to:", OUT_DIR)
