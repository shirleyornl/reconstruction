
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A_PATH = "A_parallel_params.npz"
X_PATH = "phantom_00008_groundtruth.npy"
Y_PATH = "phantom_00008_sinogram.npy"
W_PATH = "phantom_00008_weights.npy"
OUT_DIR = "08_recon_admm_results"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# Reconstruction parameters.
ADMM_ITERS = 100
RHO_ADMM = 500.0
CG_ITERS = 10
Z_ITERS = 70
Z_LR = 0.01
ABS_TOL = 1e-4
REL_TOL = 1e-3

# qGGMRF parameters.
SIGMA_X = 0.02
P = 2.0
Q = 1.2
T = 1.0

print("PyTorch:", torch.__version__)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# Load the sparse system matrix.
A = np.load(A_PATH)
row_idx = torch.tensor(A["row_idx_all"], dtype=torch.long, device=device)
col_idx = torch.tensor(A["col_idx_all"], dtype=torch.long, device=device)
aval = torch.tensor(A["val_all"], dtype=DTYPE, device=device)
Nx = int(A["Nx"])
Ny = int(A["Ny"])
V = int(A["NViews"])
C = int(A["NChannels"])

# Load the same data used in ML and direct qGGMRF-MBIR.
x_true = torch.tensor(np.load(X_PATH), dtype=DTYPE, device=device)
y = torch.tensor(np.load(Y_PATH), dtype=DTYPE, device=device)
weights = torch.tensor(np.load(W_PATH), dtype=DTYPE, device=device)

assert x_true.shape == (Ny, Nx)
assert y.shape == (V, C)
assert weights.shape == y.shape
assert torch.all(torch.isfinite(weights) & (weights > 0))

# Check the scale of A^T W A to help choose the ADMM penalty rho.
# Each diagonal entry is sum_i W_i * A_ij^2.

diag_AtWA = torch.zeros(Nx * Ny, dtype=DTYPE, device=device)

diag_AtWA.index_add_(
    0,
    col_idx,
    weights.reshape(-1)[row_idx] * aval**2
)

print("\nA^T W A diagonal information:")
print("Minimum:", diag_AtWA.min().item())
print("Mean:", diag_AtWA.mean().item())
print("Maximum:", diag_AtWA.max().item())
print("Current ADMM rho:", RHO_ADMM)

# Forward projection y = Ax.
def forward_model(x):
    x_flat = x.reshape(-1)
    y_flat = torch.zeros(V * C, dtype=DTYPE, device=device)
    y_flat.index_add_(0, row_idx, aval * x_flat[col_idx])
    return y_flat.reshape(V, C)

# Backprojection x = A^T y.
def adjoint_operation(y_in):
    y_flat = y_in.reshape(-1)
    x_flat = torch.zeros(Nx * Ny, dtype=DTYPE, device=device)
    x_flat.index_add_(0, col_idx, aval * y_flat[row_idx])
    return x_flat.reshape(Ny, Nx)

# qGGMRF regularization energy.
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

    return 0.28 * rho(dx).sum() + 0.28 * rho(dy).sum() + 0.22 * rho(d1).sum() + 0.22 * rho(d2).sum()

# Weighted data fidelity f(x) = 0.5 * (Ax-y)^T W (Ax-y).
def data_fidelity(x):
    residual = forward_model(x) - y
    return 0.5 * torch.sum(weights * residual**2)

# Matrix operator M = A^T W A + rho I.
def apply_M(x):
    return adjoint_operation(weights * forward_model(x)) + RHO_ADMM * x

# Run a fixed number of CG iterations for the x-subproblem.
def conjugate_gradient(b, x_init):
    x = x_init.clone()
    r = b - apply_M(x)
    p = r.clone()
    rs_old = torch.sum(r * r)

    for _ in range(CG_ITERS):
        Mp = apply_M(p)
        denom = torch.sum(p * Mp)

        if denom.item() <= 1e-30:
            break

        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Mp
        rs_new = torch.sum(r * r)

        if torch.sqrt(rs_new).item() < 1e-12:
            break

        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return x

# Run a fixed number of Adam iterations for the z-subproblem.
def solve_z_subproblem(r, z_init):
    z = z_init.detach().clone().clamp(min=0.0).requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=Z_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Z_ITERS, eta_min=1e-4)
    for _ in range(Z_ITERS):
        optimizer.zero_grad()
        loss = qggmrf_prior(z) + 0.5 * RHO_ADMM * torch.sum((z - r)**2)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            z.clamp_(min=0.0)
        scheduler.step()

    return z.detach()

# Evaluate the original MBIR objective.
def evaluate_objective(x):
    data_loss = data_fidelity(x)
    prior_loss = qggmrf_prior(x)
    return data_loss + prior_loss, data_loss, prior_loss

# Initialize ADMM variables.
with torch.no_grad():
    x0 = torch.clamp(adjoint_operation(y), min=0.0)
    x = x0.clone()
    z = x0.clone()
    u = torch.zeros_like(x0)
    ATWy = adjoint_operation(weights * y)

total_history = []
data_history = []
prior_history = []
rmse_history = []
primal_history = []
dual_history = []

# Start measuring ADMM optimization time.
if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.perf_counter()
# Outer ADMM loop.
for k in range(1, ADMM_ITERS + 1):
    z_old = z.clone()

    # x-update: 10 CG iterations.
    with torch.no_grad():
        b = ATWy + RHO_ADMM * (z - u)
        x = conjugate_gradient(b, x)

    # z-update: 10 Adam iterations.
    z = solve_z_subproblem(x + u, z_old)

    # Dual update: encourage x and z to agree.
    with torch.no_grad():
        u = u + x - z
        primal = torch.norm(x - z)
        dual = RHO_ADMM * torch.norm(z - z_old)
        n = x.numel()
        eps_primal = np.sqrt(n) * ABS_TOL + REL_TOL * max(torch.norm(x).item(), torch.norm(z).item())
        eps_dual = np.sqrt(n) * ABS_TOL + REL_TOL * torch.norm(RHO_ADMM * u).item()
        total, data, prior = evaluate_objective(z)
        rmse = torch.sqrt(torch.mean((z - x_true)**2))

    total_history.append(total.item())
    data_history.append(data.item())
    prior_history.append(prior.item())
    rmse_history.append(rmse.item())
    primal_history.append(primal.item())
    dual_history.append(dual.item())

    if k == 1 or k % 5 == 0:
        print(f"ADMM {k}/{ADMM_ITERS} | Total {total.item():.6e} | Data {data.item():.6e} | Prior {prior.item():.6e} | Primal {primal.item():.3e} | Dual {dual.item():.3e} | RMSE {rmse.item():.6f}", flush=True)

    if primal.item() <= eps_primal and dual.item() <= eps_dual:
        print(f"ADMM converged at iteration {k}", flush=True)
        break
# Wait for all GPU calculations to finish.
if torch.cuda.is_available():
    torch.cuda.synchronize()

end_time = time.perf_counter()

# Calculate ADMM optimization time.
total_time = end_time - start_time
time_per_iteration = total_time / k

print(f"\nTotal ADMM optimization time: {total_time:.2f} seconds")
print(f"Total ADMM optimization time: {total_time / 60:.2f} minutes")
print(f"Average time per ADMM iteration: {time_per_iteration:.4f} seconds")
print(f"Completed ADMM iterations: {k}")
# Use z as the final nonnegative reconstructed image.
x_recon = z.detach().cpu().numpy()
x_true_np = x_true.detach().cpu().numpy()

with torch.no_grad():
    total_final, data_final, prior_final = evaluate_objective(z)
    rmse_final = torch.sqrt(torch.mean((z - x_true)**2))
    relative_rmse = torch.norm(z - x_true) / torch.norm(x_true)
    relative_sino_error = torch.norm(forward_model(z) - y) / torch.norm(y)

print("\nFinal ADMM results:")
print("Outer iterations:", k)
print("RMSE:", rmse_final.item())
print("Relative image RMSE:", relative_rmse.item())
print("Relative sinogram error:", relative_sino_error.item())
print("Data loss:", data_final.item())
print("Prior loss:", prior_final.item())
print("Total loss:", total_final.item())
print("Final ||x-z||:", torch.norm(x - z).item())

# Save reconstruction and convergence history.
np.save(os.path.join(OUT_DIR, "x_recon.npy"), x_recon)
np.savez(os.path.join(OUT_DIR, "convergence.npz"), total=np.array(total_history), data=np.array(data_history), prior=np.array(prior_history), rmse=np.array(rmse_history), primal=np.array(primal_history), dual=np.array(dual_history))

# Save ADMM reconstruction as a separate figure.
plt.figure(figsize=(6, 5))
plt.imshow(x_recon, cmap="gray", vmin=0, vmax=1)
plt.colorbar()
plt.title(
    f"ADMM + qGGMRF\n"
    f"$\\sigma_x$ = {SIGMA_X}, RMSE = {rmse_final.item():.5f}"
)
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "admm_reconstruction.png"), dpi=200)
plt.close()

# Save ground truth as a separate figure.
plt.figure(figsize=(6, 5))
plt.imshow(x_true_np, cmap="gray", vmin=0, vmax=1)
plt.colorbar()
plt.title("TomoBank Ground Truth")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ground_truth.png"), dpi=200)
plt.close()

# Save absolute reconstruction error as a separate figure.
absolute_error = np.abs(x_recon - x_true_np)

plt.figure(figsize=(6, 5))
plt.imshow(absolute_error, cmap="hot", vmin=0)
plt.colorbar(label="Absolute Error")
plt.title("ADMM Reconstruction Absolute Error")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "absolute_error.png"), dpi=200)
plt.close()

# Plot reconstruction RMSE.
plt.figure(figsize=(7, 5))
plt.plot(rmse_history)
plt.xlabel("ADMM iteration")
plt.ylabel("RMSE")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "rmse.png"), dpi=200)
plt.close()

# Plot ADMM primal and dual residuals.
plt.figure(figsize=(7, 5))
plt.semilogy(primal_history, label="Primal residual")
plt.semilogy(dual_history, label="Dual residual")
plt.xlabel("ADMM iteration")
plt.ylabel("Residual")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "admm_residuals.png"), dpi=200)
plt.close()

# Plot the original MBIR objective.
plt.figure(figsize=(7, 5))
plt.semilogy(total_history, label="Total")
plt.semilogy(data_history, label="Data")
plt.semilogy(prior_history, label="qGGMRF")
plt.xlabel("ADMM iteration")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss.png"), dpi=200)
plt.close()

print("Results saved to:", OUT_DIR)
