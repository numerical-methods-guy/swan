"""Visualize a few tKdV dataset trajectories as spacetime heatmaps."""
import os
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def spec2phys(u_hat):
    """Convert spectral coefficients to physical space (matches TKdVSolver.spec2phys)."""
    J = u_hat.shape[-1]
    return torch.fft.ifft(u_hat * J, dim=-1).real


def load_trajectory(folder, ic_idx, max_steps=41):
    frames = []
    for t in range(max_steps):
        p = os.path.join(folder, f"{ic_idx}_{t}.pt")
        if not os.path.exists(p):
            break
        u_hat = torch.load(p, map_location="cpu")
        if u_hat.is_complex():
            u_hat = spec2phys(u_hat)
        frames.append(u_hat.numpy())
    return np.stack(frames, axis=0)  # (T, J)


def plot_spacetime(traj, ic_idx, dt, out_path):
    T, J = traj.shape
    t_arr = np.arange(T) * dt
    x_arr = np.linspace(0, 2 * np.pi, J, endpoint=False)
    vmax = np.abs(traj).max()

    fig, ax = plt.subplots(figsize=(8, 4))
    pcm = ax.imshow(
        traj.T, aspect="auto", origin="lower",
        extent=[t_arr[0], t_arr[-1], x_arr[0], x_arr[-1]],
        cmap="RdYlBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest",
    )
    ax.set_xlabel("time")
    ax.set_ylabel("x")
    ax.set_title(f"IC {ic_idx}  (T={T}, J={J})", fontsize=11, fontweight="bold")
    fig.colorbar(pcm, ax=ax, shrink=0.8, label="u(x,t)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--ic_indices", type=int, nargs="+", default=[0, 5, 10, 50, 100])
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--out_dir", default="./dataset_viz")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for ic in args.ic_indices:
        traj = load_trajectory(args.folder, ic)
        if traj.shape[0] == 0:
            print(f"IC {ic}: no files found, skipping")
            continue
        plot_spacetime(traj, ic, args.dt,
                       os.path.join(args.out_dir, f"ic{ic:03d}_spacetime.png"))


if __name__ == "__main__":
    main()
