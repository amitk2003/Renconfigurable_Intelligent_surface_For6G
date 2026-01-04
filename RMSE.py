import numpy as np
import matplotlib.pyplot as plt

phi = np.array([0, 2*np.pi/3, 4*np.pi/3])  # measurement phases
L = len(phi)
M = 200  # reduced Monte Carlo trials
theta_vals = np.linspace(0, 2*np.pi, 50)  # fewer theta points for speed
SNR_dBs = [-10, 0, 10, 20]

def compute_rmse(z_mag, snr_db):
    rmse_linear = []
    rmse_ml = []

    snr_linear = 10 ** (snr_db / 10)
    sigma2 = (1 + z_mag**2) / (2 * snr_linear)
    sigma = np.sqrt(sigma2)

    A = np.vstack([np.ones(L), np.cos(phi), np.sin(phi)]).T
    A_pinv = np.linalg.pinv(A)

    for theta in theta_vals:
        z0 = 1
        z = z_mag * np.exp(-1j * theta)

        theta_est_lin = []
        theta_est_ml = []

        for _ in range(M):
            noise = sigma * (np.random.randn(L) + 1j * np.random.randn(L)) / np.sqrt(2)
            y = np.abs(z0 + z * np.exp(1j * phi) + noise) ** 2

            # Linear estimate
            x_hat = A_pinv @ y
            theta_hat_lin = np.angle(x_hat[1] + 1j * x_hat[2])
            theta_est_lin.append(theta_hat_lin)

            # ML estimate via 60-point coarse grid search (faster)
            grid = np.linspace(-np.pi, np.pi, 60)
            scores = np.array([
                np.sum(np.abs(z0 + z * np.exp(1j * (phi + g)))**2)
                for g in grid
            ])
            theta_hat_ml = grid[np.argmax(scores)]
            theta_est_ml.append(theta_hat_ml)

        # Unwrap estimation errors
        theta = np.angle(np.exp(1j * theta))  # wrap to [-π, π]
        err_lin = np.angle(np.exp(1j * (np.array(theta_est_lin) - theta)))
        err_ml = np.angle(np.exp(1j * (np.array(theta_est_ml) - theta)))

        rmse_linear.append(np.sqrt(np.mean(err_lin**2)))
        rmse_ml.append(np.sqrt(np.mean(err_ml**2)))

    return rmse_linear, rmse_ml

def plot_figure(z_vals, title):
    plt.figure(figsize=(15, 4))
    for i, z in enumerate(z_vals):
        plt.subplot(1, len(z_vals), i+1)
        for snr_db in SNR_dBs:
            rmse_lin, rmse_ml = compute_rmse(z, snr_db)
            plt.plot(theta_vals, rmse_lin, label=f'Linear {snr_db}dB')
            plt.plot(theta_vals, rmse_ml, '--', label=f'ML {snr_db}dB')
        plt.title(f"|z| = {z}")
        plt.xlabel("True θ (rad)")
        plt.ylabel("RMSE of θ̂ (rad)")
        plt.legend()
        plt.grid(True)
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

# Generate each sub-figure

print("Generating Figure 3a...")
plot_figure([1], "Figure 3a: RMSE vs θ (|z| = 1)")

print("Generating Figure 3b...")
plot_figure([1/3, 3], "Figure 3b: RMSE vs θ (|z| = 1/3 and 3)")

print("Generating Figure 3c...")
plot_figure([0.1, 10], "Figure 3c: RMSE vs θ (|z| = 0.1 and 10)")
