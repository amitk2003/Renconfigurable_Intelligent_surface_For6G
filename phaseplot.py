import numpy as np
import matplotlib.pyplot as plt

# Define the fixed complex number z0
z0 = 1 + 1j

# Create a grid of complex numbers z = x + iy
x = np.linspace(-5, 5, 500)
y = np.linspace(-5, 5, 500)
X, Y = np.meshgrid(x, y)
Z = X + 1j * Y

# Avoid division by zero or undefined arg at origin
Z[np.isclose(Z, 0)] = 1e-10 + 1e-10j

# Compute arg(z0) - arg(z)
arg_diff = np.angle(z0) - np.angle(Z)

# Plot
plt.figure(figsize=(8, 6))
plt.contourf(X, Y, arg_diff, levels=100, cmap='twilight_shifted')
plt.colorbar(label='arg(z0) - arg(z)')
plt.title('Plot of arg(z0) - arg(z)')
plt.xlabel('Re(z)')
plt.ylabel('Im(z)')
plt.grid(True)
plt.axhline(0, color='gray', linewidth=0.5)
plt.axvline(0, color='gray', linewidth=0.5)
plt.gca().set_aspect('equal')
plt.show()
