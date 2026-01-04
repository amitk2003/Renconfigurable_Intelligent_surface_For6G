import numpy as np
import matplotlib.pyplot as plt

ph_values = np.array([0, np.pi/2, np.pi/4])
shi_values=np.array([0, np.pi/4, np.pi/2])
h_mag = np.array([1, 4, 9])
f_mag=np.array([2,5,10]);

# Compute complex numbers
complex_val1 = h_mag * np.exp(1j * ph_values)
complex_val2= f_mag * np.exp(1j * shi_values);
complex_res=complex_val1*complex_val2;

# Plot real vs imaginary
plt.plot(complex_res.real, complex_res.imag, marker='o')
plt.xlabel("Real Part")
plt.ylabel("Imaginary Part")
plt.title("Complex Plot of h_mag * exp(j*phi)")
plt.grid(True)
plt.axis('equal')
plt.show()
