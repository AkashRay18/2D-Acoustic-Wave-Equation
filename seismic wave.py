import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Domain and Grid Parameters
# -------------------------
Lx, Ly = 300, 300
dx = 1.0
dy = dx
nx, ny = int(Lx/dx), int(Ly/dy)
x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)

# Velocity model
c = np.ones((nx, ny)) * 500.0
c[0:100, :] = 2500.0  # Top layer faster

# CFL condition
CFL = 0.2
dt = CFL * dx / np.max(c)

# -------------------------
# Source Wavelet
# -------------------------
T = 5.0
nt = int(T / dt)
time = np.linspace(0, nt*dt, nt)
f = 15.0
T0 = 1.0/f
src = -8 * (time - T0) * f * np.exp(-((4*f)**2) * (time - T0)**2)

# -------------------------
# Absorbing Boundary (PML)
# -------------------------
PMLwidth = nx // 4
sigma = np.zeros((nx, ny))
sgmax = 500.0
m = 4
Labc = PMLwidth // 2

for i in range(Labc):
    s = sgmax * ((i+1)*dx/Labc)**m
    sigma[:, i] = s
    sigma[:, -i-1] = s
    sigma[i, :] = s
    sigma[-i-1, :] = s


p = np.zeros((nx, ny))
pold = np.zeros_like(p)
pnew = np.zeros_like(p)
d2px = np.zeros_like(p)
d2pz = np.zeros_like(p)

# -------------------------
# Time stepping
# -------------------------
for it in range(nt):
    # 4th order finite difference
    d2px[2:-2, :] = (-1/12)*p[4:, :] + (4/3)*p[3:-1, :] - (5/2)*p[2:-2, :] \
                    + (4/3)*p[1:-3, :] - (1/12)*p[0:-4, :]
    d2pz[:, 2:-2] = (-1/12)*p[:, 4:] + (4/3)*p[:, 3:-1] - (5/2)*p[:, 2:-2] \
                    + (4/3)*p[:, 1:-3] - (1/12)*p[:, 0:-4]
    
    d2px /= dx*dx
    d2pz /= dy*dy
    
    # Update wavefield
    t1 = (sigma*dt - 2) / (sigma*dt + 2)
    t2 = 4 / (sigma*dt + 2)
    t3 = (2*(c*dt)**2) / (sigma*dt + 2)
    pnew = t1*pold + t2*p + t3*(d2px + d2pz)
    
    # Add source
    if it < 60:
        pnew[70, 70] += src[it] / ((dx*dt)**2)
    
    # Shift fields
    pold, p = p, pnew.copy()
    
    # Visualization every 20 steps
    if it % 20 == 0:
        plt.figure(figsize=(6,6))
        plt.imshow(pnew.T, cmap='seismic', origin='lower')
        plt.title(f"Wavefield at step {it}")
        plt.colorbar(label="Amplitude")
        plt.pause(0.1)
        plt.close()

plt.show()
