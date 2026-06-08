#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun  6 20:15:09 2026

@author: isadelatorre
"""

import numpy as np
import matplotlib.pyplot as plt

# PARÁMETROS GENERALES

N = 150
Du = 0.16
Dv = 0.08

dt = 1.0
steps = 8000

np.random.seed(42)

# LAPLACIANO

def laplacian(A):

    return (
        np.roll(A, 1, axis=0)
        + np.roll(A, -1, axis=0)
        + np.roll(A, 1, axis=1)
        + np.roll(A, -1, axis=1)
        - 4*A
    )


# GRAY-SCOTT

def update(u, v, Du, Dv, F, k, dt):

    Lu = laplacian(u)
    Lv = laplacian(v)

    reaction_u = -u*v*v + F*(1-u)
    reaction_v = u*v*v - (F+k)*v

    u_new = u + dt*(Du*Lu + reaction_u)
    v_new = v + dt*(Dv*Lv + reaction_v)

    return u_new, v_new

# CONDICIONES INICIALES

def initialize(N):

    u = np.ones((N,N))
    v = np.zeros((N,N))

    c = N//2
    r = 15

    u[c-r:c+r,c-r:c+r] = (
        0.50
        + 0.05*np.random.random((2*r,2*r))
    )

    v[c-r:c+r,c-r:c+r] = (
        0.25
        + 0.05*np.random.random((2*r,2*r))
    )

    return u,v

# SIMULACIÓN

def simulate(F,k):

    u,v = initialize(N)

    for _ in range(steps):

        u,v = update(
            u,v,
            Du,Dv,
            F,k,
            dt
        )

    return u,v

# ESPACIO DE PARÁMETROS

F_values = [
    0.018,
    0.022,
    0.026,
    0.030,
    0.034
]

k_values = [
    0.050,
    0.055,
    0.060,
    0.065
]

# MAPA DE PARÁMETROS

fig, ax = plt.subplots(
    len(F_values),
    len(k_values),
    figsize=(12,15)
)

for i,F in enumerate(F_values):

    for j,k in enumerate(k_values):

        print(
            f"Running F={F} k={k}"
        )

        u,v = simulate(F,k)

        ax[i,j].imshow(
            v,
            cmap="inferno"
        )

        ax[i,j].set_title(
            f"F={F}\nk={k}",
            fontsize=10
        )

        ax[i,j].axis("off")

plt.suptitle(
    "Gray-Scott Parameter Space Exploration",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    "parameter_map.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()