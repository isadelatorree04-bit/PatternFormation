#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun  6 20:33:58 2026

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

def update(u,v,Du,Dv,F,k,dt):

    Lu = laplacian(u)
    Lv = laplacian(v)

    reaction_u = -u*v*v + F*(1-u)
    reaction_v = u*v*v - (F+k)*v

    u_new = u + dt*(Du*Lu + reaction_u)
    v_new = v + dt*(Dv*Lv + reaction_v)

    return u_new,v_new

# INICIALIZACIÓN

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

    return v

# GRAFICAR PATRONES TIPICOS

patterns = [

    ("Spots",
     0.022,
     0.060),

    ("Worms",
     0.030,
     0.060),

    ("Labyrinth",
     0.034,
     0.060),

    ("Localized",
     0.034,
     0.065)

]


fig,ax = plt.subplots(
    2,
    2,
    figsize=(14,10)
)

for idx,(name,F,k) in enumerate(patterns):

    print(f"Running {name}...")

    v = simulate(F,k)

    row = idx//2
    col = idx%2

    ax[row,col].imshow(
        v,
        cmap="inferno"
    )

    ax[row,col].set_title(
        f"{name}\nF={F}, k={k}"
    )

    ax[row,col].axis("off")

plt.suptitle(
    "Representative Gray-Scott Regimes",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    "patrones.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()