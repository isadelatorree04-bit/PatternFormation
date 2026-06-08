#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun  6 20:26:35 2026

@author: isadelatorre
"""

import numpy as np
import matplotlib.pyplot as plt

# PARÁMETROS

N = 150

Du = 0.16
Dv = 0.08

F = 0.034
k = 0.060

dt = 1
steps = 8000

np.random.seed(42)

# LAPLACIANO

def laplacian(A):

    return (
        np.roll(A,1,axis=0)
        + np.roll(A,-1,axis=0)
        + np.roll(A,1,axis=1)
        + np.roll(A,-1,axis=1)
        - 4*A
    )

# UPDATE

def update(u,v,Du,Dv,F,k,dt):

    Lu = laplacian(u)
    Lv = laplacian(v)

    reaction_u = -u*v*v + F*(1-u)
    reaction_v = u*v*v - (F+k)*v

    u_new = u + dt*(Du*Lu + reaction_u)
    v_new = v + dt*(Dv*Lv + reaction_v)

    return u_new,v_new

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

# SIMULACION

u,v = initialize(N)

snapshot_times = [
    0,
    100,
    500,
    1000,
    3000,
    8000
]

snapshots = {}

snapshots[0] = v.copy()

for t in range(1, steps+1):

    u,v = update(
        u,v,
        Du,Dv,
        F,k,
        dt
    )

    if t in snapshot_times:

        snapshots[t] = v.copy()


fig,ax = plt.subplots(
    2,
    3,
    figsize=(12,8)
)

for i,time in enumerate(snapshot_times):

    row = i//3
    col = i%3

    ax[row,col].imshow(
        snapshots[time],
        cmap="inferno"
    )

    ax[row,col].set_title(
        f"t = {time}"
    )

    ax[row,col].axis("off")

plt.suptitle(
    f"Temporal Evolution of the Gray-Scott Model\nF={F}, k={k}",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "evolution_labyrinth.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()