# Improved Brain Storm Optimization (IBSO) for TSP

This repository provides the MATLAB implementation of the **Improved Brain Storm Optimization (IBSO)** algorithm for solving the Traveling Salesperson Problem (TSP) using 73-city coordinate data.

## Implementation Details & Academic Transparency
While the core framework strictly follows the IBSO theory (sine chaos initialization, K-means clustering, cluster center variation, and dynamic probability threshold $Q_1(I_c)$), this engineering implementation incorporates specific **decoding and adaptation operators** for discrete TSP mapping:
* **Canonicalization (`canonicalize_route`):** Standardizes cyclic routes to ensure identical paths share a unique array representation, stabilizing K-means clustering.
* **Chaotic Reassignment (`chaos_vals`):** Reassigns chaotic values during reverse mapping to prevent population coordinate collapse caused by late-stage Gaussian step-size decay ($\xi$).
* **Circular Shift (`circshift`):** Rotates route arrays randomly before 2-opt refinement to eliminate boundary search blind spots.

## Key Features
* **Core Framework:** Implements standard IBSO mechanisms including dynamic thresholding and Gaussian perturbation.
* **Local Optimization:** Integrated single-pass 2-opt local search.
* **Robustness:** Optimized to stably converge toward near-optimal path lengths (approx. 5830).

## Usage
1. Run `IBSO.m` in MATLAB to execute multiple independent runs, view statistical results, and generate convergence and route plots.
