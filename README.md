# Improved Brain Storm Optimization (IBSO) for TSP

This repository provides the MATLAB implementation of the **Improved Brain Storm Optimization (IBSO)** algorithm for solving the Traveling Salesman Problem (TSP) using PCB dispensing target coordinate data (supporting both **Board 1 (53 points)** and **Board 2 (73 points)**).

## Implementation Details & Academic Transparency

While the core framework strictly follows the IBSO theory (sine chaos initialization, K-means clustering, cluster center variation, and dynamic probability threshold $Q_1(I_c)$), this engineering implementation incorporates specific **decoding and adaptation operators** for discrete TSP mapping:

* **Canonicalization (`canonicalize_route`):** Standardizes cyclic routes to ensure identical paths share a unique array representation, stabilizing K-means clustering.
* **Chaotic Reassignment (`chaos_vals`):** Reassigns chaotic values during reverse mapping to prevent population coordinate collapse caused by late-stage Gaussian step-size decay ($\xi$).
* **Circular Shift (`circshift`):** Rotates route arrays randomly before 2-opt refinement to eliminate boundary search blind spots.

## Key Features

* **Core Framework:** Implements standard IBSO mechanisms including dynamic thresholding and Gaussian perturbation.
* **Local Optimization:** Integrated single-pass 2-opt local search.
* **Robustness:** Optimized to stably converge toward near-optimal path lengths for multiple PCB test cases.

## Usage

1. Run `IBSO_board1.m` in MATLAB to execute path planning for **Board 1 (53 points)**.
2. Run `IBSO_board2.m` in MATLAB to execute path planning for **Board 2 (73 points)**.
3. Each script will perform multiple independent runs, output statistical results (Best, Worst, Mean, Std in mm), and generate convergence curves and optimal path plots.
