# FEniCSx-Component-Wise-Dirichlet-BC
Two-dimensional linear elasticity analysis using FEniCSx with component-wise Dirichlet boundary conditions, vector-valued finite elements, gravitational loading, and PyVista deformation visualization.

# FEniCSx Component-Wise Dirichlet Boundary Conditions

## Overview

Two-dimensional linear elastic finite element analysis of a rectangular body subjected to gravitational loading, demonstrating component-wise Dirichlet boundary conditions using FEniCSx.

The implementation is adapted from the FEniCSx tutorial.

## Problem Definition

- Two-dimensional rectangular domain
- Width: L = 1.0
- Height: H = 1.3
- Lamé parameters: lambda = 1.25, mu = 1.0
- Density: rho = 1.0
- Gravitational acceleration: g = 1.0

## Boundary Conditions

- Bottom boundary: zero horizontal and vertical displacement
- Selected right boundary facets: zero horizontal displacement
- Zero prescribed traction on the remaining unconstrained boundaries

## Numerical Implementation

- Two-dimensional linear elasticity
- Small-strain formulation
- First-order triangular finite elements
- Vector-valued displacement function space
- Component-wise boundary conditions using vector subspaces
- Geometrical and topological identification of boundary degrees of freedom
- UFL variational formulation
- PETSc linear solver with LU factorization

## Visualization

- Initial finite element mesh
- Deformed configuration
- PyVista visualization
- Displacement magnification factor: 1.5

## Dependencies

- FEniCSx (DOLFINx)
- UFL
- NumPy
- MPI4Py
- PETSc
- PyVista

## Usage

Run the script in a configured FEniCSx environment:

```bash
python fenicsx_componentwise_dirichlet_bc.py
```

## Simulation Results

### Initial and Deformed Configurations

![Component-Wise Boundary Conditions](component.png)

## References

Dokken, J. S.
Component-wise Dirichlet BC.
The FEniCSx Tutorial.

https://jsdokken.com/dolfinx-tutorial/v0.10/chapter3/component_bc.html

Original tutorial license: CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
mxr861@case.edu
