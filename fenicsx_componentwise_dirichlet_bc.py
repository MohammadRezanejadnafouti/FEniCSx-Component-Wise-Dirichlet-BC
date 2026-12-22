# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# FEniCSx: 2D linear elasticity with component-wise Dirichlet BCs      #
# Rectangular body under self-weight with constrained displacement    #
# Linear triangular elements and PyVista deformation visualization    #
# Adapted from J. S. Dokken, Component-wise Dirichlet BC               #
# https://jsdokken.com/dolfinx-tutorial/v0.10/chapter3/component_bc.html
# Source license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
# Changes: variable naming, equivalent weak form, and off-screen plot.
# -------------------------------------------------------------------- #

import pyvista
pyvista.OFF_SCREEN = True
import numpy as np
from mpi4py import MPI
from ufl import (
    Identity,
    Measure,
    TestFunction,
    TrialFunction,
    dot,
    dx,
    inner,
    grad,
    nabla_div,
    sym,
)
from dolfinx import default_scalar_type
from dolfinx.mesh import CellType, create_rectangle, locate_entities_boundary
from dolfinx.fem.petsc import LinearProblem
from dolfinx.fem import (
    Constant,
    dirichletbc,
    functionspace,
    locate_dofs_geometrical,
    locate_dofs_topological,
    assemble_scalar,
)
from dolfinx.plot import vtk_mesh

L = 1
H = 1.3
lambda_ = 1.25
mu = 1
rho = 1
g = 1

mesh = create_rectangle(
     MPI.COMM_WORLD, np.array([[0,0], [L,H]]), [30,30] , cell_type=CellType.triangle
)
V = functionspace(mesh , ('Lagrange', 1, (mesh.geometry.dim,)))

def clamped_boundary(x):
    return np.isclose(x[1],0)
u_zero = np.zeros(mesh.geometry.dim, dtype=default_scalar_type)
dofs = locate_dofs_geometrical(V, clamped_boundary)
bc = dirichletbc(u_zero, dofs, V)

def right(x):
    return np.logical_and(np.isclose(x[0], L), x[1] < H)
boundary_facets = locate_entities_boundary(mesh, mesh.topology.dim-1, right)
boundary_dofs_x = locate_dofs_topological(
    V.sub(0), mesh.topology.dim-1, boundary_facets
)
bcx = dirichletbc(default_scalar_type(0), boundary_dofs_x, V.sub(0))

bcs=[bc, bcx]

T = Constant(mesh, default_scalar_type((0,0)))
ds = Measure('ds', domain=mesh)
def epsilon(u):
    return sym(grad(u))
def sigma(u):
    return lambda_ * nabla_div(u) * Identity(len(u)) + 2 * mu * epsilon(u)
u = TrialFunction(V)
w = TestFunction(V)
f = Constant(mesh, default_scalar_type((0, -rho * g)))
a = inner(epsilon(w), sigma(u)) * dx
L = inner(w, f) * dx + inner(w, T) * ds

problem = LinearProblem(
    a,
    L,
    bcs=bcs,
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="component_bc_",
)
uh = problem.solve()

p = pyvista.Plotter()
topology , cell_type, x = vtk_mesh(V)
grid = pyvista.UnstructuredGrid(topology , cell_type, x)

vals = np.zeros((x.shape[0], 3))
vals[:, :len(uh)] = uh.x.array.reshape((x.shape[0], len(uh)))
grid.point_data['u'] = vals
actor_0 = p.add_mesh(grid, style="wireframe", color="k")
warped = grid.warp_by_vector('u', factor=1.5)
actor_1 = p.add_mesh(warped, opacity=0.8)
p.view_xy()

if not pyvista.OFF_SCREEN:
    p.show()
else:
    fig_array = p.screenshot("component.png")
