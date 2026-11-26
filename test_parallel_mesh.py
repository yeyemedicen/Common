"""
Minimal parallel FEniCS test: read mesh, assemble and solve Poisson.

Usage:
    mpirun -n 2 python test_parallel_mesh.py path/to/mesh.xdmf

Boundary condition: u = 0 on tag 1 (walls).
If the mesh has no tag-1 boundary the problem is still assembled —
you will just get a singular system warning, which is fine for the test.
"""

import sys
import numpy as np
from dolfin import (
    FunctionSpace, TrialFunction, TestFunction, Function,
    Measure, Constant, DirichletBC,
    inner, grad, assemble, solve,
)
from mpi4py import MPI

sys.path.insert(0, '/Users/yeye/Common')
from common.inout import read_mesh_old

comm  = MPI.COMM_WORLD
rank  = comm.rank
nproc = comm.size

mesh_file = sys.argv[1] if len(sys.argv) > 1 else 'mesh.xdmf'

# ── 1. Read mesh ──────────────────────────────────────────────────────────────
if rank == 0:
    print(f'\nReading: {mesh_file}  ({nproc} processes)')

mesh, subdomains, boundaries = read_mesh_old(mesh_file)

n_cells_local  = mesh.num_cells()
n_cells_global = comm.allreduce(n_cells_local, op=MPI.SUM)

# MeshFunction.array() is rank-local: different ranks may hold different tag
# subsets.  Gather globally so every rank has the same tag list — required
# because assemble() is collective and must be called the same number of
# times on every rank.
def _global_tags(mf):
    local = np.unique(mf.array()).astype(np.int64)
    return np.unique(np.concatenate(comm.allgather(local)))

sub_tags = _global_tags(subdomains)
bnd_tags = _global_tags(boundaries)

if rank == 0:
    print(f'  global cells    : {n_cells_global}')
    print(f'  subdomain tags  : {sub_tags.tolist()}')
    print(f'  boundary tags   : {bnd_tags.tolist()}')
else:
    print(f'  rank {rank}: {n_cells_local} local cells')

# ── 2. Function space & measures ──────────────────────────────────────────────
V  = FunctionSpace(mesh, 'CG', 1)
dx = Measure('dx', domain=mesh, subdomain_data=subdomains)
ds = Measure('ds', domain=mesh, subdomain_data=boundaries)

if rank == 0:
    print(f'  global dofs     : {V.dim()}')

# ── 3. Poisson: -Δu = 1, u = 0 on tag-1 entities ────────────────────────────
# For 3D surface meshes MeasureIt writes triangle patches → subdomains/dx(tag).
# For 2D meshes MeasureIt writes edge labels → boundaries/ds(tag).
u, v = TrialFunction(V), TestFunction(V)
a = inner(grad(u), grad(v)) * dx
L = Constant(1.0) * v * dx

bcs = []
if 1 in bnd_tags:
    bcs.append(DirichletBC(V, Constant(0.0), boundaries, 1))

# ── 4. Assemble ───────────────────────────────────────────────────────────────
A = assemble(a)
b = assemble(L)
for bc in bcs:
    bc.apply(A, b)

b_norm = b.norm('l2')   # collective — must be called by all ranks
if rank == 0:
    print(f'\nAssembly OK')
    print(f'  A size : {A.size(0)} x {A.size(1)}')
    print(f'  b norm : {b_norm:.6g}')

# ── 5. Solve ──────────────────────────────────────────────────────────────────
u_h = Function(V)
solve(A, u_h.vector(), b, 'gmres', 'hypre_amg')

u_norm = u_h.vector().norm('l2')
if rank == 0:
    print(f'  u norm : {u_norm:.6g}')
    print('\nPASSED\n')
