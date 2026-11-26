"""
DOLFINx parallel mesh test: read mesh, verify tags, solve Poisson.

Usage:
    python test_parallel_mesh_dolfinx.py path/to/mesh.xdmf
    mpirun -n 2 python test_parallel_mesh_dolfinx.py path/to/mesh.xdmf
"""
import sys
import numpy as np
from mpi4py import MPI

sys.path.insert(0, '/Users/yeye/Common')
from common.inout import read_mesh

import dolfinx
import dolfinx.fem as fem
import dolfinx.fem.petsc as fem_petsc
import ufl

comm = MPI.COMM_WORLD
rank = comm.rank

mesh_file = sys.argv[1] if len(sys.argv) > 1 else 'mesh.xdmf'

if rank == 0:
    print(f'\nReading: {mesh_file}  ({comm.size} processes)')

mesh, subdomains, boundaries = read_mesh(mesh_file)

# ── 1. Mesh info ──────────────────────────────────────────────────────────────
dim = mesh.topology.dim
n_cells_global = mesh.topology.index_map(dim).size_global

# Gather tags globally — local .values only covers this rank's partition,
# so different ranks can have different subsets → collective deadlock if used raw.
def _global_tags(mt):
    if mt is None:
        return np.array([], dtype=np.int32)
    local = np.unique(mt.values).astype(np.int32)
    return np.unique(np.concatenate(comm.allgather(local)))

sub_tags = _global_tags(subdomains)
bnd_tags = _global_tags(boundaries)

if rank == 0:
    print(f'  topology dim  : {dim}')
    print(f'  global cells  : {n_cells_global}')
    print(f'  subdomain tags: {list(sub_tags)}')
    print(f'  boundary tags : {list(bnd_tags)}')

# ── 2. Function space ─────────────────────────────────────────────────────────
V = fem.functionspace(mesh, ("Lagrange", 1))
n_dofs = V.dofmap.index_map.size_global
if rank == 0:
    print(f'  global dofs   : {n_dofs}')

# ── 3. Measures ───────────────────────────────────────────────────────────────
dx = ufl.Measure('dx', domain=mesh,
                 subdomain_data=subdomains) if subdomains is not None else ufl.dx
ds = ufl.Measure('ds', domain=mesh,
                 subdomain_data=boundaries) if boundaries is not None else ufl.ds

# Report patch sizes (collective via allreduce inside assemble_scalar)
if rank == 0:
    print()
if boundaries is not None:
    for tag in bnd_tags:
        local = fem.assemble_scalar(fem.form(dolfinx.default_scalar_type(1) * ds(int(tag))))
        area = comm.allreduce(local, op=MPI.SUM)
        if rank == 0:
            print(f'  ds({tag}) = {area:.6g}')

# ── 4. Poisson: -Δu = 1, u = 0 on first boundary tag ────────────────────────
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = fem.Constant(mesh, dolfinx.default_scalar_type(1.0)) * v * ufl.dx

bcs = []
if boundaries is not None and len(bnd_tags) > 0:
    tag = int(bnd_tags[0])
    mesh.topology.create_connectivity(dim - 1, dim)
    facets = boundaries.find(tag)
    dofs = fem.locate_dofs_topological(V, dim - 1, facets)
    bcs.append(fem.dirichletbc(dolfinx.default_scalar_type(0.0), dofs, V))
    if rank == 0:
        print(f'\nDirichletBC on tag {tag}  ({len(facets)} facets)')

# ── 5. Solve ──────────────────────────────────────────────────────────────────
problem = fem_petsc.LinearProblem(
    a, L, bcs=bcs,
    petsc_options_prefix='poisson_',
    petsc_options={'ksp_type': 'gmres', 'pc_type': 'hypre',
                   'ksp_rtol': 1e-8},
)
uh = problem.solve()

# Norm (assemble_scalar is collective in DOLFINx)
norm_sq = fem.assemble_scalar(fem.form(ufl.inner(uh, uh) * ufl.dx))
norm = comm.allreduce(norm_sq, op=MPI.SUM) ** 0.5
if rank == 0:
    print(f'  u norm : {norm:.6g}')
    print('\nPASSED\n')
