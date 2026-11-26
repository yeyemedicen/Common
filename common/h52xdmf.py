''' Convert legacy FEniCS (dolfin 2019) HDF5 meshes with facet boundary
markers into DOLFINx-readable XDMF.

Each output is a single ``<out_stem>.xdmf`` + ``<out_stem>.h5`` pair holding
both the mesh and the facet meshtags (named ``"boundaries"``), so it can be
read directly by ``common.inout.read_mesh``.

The raw arrays are read directly with h5py (no legacy dolfin needed): an
intermediate meshio XDMF is built for the mesh and facets, those are read back
with DOLFINx, and the consolidated file is written.

Usage:
    python -m common.h52xdmf mesh.h5 [mesh_out]
    python -m common.h52xdmf a.h5 b.h5 c.h5      # <stem>_dolfinx for each

The legacy HDF5 layout expected:
    mesh/coordinates       (Nv, 3)  vertex coordinates
    mesh/topology          (Nc, 4)  tetrahedron connectivity
    boundaries/topology    (Nf, 3)  facet (triangle) connectivity
    boundaries/values      (Nf,)    facet markers
'''
import os
import sys
import tempfile

import numpy as np
import h5py
import meshio
from mpi4py import MPI
from dolfinx.io import XDMFFile


def convert(h5file, out_stem):
    ''' Convert a legacy dolfin HDF5 mesh into a DOLFINx XDMF/H5 pair.

    Args:
        h5file (str)    Path to the legacy ``.h5`` mesh file
        out_stem (str)  Output stem; writes ``<out_stem>.xdmf`` and
                        ``<out_stem>.h5``

    Returns:
        out_xdmf (str)  Path to the written XDMF file
        ft              dolfinx.mesh.MeshTags of facet markers ("boundaries")
    '''
    comm = MPI.COMM_WORLD

    # -- Read raw legacy-dolfin arrays ----------------------------------------
    with h5py.File(h5file, 'r') as h:
        points = h['mesh/coordinates'][:]                    # (Nv, 3)
        tets = h['mesh/topology'][:].astype(np.int64)        # (Nc, 4)
        tri = h['boundaries/topology'][:].astype(np.int64)   # (Nf, 3)
        vals = h['boundaries/values'][:].astype(np.int32)    # (Nf,)

    print('  points {}  tets {}  facets {}  markers {}'.format(
        points.shape, tets.shape, tri.shape, np.unique(vals)))

    tmpdir = tempfile.mkdtemp()
    mesh_xdmf = os.path.join(tmpdir, 'mesh.xdmf')
    facet_xdmf = os.path.join(tmpdir, 'facets.xdmf')

    # -- Intermediate meshio XDMF (mesh + facets share the same points) -------
    meshio.write(
        mesh_xdmf,
        meshio.Mesh(points=points, cells=[('tetra', tets)]))
    meshio.write(
        facet_xdmf,
        meshio.Mesh(points=points, cells=[('triangle', tri)],
                    cell_data={'boundaries': [vals]}))

    # -- Read into DOLFINx ----------------------------------------------------
    with XDMFFile(comm, mesh_xdmf, 'r') as xf:
        mesh = xf.read_mesh(name='Grid')
    mesh.topology.create_connectivity(mesh.topology.dim - 1,
                                      mesh.topology.dim)
    with XDMFFile(comm, facet_xdmf, 'r') as xf:
        ft = xf.read_meshtags(mesh, name='Grid')
    ft.name = 'boundaries'

    # -- Write consolidated DOLFINx XDMF (mesh + boundaries in one file) ------
    out_xdmf = out_stem + '.xdmf'
    with XDMFFile(comm, out_xdmf, 'w') as xf:
        xf.write_mesh(mesh)
        xf.write_meshtags(
            ft, mesh.geometry,
            geometry_xpath="/Xdmf/Domain/Grid[@Name='mesh']/Geometry")

    return out_xdmf, ft


def _main(argv):
    if not argv:
        print(__doc__)
        return 1

    # Single-file form with explicit output stem:  h5file [out_stem]
    if len(argv) == 2 and not argv[1].endswith('.h5'):
        h5file, out_stem = argv
        print('Converting', h5file, '->', out_stem + '.{xdmf,h5}')
        out_xdmf, _ = convert(h5file, out_stem)
        print('  wrote', out_xdmf)
        return 0

    # One or more .h5 files -> <stem>_dolfinx for each
    for h5file in argv:
        out_stem = h5file[:-3] + '_dolfinx' if h5file.endswith('.h5') \
            else h5file + '_dolfinx'
        print('Converting', h5file, '->', out_stem + '.{xdmf,h5}')
        out_xdmf, _ = convert(h5file, out_stem)
        print('  wrote', out_xdmf)
    return 0


if __name__ == '__main__':
    sys.exit(_main(sys.argv[1:]))
