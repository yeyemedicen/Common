'''Common: shared I/O and utilities of the DOLFINx solvers (NSx, Hyperelasticity, JellyFSI).

    pip install git+https://github.com/yeyemedicen/Common.git      # or, from a clone:  pip install -e .
DOLFINx, mpi4py and petsc4py come from the conda environment, never from pip.
'''
import os
from setuptools import setup, find_packages

here = os.path.abspath(os.path.dirname(__file__))
about = {}
exec(open(os.path.join(here, 'common', '__init__.py')).read(), about)

setup(
    name='common',
    version=about['__version__'],
    packages=find_packages(include=['common', 'common.*']),
    description='Common functions for FEniCS based solvers',
    long_description=open(os.path.join(here, 'README.md'), encoding='utf-8').read(),
    long_description_content_type='text/markdown',
    author='David Nolte',
    author_email='dnolte@dim.uchile.cl',
    url='https://github.com/yeyemedicen/Common',
    license='MIT',
    python_requires='>=3.9',
    install_requires=['numpy', 'h5py', 'ruamel.yaml', 'GitPython'],

)
