"""Compile the C++ sources once per process into private temporary storage."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


@lru_cache(None)
def library(name):
    source = Path(__file__).with_name(name + '.cpp')
    with TemporaryDirectory() as tmp:
        out = Path(tmp)/(name + '.so')
        subprocess.run(['g++', '-O3', '-std=c++17', '-fPIC', '-shared', '-fopenmp',
                        str(source), '-o', str(out)], check=True)
        return ct.CDLL(str(out))
