"""Photon-Sim FastAPI backend package."""
import os

# With one thread per core, numpy and torch fight over them and training in the
# page runs many times slower. Read at import time, so it is set here.
os.environ.setdefault("OMP_NUM_THREADS", str(min(4, os.cpu_count() or 1)))
