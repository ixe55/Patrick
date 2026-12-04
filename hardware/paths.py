"""Make vision/ and sim/ importable whether you're in the repo layout or the loose-folder layout."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("../vision", "../sim/Mujoco sim", "../sim/patrick_sim", "../patrick_vision", "../patrick_sim"):
    full = os.path.normpath(os.path.join(HERE, p))
    if os.path.isdir(full) and full not in sys.path:
        sys.path.insert(0, full)


def sim_dir():
    for p in ("../sim/Mujoco sim", "../sim/patrick_sim", "../patrick_sim"):
        full = os.path.normpath(os.path.join(HERE, p))
        if os.path.isdir(full):
            return full
    raise FileNotFoundError("can't find the sim folder (sim/Mujoco sim)")
