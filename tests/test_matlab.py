"""Run the MATLAB listings in matlab/ with GNU Octave (skipped when octave is not on the PATH).

Run from the repository root:  python -m pytest tests
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
OCTAVE = shutil.which("octave")
pytestmark = pytest.mark.skipif(OCTAVE is None, reason="GNU Octave is not installed")


def _octave(code, cwd):
    out = subprocess.run([OCTAVE, "--no-gui", "--quiet", "--eval", code], cwd=cwd,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_dlt_and_ppp_residual_noise_free():
    out = _octave("check_matlab_listings", REPO_ROOT / "tests" / "octave")
    values = {k: float(v) for k, v in re.findall(r"^(\w+) (\S+)$", out, re.M)}
    assert values["dlt_error"] < 1e-12
    assert values["ppp_true"] < 1e-12
    assert values["ppp_dlt"] < 1e-12


def test_example1_perfect_lines():
    out = _octave("example1_perfect_lines", REPO_ROOT / "matlab")
    err = float(re.search(r"Relative error:\s*(\S+)", out).group(1))
    assert err < 1e-12  # Listing 7 prints 1.05e-15


def test_example2_refinement_improves():
    out = _octave("example2_noisy_lines", REPO_ROOT / "matlab")
    lin = float(re.search(r"Linear estimation error:\s*(\S+)", out).group(1))
    ref = float(re.search(r"Refined estimation error:\s*(\S+)", out).group(1))
    assert ref < lin
