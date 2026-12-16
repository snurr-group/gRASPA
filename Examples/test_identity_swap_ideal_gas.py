"""Checks the IdentitySwap-IdealGas example against its exact answer.

The example is a two-component ideal gas, so <N_c> = beta * f_c * V exactly
(see IdentitySwap-IdealGas/README.md). run_designated_folders.py runs the
example and writes its output.txt; the loading test is skipped only when that
file is absent. The parser itself is also exercised on the shipped
XeKr-Mixture output so that it stays in step with the output format.
"""
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "IdentitySwap-IdealGas")
OUTPUT = os.path.join(FOLDER, "output.txt")

# beta * f_c * V for the two components of IdentitySwap-IdealGas/simulation.input
EXACT_LOADING = {"A": 0.3, "B": 2.7}
# |<N_c> - B_c| must not exceed REL_TOLERANCE * B_c. With the 2,000,000 steps of
# the shipped input this is about six standard errors of either mean; the old
# pair-selection rule misses by about 30% (A) and 12% (B). The tolerance does
# not grow with the printed ErrorBar, so a short or noisy run cannot pass.
REL_TOLERANCE = 0.03

LOADING_HEADER = "BLOCK AVERAGES (LOADING: # MOLECULES)"
COMPONENT_LINE = re.compile(r"COMPONENT \[(\d+)\] \((.+)\)")
OVERALL_LINE = re.compile(r"Overall: Average:\s*([-+0-9.eE]+),\s*ErrorBar:\s*([-+0-9.eE]+)")
SWAP_LINE = re.compile(r"Identity Swap Performed, FROM \[(.+) \(\d+\)\] TO \[(.+) \(\d+\)\]: (\d+) \((\d+) Accepted\)")


def overall_loadings(text):
    """{component name: (average, error bar)} from the last loading block of a gRASPA output.

    Each component prints two 'Overall' lines (absolute loading, then excess
    loading); the first one is taken."""
    start = text.rfind(LOADING_HEADER)
    if start < 0:
        raise ValueError("no '%s' block in the output" % LOADING_HEADER)
    result = {}
    component = None
    for line in text[start + len(LOADING_HEADER):].splitlines():
        if "BLOCK AVERAGES" in line:   # the next kind of block average
            break
        m = COMPONENT_LINE.match(line.strip())
        if m:
            component = m.group(2)
            continue
        m = OVERALL_LINE.match(line.strip())
        if m and component is not None and component not in result:
            result[component] = (float(m.group(1)), float(m.group(2)))
    return result


def identity_swap_counts(text):
    """{(from name, to name): (attempts, accepted)} from the last statistics print of a gRASPA output."""
    result = {}
    for m in SWAP_LINE.finditer(text):
        result[(m.group(1), m.group(2))] = (int(m.group(3)), int(m.group(4)))
    return result


def test_loading_parser_on_shipped_xekr_output():
    with open(os.path.join(HERE, "XeKr-Mixture", "output.txt")) as f:
        text = f.read()
    loadings = overall_loadings(text)
    assert set(loadings) >= {"Kr", "Xe"}, loadings
    assert loadings["Xe"][0] > loadings["Kr"][0] > 0, loadings
    counts = identity_swap_counts(text)
    assert counts[("Kr", "Xe")][1] > 0 and counts[("Xe", "Kr")][1] > 0, counts


@pytest.mark.skipif(not os.path.exists(OUTPUT),
                    reason="IdentitySwap-IdealGas has not been run (no output.txt)")
def test_identity_swap_ideal_gas_loadings():
    with open(OUTPUT) as f:
        text = f.read()
    # Insertions and deletions alone give the exact loadings too, so the test
    # first makes sure that identity swaps were accepted in both directions.
    counts = identity_swap_counts(text)
    for pair in (("A", "B"), ("B", "A")):
        assert pair in counts and counts[pair][1] > 0, "no accepted identity swap %s -> %s in %s: %s" % (pair[0], pair[1], OUTPUT, counts)
    loadings = overall_loadings(text)
    for name, exact in EXACT_LOADING.items():
        assert name in loadings, "component %s not found in %s: %s" % (name, OUTPUT, sorted(loadings))
        mean, errorbar = loadings[name]
        tolerance = REL_TOLERANCE * exact
        print("IdentitySwap-IdealGas %s: <N> = %.5f +- %.5f, exact %.5f, tolerance %.5f"
              % (name, mean, errorbar, exact, tolerance))
        assert abs(mean - exact) <= tolerance, (
            "<N_%s> = %.5f differs from the exact %.5f by %.5f (tolerance %.5f); "
            "the pair selection or the count prefactor of the identity swap is biased "
            "(Rosenbluth weights are 1 in this example and are not tested by it)" % (name, mean, exact, abs(mean - exact), tolerance))
