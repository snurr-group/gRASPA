# CPU-only regression test for the minimum-image guard of issue 101 / pull request 102.
#
# A rigid molecule may be stored with its atoms in different periodic images (a
# "split" molecule: a restart file, a CIF framework component cut by a box face).
# Code that rotates the raw difference of two stored atom positions then rotates
# a lattice vector with it and deforms the molecule. PBC_Intra (VDW_Coulomb.cuh)
# removes the lattice vector first, and returns without touching the vector when
# there is none, so molecules stored in one piece are unchanged bit for bit.
#
# Two kinds of checks, neither needs a GPU or the CUDA toolkit:
#   1. PBC_Intra and PBC are cut out of the sources and compiled into a small
#      host program (g++), which tests them on random triclinic and cuboid cells.
#   2. The text of get_new_position (mc_utilities.h) and of
#      get_random_trial_orientation (mc_widom.h) is checked: no case of the move
#      switch falls through into the next one, and every difference of two stored
#      positions goes through PBC_Intra before it is used.
#
# Limits of the text checks: they see a difference written as "x = a - b" (or
# "x -= b") with b a stored position ("....pos[...]") in these two functions, and
# they ask for the guard in the very next statement. A difference taken through
# an alias, component by component, or in another function is not seen. The
# behaviour on a split molecule needs a GPU run and is not part of this test.

import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src_clean")

HARNESS = r"""
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#define __host__
#define __device__
struct double3 { double x, y, z; };

//PBC_INTRA//
//PBC//

static void invert(const double* m, double* inv)
{
  const double det = m[0]*(m[4]*m[8]-m[5]*m[7]) - m[1]*(m[3]*m[8]-m[5]*m[6]) + m[2]*(m[3]*m[7]-m[4]*m[6]);
  inv[0] =  (m[4]*m[8]-m[5]*m[7])/det; inv[1] = -(m[1]*m[8]-m[2]*m[7])/det; inv[2] =  (m[1]*m[5]-m[2]*m[4])/det;
  inv[3] = -(m[3]*m[8]-m[5]*m[6])/det; inv[4] =  (m[0]*m[8]-m[2]*m[6])/det; inv[5] = -(m[0]*m[5]-m[2]*m[3])/det;
  inv[6] =  (m[3]*m[7]-m[4]*m[6])/det; inv[7] = -(m[0]*m[7]-m[1]*m[6])/det; inv[8] =  (m[0]*m[4]-m[1]*m[3])/det;
}

int main()
{
  std::mt19937_64 gen(20261201);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);
  const double degree = std::acos(-1.0) / 180.0;
  long cells = 0, triclinic = 0, vectors = 0, changed = 0, shifted_not_recovered = 0, differs_from_pbc = 0;
  double worst_recovery = 0.0, worst_against_pbc = 0.0;
  while(cells < 300)
  {
    const bool cuboid = (cells % 4 == 3);
    const double a = 12.0 + 28.0*uniform(gen), b = 12.0 + 28.0*uniform(gen), c = 12.0 + 28.0*uniform(gen);
    const double alpha = cuboid ? 90.0 : 55.0 + 70.0*uniform(gen);
    const double beta  = cuboid ? 90.0 : 55.0 + 70.0*uniform(gen);
    const double gamma = cuboid ? 90.0 : 55.0 + 70.0*uniform(gen);
    //Cell as CheckFrameworkCIF builds it: lattice vector j in Cell[j*3+0..2], lower triangular//
    double Cell[9] = {0.0}, InverseCell[9];
    Cell[0] = a;
    if(cuboid) { Cell[4] = b; Cell[8] = c; }
    else
    {
      Cell[3] = b*std::cos(gamma*degree); Cell[4] = b*std::sin(gamma*degree);
      Cell[6] = c*std::cos(beta*degree);
      Cell[7] = c*(std::cos(alpha*degree) - std::cos(beta*degree)*std::cos(gamma*degree))/std::sin(gamma*degree);
      const double remainder = c*c - Cell[6]*Cell[6] - Cell[7]*Cell[7];
      if(remainder < 0.05*c*c) continue; //not a cell, or a nearly flat one: draw again//
      Cell[8] = std::sqrt(remainder);
    }
    invert(Cell, InverseCell);
    //smallest perpendicular width of the cell: 1 / |column k of the inverse|//
    double w_min = 1e300;
    for(int k = 0; k < 3; k++)
    {
      const double norm = std::sqrt(InverseCell[k]*InverseCell[k] + InverseCell[3+k]*InverseCell[3+k] + InverseCell[6+k]*InverseCell[6+k]);
      if(1.0/norm < w_min) w_min = 1.0/norm;
    }
    for(int trial = 0; trial < 2000; trial++)
    {
      double3 d = {normal(gen), normal(gen), normal(gen)};
      const double scale = 0.49*w_min*uniform(gen)/std::sqrt(d.x*d.x + d.y*d.y + d.z*d.z);
      d.x *= scale; d.y *= scale; d.z *= scale;
      //(a) a vector shorter than half the smallest width needs no shift: every bit must stay//
      double3 v = d;
      PBC_Intra(v, Cell, InverseCell);
      if(std::memcmp(&v, &d, sizeof(double3)) != 0) changed++;
      //(b) the same vector plus a lattice vector must come back//
      int n[3];
      do { for(int k = 0; k < 3; k++) n[k] = static_cast<int>(7.0*uniform(gen)) - 3; } while(n[0] == 0 && n[1] == 0 && n[2] == 0);
      double3 u = d;
      u.x += n[0]*Cell[0] + n[1]*Cell[3] + n[2]*Cell[6];
      u.y += n[0]*Cell[1] + n[1]*Cell[4] + n[2]*Cell[7];
      u.z += n[0]*Cell[2] + n[1]*Cell[5] + n[2]*Cell[8];
      double3 by_pbc = u;
      PBC_Intra(u, Cell, InverseCell);
      const double error = std::fmax(std::fabs(u.x - d.x), std::fmax(std::fabs(u.y - d.y), std::fabs(u.z - d.z)));
      if(error > worst_recovery) worst_recovery = error;
      if(!(error < 1e-10)) shifted_not_recovered++;
      //(c) the same image as the minimum image of the pair energies, for a vector of any length:  //
      //fractional components anywhere in (-3.5, 3.5), each at least 0.05 away from a half-integer//
      double f[3];
      for(int k = 0; k < 3; k++) f[k] = (static_cast<int>(7.0*uniform(gen)) - 3) + 0.9*(uniform(gen) - 0.5);
      double3 w = {f[0]*Cell[0] + f[1]*Cell[3] + f[2]*Cell[6], f[0]*Cell[1] + f[1]*Cell[4] + f[2]*Cell[7], f[0]*Cell[2] + f[1]*Cell[5] + f[2]*Cell[8]};
      by_pbc = w;
      PBC_Intra(w, Cell, InverseCell);
      PBC(by_pbc, Cell, InverseCell, cuboid);
      const double difference = std::fmax(std::fabs(w.x - by_pbc.x), std::fmax(std::fabs(w.y - by_pbc.y), std::fabs(w.z - by_pbc.z)));
      if(difference > worst_against_pbc) worst_against_pbc = difference;
      if(!(difference < 1e-10)) differs_from_pbc++; //also counts a NaN//
      vectors++;
    }
    cells++; if(!cuboid) triclinic++;
  }
  std::printf("cells %ld triclinic %ld vectors %ld changed %ld not_recovered %ld differs_from_pbc %ld worst_recovery %.3e worst_against_pbc %.3e\n",
              cells, triclinic, vectors, changed, shifted_not_recovered, differs_from_pbc, worst_recovery, worst_against_pbc);
  return 0;
}
"""


def _read(name):
    path = os.path.join(SRC, name)
    assert os.path.exists(path), f"missing source file: {path}"
    with open(path) as handle:
        return handle.read()


def _strip_comments(text):
    """The text without // and /* */ comments (string literals are kept as they are)."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _braced(text, start):
    """(position of the first '{' at or after start, position after its matching '}')."""
    opening = text.index("{", start)
    depth = 0
    for position in range(opening, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return opening, position + 1
    raise AssertionError("unbalanced braces")


def _function(source, name, what):
    """Text of the definition of `name` (from the start of its line to its closing brace), comments removed."""
    code = _strip_comments(source)
    found = re.search(r"^[^\n;{}]*\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*\{", code, flags=re.M)
    assert found, f"{what}: no definition of {name}() found"
    _, end = _braced(code, found.start())
    return code[found.start():end]


def _compiler():
    for cc in ("g++", "clang++", "c++"):
        path = shutil.which(cc)
        if path:
            return path
    return None


def _run_harness(tmp_path):
    pbc_intra = _function(_read("VDW_Coulomb.cuh"), "PBC_Intra",
                          "the minimum-image guard of issue 101 is missing from VDW_Coulomb.cuh")
    pbc = _function(_read("maths.cuh"), "PBC", "maths.cuh")
    cc = _compiler()
    if cc is None:
        assert not os.environ.get("CI"), "no C++ compiler on the CI runner: the minimum-image harness cannot run"
        pytest.skip("no C++ compiler available")
    source = tmp_path / "pbc_intra_harness.cpp"
    source.write_text(HARNESS.replace("//PBC_INTRA//", pbc_intra).replace("//PBC//", pbc))
    binary = tmp_path / "pbc_intra_harness"
    built = subprocess.run([cc, "-std=c++17", "-O2", "-o", str(binary), str(source)], capture_output=True, text=True)
    assert built.returncode == 0, f"the host harness does not compile:\n{built.stderr}"
    out = subprocess.run([str(binary)], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, f"the host harness failed:\n{out.stdout}\n{out.stderr}"
    print(out.stdout.strip())
    words = out.stdout.split()
    return {words[i]: float(words[i + 1]) for i in range(0, len(words), 2)}


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    return _run_harness(tmp_path_factory.mktemp("pbc_intra"))


def test_harness_covers_triclinic_and_cuboid_cells(harness):
    assert harness["cells"] == 300 and harness["vectors"] == 600000
    assert 200 <= harness["triclinic"] < 300


def test_vector_without_shift_is_bit_identical(harness):
    # |d| < w_min / 2: PBC_Intra must not change a single bit (whole molecules are unaffected).
    assert harness["changed"] == 0, f"{int(harness['changed'])} vectors that need no shift were changed"


def test_vector_plus_lattice_vector_is_recovered(harness):
    assert harness["not_recovered"] == 0
    assert harness["worst_recovery"] < 1e-10


def test_same_image_as_the_pair_energy_minimum_image(harness):
    # PBC_Intra and PBC must pick the same image of a vector of any length (same Cell / InverseCell convention).
    assert harness["differs_from_pbc"] == 0
    assert harness["worst_against_pbc"] < 1e-10


def _statements(code):
    return [chunk.strip() for chunk in code.split(";")]


def _position_differences(code):
    """(left-hand side, index of the statement) for every 'x = <...> - <stored position>' in the code."""
    found = []
    for index, statement in enumerate(_statements(code)):
        match = re.search(r"([\w\.\[\]]+)\s*=\s*([^=;{}]+)$", statement)
        if match and re.search(r"-\s*[\w\.]+(?:\[[^\]]*\])*\.pos\[", match.group(2)):
            found.append((match.group(1), index))
            continue
        match = re.search(r"([\w\.\[\]]+)\s*-=\s*([^=;{}]+)$", statement)
        if match and re.search(r"\.pos\[", match.group(2)):
            found.append((match.group(1), index))
    return found


def _assert_differences_are_guarded(code, where, at_least):
    statements = _statements(code)
    differences = _position_differences(code)
    assert len(differences) >= at_least, (
        f"{where}: expected at least {at_least} differences of stored positions, found {len(differences)}; "
        "the check no longer sees the code it guards")
    for left, index in differences:
        following = statements[index + 1] if index + 1 < len(statements) else ""
        assert re.match(r"PBC_Intra\s*\(\s*" + re.escape(left) + r"\s*,\s*[\w\.]*\bCell\s*,\s*[\w\.]*\bInverseCell\s*\)$", following), (
            f"{where}: '{statements[index].splitlines()[-1].strip()}' is not followed by PBC_Intra({left}, Cell, InverseCell); "
            "a molecule stored across a periodic boundary would be deformed")


def test_get_new_position_takes_minimum_image_vectors():
    # ROTATION and SPECIAL_ROTATION lever arms, the SINGLE_INSERTION template vector, the SPECIAL_ROTATION axis.
    body = _function(_read("mc_utilities.h"), "get_new_position", "mc_utilities.h")
    _assert_differences_are_guarded(body, "get_new_position", at_least=4)


def test_trial_orientations_take_minimum_image_template_vector():
    body = _function(_read("mc_widom.h"), "get_random_trial_orientation", "mc_widom.h")
    _assert_differences_are_guarded(body, "get_random_trial_orientation", at_least=1)


def test_no_case_of_get_new_position_falls_through():
    # SINGLE_DELETION used to fall through into SPECIAL_ROTATION, which reads atom
    # start_position + 1: past the end of the array for a one-atom molecule.
    body = _function(_read("mc_utilities.h"), "get_new_position", "mc_utilities.h")
    switch = re.search(r"switch\s*\(\s*MoveType\s*\)", body)
    assert switch, "get_new_position: no switch(MoveType)"
    opening, end = _braced(body, switch.end())
    block = body[opening + 1:end - 1]
    labels, depth = [], 0
    for match in re.finditer(r"[{}]|\bcase\s+(\w+)\s*:|\b(default)\s*:", block):
        if match.group(0) == "{":
            depth += 1
        elif match.group(0) == "}":
            depth -= 1
        elif depth == 0:
            labels.append((match.group(1) or match.group(2), match.start(), match.end()))
    names = [name for name, _, _ in labels]
    for expected in ("TRANSLATION", "ROTATION", "SINGLE_INSERTION", "SINGLE_DELETION", "SPECIAL_ROTATION"):
        assert expected in names, f"get_new_position: case {expected} not found (cases: {names})"
    for (name, _, start), (next_name, stop, _) in zip(labels, labels[1:]):
        segment = block[start:stop].strip()
        if not segment:
            continue  # 'case A: case B:' share one body on purpose
        # The last statement of the case, nested blocks left out, must be an unconditional break or return.
        flat, level = [], 0
        for character in segment:
            if character == "{":
                level += 1
            elif character == "}":
                level -= 1
            elif level <= 1:
                flat.append(character)
        last = [chunk.strip() for chunk in "".join(flat).split(";") if chunk.strip()]
        assert last and last[-1] in ("break", "return"), (
            f"get_new_position: case {name} falls through into case {next_name}")
