# CPU-only regression test for the CIF reader: molecules of a separated framework
# component are made whole before the unit cell is replicated.
#
# A CIF file usually lists every atom wrapped into the unit cell, so a framework
# molecule (a linker of Examples/NU2000-pX-LinkerRotations, say) that crosses a
# cell face is listed in pieces. With UnitCells > 1 the pieces end up a UNIT-cell
# vector apart in the supercell. A unit-cell vector is not a box vector, so the
# minimum image of the box (PBC_Intra in the moves) cannot bring them together,
# and the special rotation turns atoms that belong to different places.
# MakeFrameworkComponentMoleculesWhole (read_data.cpp) rebuilds each molecule in
# fractional coordinates of the unit cell: the first atom stays, and every other
# atom is moved by whole unit-cell vectors to its image nearest to an atom that
# is already placed. An atom that needs no shift is left unchanged bit for bit,
# so a molecule that the file lists whole is not touched, however long it is.
#
# Three kinds of checks, none needs a GPU or the CUDA toolkit:
#   1. The function is cut out of read_data.cpp and compiled into a small host
#      program (g++), which tests it on random bonded molecules in random
#      triclinic and cuboid cells, replicated with the formula of
#      CheckFrameworkCIF. Many of the molecules are longer than half a cell.
#   2. The same program is run on the shipped NU2000 example: as shipped (nothing
#      may change) and with every coordinate wrapped into [0, 1) (the shipped
#      linkers must come back).
#   3. The text of CheckFrameworkCIF is checked: the function is called for the
#      separated components after the atoms are put in the order of the
#      definition file and before replication.
#
# Limits. The function needs every atom to have another atom of its molecule
# within half the smallest width of the unit cell; the test molecules have bonds
# of at most 1.6 A and keep 2.5 A from their own periodic images, as real
# framework molecules do. The text check sees the call and its position in the
# function, not whether the surrounding code can skip it. The behaviour of a
# whole run needs a GPU and is not part of this test.

import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src_clean")
EXAMPLE = os.path.join(REPO, "Examples", "NU2000-pX-LinkerRotations")
FUNCTION = "MakeFrameworkComponentMoleculesWhole"

HARNESS = r"""
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
struct double3 { double x, y, z; };

//MAKE_WHOLE//

static double3 cartesian(const double3& f, const double* Cell)
{
  return {f.x*Cell[0] + f.y*Cell[3] + f.z*Cell[6], f.x*Cell[1] + f.y*Cell[4] + f.z*Cell[7], f.x*Cell[2] + f.y*Cell[5] + f.z*Cell[8]};
}

static double distance(const double3& a, const double3& b)
{
  return std::sqrt((a.x-b.x)*(a.x-b.x) + (a.y-b.y)*(a.y-b.y) + (a.z-b.z)*(a.z-b.z));
}

//Replication of the unit cell exactly as CheckFrameworkCIF does it: Box.Cell = UnitCells * unit cell,//
//super_fpos = (fpos + NCell) * Shift, pos = super_fpos . Box.Cell; molecules of cell after cell.    //
static std::vector<double3> replicate(const std::vector<double3>& fpos, const double* UnitCell, const int* N)
{
  double Cell[9];
  for(int j = 0; j < 3; j++) for(int k = 0; k < 3; k++) Cell[j*3+k] = N[j] * UnitCell[j*3+k];
  const double3 Shift = {1.0/N[0], 1.0/N[1], 1.0/N[2]};
  std::vector<double3> pos;
  for(int ix = 0; ix < N[0]; ix++)
    for(int jy = 0; jy < N[1]; jy++)
      for(int kz = 0; kz < N[2]; kz++)
        for(size_t Atom = 0; Atom < fpos.size(); Atom++)
        {
          const double3 s = {(fpos[Atom].x + ix) * Shift.x, (fpos[Atom].y + jy) * Shift.y, (fpos[Atom].z + kz) * Shift.z};
          pos.push_back(cartesian(s, Cell));
        }
  return pos;
}

//Number of molecules, over all replicas, with an intramolecular distance off the reference by more than tolerance.//
//first[m] is the first atom of molecule m in the unit cell, first[number of molecules] the number of atoms.      //
static long deformed(const std::vector<double3>& pos, const std::vector<double3>& reference, const std::vector<size_t>& first, size_t per_cell, double tolerance, double& worst)
{
  long count = 0;
  for(size_t cell = 0; cell < pos.size() / per_cell; cell++)
    for(size_t m = 0; m + 1 < first.size(); m++)
    {
      double largest = 0.0;
      for(size_t i = first[m]; i < first[m+1]; i++)
        for(size_t j = first[m]; j < i; j++)
          largest = std::fmax(largest, std::fabs(distance(pos[cell*per_cell+i], pos[cell*per_cell+j]) - distance(reference[i], reference[j])));
      if(largest > worst) worst = largest;
      if(!(largest < tolerance)) count++;
    }
  return count;
}

//Does any atom of the molecule come closer than `clearance` to a periodic image (not the identity) of an atom of the same molecule?//
static bool touches_own_image(const std::vector<double3>& f, const double* UnitCell, double clearance)
{
  for(size_t i = 0; i < f.size(); i++)
    for(size_t j = 0; j < f.size(); j++)
      for(int a = -2; a <= 2; a++) for(int b = -2; b <= 2; b++) for(int c = -2; c <= 2; c++)
      {
        if(a == 0 && b == 0 && c == 0) continue;
        const double3 image = {f[j].x + a, f[j].y + b, f[j].z + c};
        if(distance(cartesian(f[i], UnitCell), cartesian(image, UnitCell)) < clearance) return true;
      }
  return false;
}

static int random_cases()
{
  std::mt19937_64 gen(20261201);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);
  const double degree = std::acos(-1.0) / 180.0;
  const int One[3] = {1, 1, 1};
  long cells = 0, triclinic = 0, molecules = 0, atoms = 0, longer_than_half_cell = 0;
  long whole_changed = 0, whole_reported_moved = 0;        //(a)//
  long first_atom_changed = 0, not_whole = 0;              //(b)//
  long deformed_with_fix = 0, deformed_without_fix = 0;    //(c)//
  long second_pass_moved = 0, moved_count_wrong = 0;       //(d)//
  double worst_fraction = 0.0, worst_distance = 0.0, unused = 0.0;
  while(cells < 300)
  {
    const bool cuboid = (cells % 4 == 3);
    const double a = 6.0 + 24.0*uniform(gen), b = 6.0 + 24.0*uniform(gen), c = 6.0 + 24.0*uniform(gen);
    const double alpha = cuboid ? 90.0 : 60.0 + 60.0*uniform(gen);
    const double beta  = cuboid ? 90.0 : 60.0 + 60.0*uniform(gen);
    const double gamma = cuboid ? 90.0 : 60.0 + 60.0*uniform(gen);
    double UnitCell[9] = {0.0};
    UnitCell[0] = a;
    UnitCell[3] = b*std::cos(gamma*degree); UnitCell[4] = b*std::sin(gamma*degree);
    UnitCell[6] = c*std::cos(beta*degree);
    UnitCell[7] = c*(std::cos(alpha*degree) - std::cos(beta*degree)*std::cos(gamma*degree))/std::sin(gamma*degree);
    const double remainder = c*c - UnitCell[6]*UnitCell[6] - UnitCell[7]*UnitCell[7];
    if(remainder < 0.25*c*c) continue; //not a cell, or a flat one: draw again//
    UnitCell[8] = std::sqrt(remainder);
    if(cuboid) { UnitCell[3] = 0.0; UnitCell[4] = b; UnitCell[6] = 0.0; UnitCell[7] = 0.0; UnitCell[8] = c; }
    //inverse of the lower-triangular cell, to turn a Cartesian step into fractions//
    const double ia = 1.0/UnitCell[0], ib = 1.0/UnitCell[4], ic = 1.0/UnitCell[8];
    const int N[3] = {1 + static_cast<int>(4.0*uniform(gen)), 1 + static_cast<int>(4.0*uniform(gen)), 1 + static_cast<int>(4.0*uniform(gen))};

    //Whole molecules: the first atom anywhere in [-0.5, 1.5); every further atom bonded (0.9 to 1.6 A) to an earlier atom:  //
    //to a random one (a branched, compact molecule), or, for every second molecule, to the atom before it along a common //
    //direction (a stretched molecule, often longer than half a cell).                                                    //
    //A molecule that comes within 2.5 A of one of its own periodic images is drawn again (no real molecule does that).  //
    std::vector<double3> whole; std::vector<size_t> MolID; std::vector<size_t> first;
    const size_t NMol = 1 + static_cast<size_t>(6.0*uniform(gen));
    for(size_t m = 0; m < NMol; m++)
    {
      std::vector<double3> molecule;
      for(int attempt = 0; attempt < 1000; attempt++)
      {
        const size_t size = (m % 3 == 2) ? 1 : 2 + static_cast<size_t>(29.0*uniform(gen)); //every third molecule has one atom//
        molecule.assign(1, {2.0*uniform(gen) - 0.5, 2.0*uniform(gen) - 0.5, 2.0*uniform(gen) - 0.5});
        const bool stretched = (m % 2 == 0);
        const double3 axis = {normal(gen), normal(gen), normal(gen)};
        const double axis_length = std::sqrt(axis.x*axis.x + axis.y*axis.y + axis.z*axis.z);
        for(size_t i = 1; i < size; i++)
        {
          const double3 parent = stretched ? molecule[i - 1] : molecule[static_cast<size_t>(i*uniform(gen)) % i];
          double3 d = {normal(gen), normal(gen), normal(gen)};
          if(stretched) { d.x = 0.4*d.x + axis.x/axis_length; d.y = 0.4*d.y + axis.y/axis_length; d.z = 0.4*d.z + axis.z/axis_length; }
          const double scale = (0.9 + 0.7*uniform(gen))/std::sqrt(d.x*d.x + d.y*d.y + d.z*d.z);
          d.x *= scale; d.y *= scale; d.z *= scale;
          //fractions of the step d: solve f . UnitCell = d for the lower-triangular cell//
          const double fz = d.z*ic;
          const double fy = (d.y - fz*UnitCell[7])*ib;
          const double fx = (d.x - fy*UnitCell[3] - fz*UnitCell[6])*ia;
          molecule.push_back({parent.x + fx, parent.y + fy, parent.z + fz});
        }
        if(!touches_own_image(molecule, UnitCell, 2.5)) break;
        molecule.clear();
      }
      if(molecule.empty()) molecule.assign(1, {uniform(gen), uniform(gen), uniform(gen)});
      first.push_back(whole.size());
      bool is_long = false;
      for(size_t i = 0; i < molecule.size(); i++)
      {
        if(std::fabs(molecule[i].x - molecule[0].x) > 0.5 || std::fabs(molecule[i].y - molecule[0].y) > 0.5 || std::fabs(molecule[i].z - molecule[0].z) > 0.5) is_long = true;
        whole.push_back(molecule[i]); MolID.push_back(m);
      }
      if(is_long) longer_than_half_cell++;
    }
    first.push_back(whole.size());
    molecules += NMol; atoms += whole.size();

    //(a) a component listed whole: no atom may move, no bit may change//
    std::vector<double3> copy = whole;
    if(MakeFrameworkComponentMoleculesWhole(copy, MolID, UnitCell) != 0) whole_reported_moved++;
    if(std::memcmp(copy.data(), whole.data(), whole.size()*sizeof(double3)) != 0) whole_changed++;

    //(b) the same component with every atom in another image: wrapped into [0, 1) (even cells) or moved by//
    //random whole unit-cell vectors (odd cells). After the call every vector from the first atom must be back.//
    std::vector<double3> split = whole;
    for(size_t i = 0; i < split.size(); i++)
    {
      if(cells % 2 == 0) { split[i].x -= std::floor(split[i].x); split[i].y -= std::floor(split[i].y); split[i].z -= std::floor(split[i].z); }
      else { split[i].x += static_cast<int>(7.0*uniform(gen)) - 3; split[i].y += static_cast<int>(7.0*uniform(gen)) - 3; split[i].z += static_cast<int>(7.0*uniform(gen)) - 3; }
    }
    std::vector<double3> fixed = split;
    const size_t moved = MakeFrameworkComponentMoleculesWhole(fixed, MolID, UnitCell);
    size_t expected_moved = 0;
    for(size_t m = 0; m < NMol; m++)
    {
      const size_t f0 = first[m];
      if(std::memcmp(&fixed[f0], &split[f0], sizeof(double3)) != 0) first_atom_changed++;
      for(size_t i = f0; i < first[m+1]; i++)
      {
        const double ex = (fixed[i].x - fixed[f0].x) - (whole[i].x - whole[f0].x);
        const double ey = (fixed[i].y - fixed[f0].y) - (whole[i].y - whole[f0].y);
        const double ez = (fixed[i].z - fixed[f0].z) - (whole[i].z - whole[f0].z);
        const double error = std::fmax(std::fabs(ex), std::fmax(std::fabs(ey), std::fabs(ez)));
        if(error > worst_fraction) worst_fraction = error;
        if(!(error < 1e-12)) not_whole++; //also counts a NaN//
        if(std::memcmp(&fixed[i], &split[i], sizeof(double3)) != 0) expected_moved++;
      }
    }
    if(moved != expected_moved) moved_count_wrong++;

    //(c) after replication every copy of every molecule has the distances of the whole molecule;//
    //without the call the split component gives deformed molecules (the test must be able to see them)//
    const std::vector<double3> reference = replicate(whole, UnitCell, One);
    deformed_with_fix    += deformed(replicate(fixed, UnitCell, N), reference, first, whole.size(), 1e-10, worst_distance);
    deformed_without_fix += deformed(replicate(split, UnitCell, N), reference, first, whole.size(), 1e-10, unused);

    //(d) a second call finds nothing to do//
    std::vector<double3> again = fixed;
    if(MakeFrameworkComponentMoleculesWhole(again, MolID, UnitCell) != 0) second_pass_moved++;
    if(std::memcmp(again.data(), fixed.data(), fixed.size()*sizeof(double3)) != 0) second_pass_moved++;

    cells++; if(!cuboid) triclinic++;
  }
  std::printf("cells %ld triclinic %ld molecules %ld atoms %ld longer_than_half_cell %ld whole_changed %ld whole_reported_moved %ld "
              "first_atom_changed %ld not_whole %ld moved_count_wrong %ld deformed_with_fix %ld deformed_without_fix %ld "
              "second_pass_moved %ld worst_fraction %.3e worst_distance %.3e\n",
              cells, triclinic, molecules, atoms, longer_than_half_cell, whole_changed, whole_reported_moved, first_atom_changed,
              not_whole, moved_count_wrong, deformed_with_fix, deformed_without_fix, second_pass_moved, worst_fraction, worst_distance);
  return 0;
}

//File mode: first line the nine numbers of the unit cell, then lines "MolID fx fy fz";//
//out: the number of moved atoms and the positions after the call (17 digits).        //
static int from_file(const char* name)
{
  std::FILE* file = std::fopen(name, "r");
  if(!file) return 2;
  double UnitCell[9];
  for(int k = 0; k < 9; k++) if(std::fscanf(file, "%lf", &UnitCell[k]) != 1) return 2;
  std::vector<double3> fpos; std::vector<size_t> MolID;
  size_t m; double3 f;
  while(std::fscanf(file, "%zu %lf %lf %lf", &m, &f.x, &f.y, &f.z) == 4) { MolID.push_back(m); fpos.push_back(f); }
  std::fclose(file);
  const size_t moved = MakeFrameworkComponentMoleculesWhole(fpos, MolID, UnitCell);
  std::printf("moved %zu\n", moved);
  for(size_t i = 0; i < fpos.size(); i++) std::printf("%.17g %.17g %.17g\n", fpos[i].x, fpos[i].y, fpos[i].z);
  return 0;
}

int main(int argc, char** argv)
{
  return (argc > 1) ? from_file(argv[1]) : random_cases();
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


def _function(source, name, what):
    """Text of the definition of `name` (from the start of its line to its closing brace), comments removed."""
    code = _strip_comments(source)
    found = re.search(r"^[^\n;{}]*\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*\{", code, flags=re.M)
    assert found, f"{what}: no definition of {name}() found"
    opening = code.index("{", found.start())
    depth = 0
    for position in range(opening, len(code)):
        if code[position] == "{":
            depth += 1
        elif code[position] == "}":
            depth -= 1
            if depth == 0:
                return code[found.start():position + 1]
    raise AssertionError("unbalanced braces")


def _build(tmp_path):
    make_whole = _function(_read("read_data.cpp"), FUNCTION,
                           "the CIF reader does not make framework component molecules whole (read_data.cpp)")
    cc = next((path for path in map(shutil.which, ("g++", "clang++", "c++")) if path), None)
    if cc is None:
        assert not os.environ.get("CI"), "no C++ compiler on the CI runner: the CIF reader harness cannot run"
        pytest.skip("no C++ compiler available")
    source = tmp_path / "make_whole_harness.cpp"
    source.write_text(HARNESS.replace("//MAKE_WHOLE//", make_whole))
    binary = tmp_path / "make_whole_harness"
    built = subprocess.run([cc, "-std=c++17", "-O2", "-o", str(binary), str(source)], capture_output=True, text=True)
    assert built.returncode == 0, f"the host harness does not compile:\n{built.stderr}"
    return str(binary)


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("make_whole"))


@pytest.fixture(scope="module")
def harness(binary):
    out = subprocess.run([binary], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, f"the host harness failed:\n{out.stdout}\n{out.stderr}"
    print(out.stdout.strip())
    words = out.stdout.split()
    return {words[i]: float(words[i + 1]) for i in range(0, len(words), 2)}


def test_harness_covers_triclinic_and_cuboid_cells_and_long_molecules(harness):
    assert harness["cells"] == 300 and 200 <= harness["triclinic"] < 300
    assert harness["molecules"] >= 600 and harness["atoms"] >= 5000
    # Molecules with an atom more than half a cell from their first atom: a first-atom minimum image would tear them.
    assert harness["longer_than_half_cell"] >= 100


def test_whole_component_is_bit_identical(harness):
    # A component that the CIF file lists in one piece: no atom moves, no bit changes.
    assert harness["whole_changed"] == 0 and harness["whole_reported_moved"] == 0


def test_split_molecules_are_made_whole_about_their_first_atom(harness):
    assert harness["first_atom_changed"] == 0, "the first atom of a molecule must stay where the CIF file puts it"
    assert harness["not_whole"] == 0 and harness["worst_fraction"] < 1e-12
    assert harness["moved_count_wrong"] == 0 and harness["second_pass_moved"] == 0


def test_replicated_molecules_keep_their_geometry(harness):
    # Replicated as CheckFrameworkCIF replicates the unit cell (UnitCells 1 to 4 in each direction).
    assert harness["deformed_with_fix"] == 0 and harness["worst_distance"] < 1e-10
    # The same split components without the call: the check must see deformed molecules, or it tests nothing.
    assert harness["deformed_without_fix"] > 1000


def _nu2000():
    """Unit cell (nine numbers, orthorhombic) and (MolID, fractional position) of the linker atoms of the shipped
    example, in the order of the definition file."""
    with open(os.path.join(EXAMPLE, "Al-Bicyclo-AddedH-P1-fix-PBC.cif")) as handle:
        lines = handle.read().split("\n")
    lengths = [float(next(line.split()[1] for line in lines if line.startswith(key)))
               for key in ("_cell_length_a", "_cell_length_b", "_cell_length_c")]
    start = max(index for index, line in enumerate(lines) if line.startswith("_atom_site_")) + 1
    atoms = []
    for line in lines[start:]:
        words = line.split()
        if len(words) < 4:
            break
        atoms.append(tuple(float(word) for word in words[2:5]))
    with open(os.path.join(EXAMPLE, "Framework_Component_1.def")) as handle:
        molecules = [[int(word) for word in line.split(":")[1].split()] for line in handle
                     if line.startswith("Atom_Indices_for_Molecule")]
    assert len(atoms) == 116 and len(molecules) == 4 and all(len(molecule) == 22 for molecule in molecules)
    cell = [lengths[0], 0.0, 0.0, 0.0, lengths[1], 0.0, 0.0, 0.0, lengths[2]]
    return cell, [(number, atoms[index]) for number, molecule in enumerate(molecules) for index in molecule]


def _run_on(binary, tmp_path, cell, rows):
    path = tmp_path / "component.txt"
    path.write_text(" ".join(repr(value) for value in cell) + "\n"
                    + "".join("%d %s %s %s\n" % (number, repr(f[0]), repr(f[1]), repr(f[2])) for number, f in rows))
    out = subprocess.run([binary, str(path)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().split("\n")
    return int(lines[0].split()[1]), [tuple(float(word) for word in line.split()) for line in lines[1:]]


def test_shipped_linker_example_is_unchanged(binary, tmp_path):
    cell, rows = _nu2000()
    moved, after = _run_on(binary, tmp_path, cell, rows)
    assert moved == 0
    assert after == [f for _, f in rows], "the shipped NU2000 linkers are whole and must not change by a bit"


def test_wrapped_linker_example_is_restored(binary, tmp_path):
    cell, rows = _nu2000()
    wrapped = [(number, tuple(x - (x // 1.0) for x in f)) for number, f in rows]
    cut = sum(1 for (_, f), (_, g) in zip(rows, wrapped) if f != g)
    assert cut == 8, f"expected 8 linker atoms of the shipped file outside [0, 1), found {cut}"
    moved, after = _run_on(binary, tmp_path, cell, wrapped)
    assert moved == 8
    for molecule in range(4):
        members = [index for index, (number, _) in enumerate(rows) if number == molecule]
        first = members[0]
        assert after[first] == wrapped[first][1]
        for index in members:
            for k in range(3):
                shipped = rows[index][1][k] - rows[first][1][k]
                restored = after[index][k] - after[first][k]
                assert abs(restored - shipped) < 1e-12, f"linker {molecule}: atom {index} is not back in place"


def test_reader_makes_components_whole_before_replication():
    body = _function(_read("read_data.cpp"), "CheckFrameworkCIF", "read_data.cpp")
    ordered = body.find("CheckFrameworkComponentAtomOrder(")
    call = re.search(FUNCTION + r"\s*\(\s*unit_fpos\[comp\]\s*,\s*unit_MolID\[comp\]\s*,\s*(\w+)\s*\)", body)
    replicated = body.find("super_pos[comp].push_back")
    assert ordered >= 0 and replicated >= 0, "CheckFrameworkCIF: the atom-order check or the replication was not found"
    assert call, f"CheckFrameworkCIF does not call {FUNCTION}(unit_fpos[comp], unit_MolID[comp], <unit cell>)"
    assert ordered < call.start() < replicated, (
        f"{FUNCTION} must run after the atoms are in the order of the definition file and before the unit cell is replicated")
    # The call is made for every separated component: it sits in a loop over the framework components 1 to
    # NComponents.y, under the SeparatedComponent condition, and nothing but that loop and condition opens between
    # the atom-order check and the call.
    between = body[ordered:call.start()]
    loop = re.search(r"for\s*\(\s*size_t\s+comp\s*=\s*1\s*;\s*comp\s*<\s*SystemComponents\.NComponents\.y\s*;\s*(?:comp\s*\+\+|\+\+\s*comp)\s*\)", between)
    assert loop, "CheckFrameworkCIF: the call is not inside a loop over the framework components 1 to NComponents.y"
    condition = re.search(r"if\s*\(\s*SystemComponents\.FrameworkComponentDef\[comp\]\.SeparatedComponent\s*\)", between[loop.end():])
    assert condition, "CheckFrameworkCIF: the call is not made under the SeparatedComponent condition"
    others = re.findall(r"\b(?:if|for|while|switch)\s*\(", between[loop.end():])
    assert len(others) == 1, "CheckFrameworkCIF: another condition or loop stands between the component loop and the call"
    # The third argument is the UNIT cell: the box (Box.Cell, already multiplied by UnitCells) divided by UnitCells.
    cell = re.search(r"const\s+double\s+" + re.escape(call.group(1)) + r"\s*\[\s*9\s*\]\s*=\s*\{([^}]*)\}", between)
    assert cell, f"CheckFrameworkCIF: no definition 'const double {call.group(1)}[9] = {{...}}' before the call"
    entries = ["".join(entry.split()) for entry in cell.group(1).split(",")]
    assert entries == [f"Box.Cell[{k}]/NumberUnitCells.{'xyz'[k // 3]}" for k in range(9)], (
        "CheckFrameworkCIF: the cell given to " + FUNCTION + " is not Box.Cell divided by the number of unit cells")
