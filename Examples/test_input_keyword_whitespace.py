# Regression test for keywords of simulation.input that carry an index:
#   UnitCells <framework index> nx ny nz
#   Component <adsorbate index> MoleculeName <name>
#
# ReadFramework (read_data.cpp) used to look for the text "UnitCells 0" (the keyword,
# exactly one space, the index) anywhere in the line. "UnitCells  0 2 2 2" (two spaces)
# and "UnitCells<TAB>0 2 2 2" were therefore not found, and the run stopped with
# "Cannot find the framework with matching index!". The same search let framework 1
# take the line "UnitCells 10 ...". The reader now splits the line into words and
# compares the first word with the keyword and the second word with the index.
#
# "Component <index>" was found in the same way in two places: where the adsorbate
# components are counted (read_simulation_input) and where the lines of one component
# are read (read_component_values_from_simulation_input). "Component  1 ..." (two
# spaces) was not counted, without a message, and the run went on with one component
# fewer. Both places now ask IsComponentLine, which compares whole words.
#
# Two kinds of checks:
#   1. CPU only (no GPU, no CUDA toolkit): the first part of ReadFramework, up to the
#      "Cannot find the framework" check, is cut out of read_data.cpp together with the
#      line-splitting functions and compiled into a small host program (g++). The program
#      reads a simulation.input written by the test and prints the unit-cell numbers
#      that ReadFramework has at that point, or the text of the error it throws.
#      IsComponentLine is compiled into the same program and asked about every line.
#      The two readers of "Component" are too large to compile alone: that they call
#      IsComponentLine, and what they do when it says yes, is checked in the text of
#      the source, statement by statement.
#   2. Whole program, only when GRASPA_BIN names a gRASPA executable (needs a GPU):
#      Examples/CO2-MFI and Examples/Bae-Mixture are run for zero cycles with the lines
#      written in several ways, and the box volume and the components in the output
#      are compared.
#
# Limits. Check 1 covers the lines of ReadFramework before the framework file is
# opened, and IsComponentLine by itself. The readers of "Component" are not executed
# by check 1: a change of their logic that keeps the checked statements is seen by
# check 2 only, as is what the rest of the program does with the numbers.
# A simulation.input with Windows line ends on every line is not readable for other
# reasons (the framework file type is read as "cif\r"); the test puts a Windows line
# end on the UnitCells line alone.

import glob
import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src_clean")
EXAMPLES = os.path.join(REPO, "Examples")

NOT_FOUND = "Cannot find the framework with matching index!"
TOO_SHORT = "UnitCells <index> nx ny nz"

HARNESS = r"""
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
struct double3 { double x, y, z; };
struct int3 { int x, y, z; };
struct Boxsize {};
struct PseudoAtomDefinitions { std::vector<std::string> Name; };
struct Components { int3 NumberofUnitCells = {0, 0, 0}; };

//SPLIT//
//REPLACE_TABS//
//SPLIT_TAB_SPACE//
//CASE_COMPARE//
//IS_COMPONENT_LINE//

//The first part of ReadFramework, as it is in read_data.cpp, closed by a line that prints what was read//
//READ_FRAMEWORK//
  std::printf("cells %.17g %.17g %.17g stored %d %d %d\n", NumberUnitCells.x, NumberUnitCells.y, NumberUnitCells.z,
              SystemComponents.NumberofUnitCells.x, SystemComponents.NumberofUnitCells.y, SystemComponents.NumberofUnitCells.z);
}

//Reads simulation.input of the working directory for the framework index given as the argument.          //
//With the argument "components": for every line, the adsorbate index it starts (IsComponentLine), or -1.//
int main(int argc, char** argv)
{
  if(argc != 2) return 2;
  if(std::string(argv[1]) == "components")
  {
    std::ifstream file("simulation.input");
    std::string str;
    while (std::getline(file, str))
    {
      int index = -1;
      for(size_t k = 0; k < 64; k++)
        if(IsComponentLine(str, k)) { if(index != -1) return 3; index = static_cast<int>(k); }
      std::printf("%d\n", index);
    }
    return 0;
  }
  Boxsize Box; PseudoAtomDefinitions PseudoAtom; Components SystemComponents;
  try
  {
    ReadFramework(Box, PseudoAtom, std::stoul(argv[1]), SystemComponents);
  }
  catch(const std::exception& error)
  {
    std::printf("error %s\n", error.what());
  }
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


def _function(source, name):
    """Text of the definition of `name` (from the start of its line to its closing brace), comments removed."""
    code = _strip_comments(source)
    found = re.search(r"^[^\n;{}]*\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*\{", code, flags=re.M)
    assert found, f"read_data.cpp: no definition of {name}() found"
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


def _read_framework_until_the_framework_is_found(source):
    """ReadFramework from its first line to the end of the statement that stops the run when no UnitCells line
    was found for the framework. The rest of the function opens the framework file and is not part of the test."""
    body = _function(source, "ReadFramework")
    check = re.search(r"if\s*\(\s*!\s*FrameworkFound\s*\)\s*throw\b[^;]*;", body)
    assert check, "ReadFramework: the check 'if(!FrameworkFound) throw ...' was not found"
    return body[:check.end()]


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    """Path of the host program that reads the unit cells of one framework from ./simulation.input."""
    source = _read("read_data.cpp")
    program = HARNESS
    for marker, text in (("//SPLIT//", _function(source, "split")),
                         ("//REPLACE_TABS//", _function(source, "replaceTabsWithSpaces")),
                         ("//SPLIT_TAB_SPACE//", _function(source, "Split_Tab_Space")),
                         ("//CASE_COMPARE//", _function(source, "caseInSensStringCompare")),
                         ("//IS_COMPONENT_LINE//", _function(source, "IsComponentLine")),
                         ("//READ_FRAMEWORK//", _read_framework_until_the_framework_is_found(source))):
        program = program.replace(marker, text)
    cc = next((path for path in map(shutil.which, ("g++", "clang++", "c++")) if path), None)
    if cc is None:
        assert not os.environ.get("CI"), "no C++ compiler on the CI runner: the input reader harness cannot run"
        pytest.skip("no C++ compiler available")
    folder = tmp_path_factory.mktemp("input_reader")
    (folder / "input_reader_harness.cpp").write_text(program)
    binary = folder / "input_reader_harness"
    built = subprocess.run([cc, "-std=c++17", "-O2", "-o", str(binary), str(folder / "input_reader_harness.cpp")],
                           capture_output=True, text=True)
    assert built.returncode == 0, f"the host harness does not compile:\n{built.stderr}"
    return str(binary)


HEAD = ["InputFileType cif", "FrameworkName " + " ".join(f"Framework{index}" for index in range(12))]


def _unit_cells(reader, folder, lines, framework=0):
    """What ReadFramework reads for `framework` from a simulation.input made of HEAD and `lines` (a line may carry
    its own line end): the three numbers, or the text of the error."""
    text = "".join(line if line.endswith("\n") else line + "\n" for line in HEAD + list(lines))
    return _unit_cells_of_file(reader, folder, text.encode(), framework)


def _unit_cells_of_file(reader, folder, content, framework):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "simulation.input").write_bytes(content)
    out = subprocess.run([reader, str(framework)], cwd=str(folder), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, f"the input reader harness failed ({out.returncode}):\n{out.stdout}\n{out.stderr}"
    words = out.stdout.split()
    if words[0] == "error":
        return out.stdout[len("error "):].strip()
    assert words[0] == "cells" and words[4] == "stored", out.stdout
    cells = tuple(float(word) for word in words[1:4])
    # ReadFramework also stores the numbers as integers in SystemComponents.NumberofUnitCells
    assert tuple(int(word) for word in words[5:8]) == tuple(int(value) for value in cells), out.stdout
    return cells


WAYS_TO_WRITE_THE_LINE = {
    "one space": "UnitCells 0 2 3 4",
    "two spaces after the keyword": "UnitCells  0 2 3 4",
    "many spaces after the keyword": "UnitCells          0 2 3 4",
    "tab after the keyword": "UnitCells\t0 2 3 4",
    "tabs between all words": "UnitCells\t0\t2\t3\t4",
    "spaces and tabs mixed": "UnitCells \t 0  \t2 3\t \t4",
    "two spaces between all words": "UnitCells  0  2  3  4",
    "space at the end": "UnitCells 0 2 3 4 ",
    "tab at the end": "UnitCells\t0 2 3 4\t",
    "spaces at the start": "  UnitCells  0 2 3 4",
    "tab at the start": "\tUnitCells\t0 2 3 4",
    "Windows line end": "UnitCells 0 2 3 4\r\n",
    "Windows line end after two spaces": "UnitCells  0 2 3 4\r\n",
}


@pytest.mark.parametrize("way", sorted(WAYS_TO_WRITE_THE_LINE))
def test_unit_cells_line_is_read_however_the_words_are_separated(reader, tmp_path, way):
    assert _unit_cells(reader, tmp_path, [WAYS_TO_WRITE_THE_LINE[way]]) == (2.0, 3.0, 4.0)


def test_each_framework_takes_its_own_line(reader, tmp_path):
    lines = ["UnitCells  0 2 3 4", "UnitCells\t1\t5 6 7"]
    assert _unit_cells(reader, tmp_path / "0", lines, framework=0) == (2.0, 3.0, 4.0)
    assert _unit_cells(reader, tmp_path / "1", lines, framework=1) == (5.0, 6.0, 7.0)


def test_framework_1_does_not_take_the_line_of_framework_10(reader, tmp_path):
    # The line of framework 10 stands after the line of framework 1: a reader that takes every line with the
    # text "UnitCells 1" in it ends with the numbers of framework 10.
    lines = ["UnitCells 0 2 3 4", "UnitCells 1 5 6 7", "UnitCells 10 8 9 11"]
    assert _unit_cells(reader, tmp_path / "1", lines, framework=1) == (5.0, 6.0, 7.0)
    assert _unit_cells(reader, tmp_path / "10", lines, framework=10) == (8.0, 9.0, 11.0)
    assert _unit_cells(reader, tmp_path / "0", lines, framework=0) == (2.0, 3.0, 4.0)
    # Without a line for framework 1 the run must stop, not go on with the box of framework 10.
    assert _unit_cells(reader, tmp_path / "none", ["UnitCells 0 2 3 4", "UnitCells 10 8 9 11"], framework=1) == NOT_FOUND


def test_missing_line_and_other_keywords_are_not_taken(reader, tmp_path):
    assert _unit_cells(reader, tmp_path / "a", []) == NOT_FOUND
    assert _unit_cells(reader, tmp_path / "b", ["UnitCells 1 5 6 7"], framework=0) == NOT_FOUND
    # The first word must be the keyword itself
    assert _unit_cells(reader, tmp_path / "c", ["NumberOfUnitCells 0 5 6 7", "UnitCellsOld 0 5 6 7"]) == NOT_FOUND
    assert _unit_cells(reader, tmp_path / "d", ["NumberOfUnitCells 0 5 6 7", "UnitCells 0 2 3 4"]) == (2.0, 3.0, 4.0)


@pytest.mark.parametrize("line", ["UnitCells 0", "UnitCells 0 2", "UnitCells 0 2 3", "UnitCells  0\t2 3 "])
def test_line_without_three_numbers_stops_with_a_message(reader, tmp_path, line):
    assert TOO_SHORT in _unit_cells(reader, tmp_path, [line])


def test_shipped_examples_read_as_before(reader, tmp_path):
    # Every "UnitCells <index> nx ny nz" line of the simulation.input files of the examples gives the numbers written
    # in it. (The inputs for RASPA2 under ML_potential_details have no framework index and are not gRASPA inputs.)
    lines_checked, frameworks_beyond_the_first = 0, 0
    for number, path in enumerate(sorted(glob.glob(os.path.join(EXAMPLES, "**", "simulation.input"), recursive=True))):
        with open(path, "rb") as handle:
            content = handle.read()
        for found in re.finditer(r"^UnitCells[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]*\r?$", content.decode(), flags=re.M):
            index = int(found.group(1))
            expected = tuple(float(found.group(k)) for k in (2, 3, 4))
            assert _unit_cells_of_file(reader, tmp_path / f"{number}-{index}", content, index) == expected, path
            lines_checked += 1
            frameworks_beyond_the_first += index > 0
    assert lines_checked >= 30 and frameworks_beyond_the_first >= 2, (lines_checked, frameworks_beyond_the_first)


# ---------------------------------------------------------------------------------------------------------------
# Component <index>
# ---------------------------------------------------------------------------------------------------------------

def _component_lines(reader, folder, content):
    """For every line of a simulation.input with this content: the adsorbate index for which IsComponentLine
    says yes, or -1."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "simulation.input").write_bytes(content)
    out = subprocess.run([reader, "components"], cwd=str(folder), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, f"the input reader harness failed ({out.returncode}):\n{out.stdout}\n{out.stderr}"
    return [int(word) for word in out.stdout.split()]


def _number_of_components(indices):
    """The count of read_simulation_input: Component 0, Component 1, ... are counted in the order of the file."""
    count = 0
    for index in indices:
        if index == count:
            count += 1
    return count


COMPONENT_LINES = [
    ("Component 0 MoleculeName CO2", 0),
    ("            IdealGasRosenbluthWeight 1.0", -1),
    ("            SwapProbability 1.0", -1),
    ("Component  1 MoleculeName methane", 1),
    ("Component\t2\tMoleculeName\tN2", 2),
    ("  Component 3 MoleculeName Ar", 3),
    ("\tComponent \t 4  MoleculeName Kr ", 4),
    ("Component          5 MoleculeName Xe", 5),
    ("Component 10 MoleculeName He", 10),
    ("Component  11 MoleculeName Ne", 11),
    ("SeparateFrameworkComponents yes", -1),
    ("  NumberofFrameworkComponents 2", -1),
    ("Framework_Component_ 1", -1),
    ("END_OF_Framework_Component_ 1", -1),
    ("Components 1", -1),
    ("Component", -1),
    ("", -1),
]


def test_component_line_is_found_however_the_words_are_separated(reader, tmp_path):
    content = "".join(line + "\n" for line, _ in COMPONENT_LINES).encode()
    found = _component_lines(reader, tmp_path, content)
    # Component 1 is not found in the lines of Component 10 and 11, and the keywords of the framework components are not adsorbates
    assert found == [index for _, index in COMPONENT_LINES]
    assert _number_of_components(found) == 6


def test_component_written_with_two_spaces_is_counted(reader, tmp_path):
    for number, second in enumerate(("Component 1 MoleculeName methane", "Component  1 MoleculeName methane",
                                     "Component\t1 MoleculeName methane", "Component 1\tMoleculeName\tmethane")):
        content = ("Component 0 MoleculeName CO2\n  SwapProbability 1.0\n" + second + "\n  SwapProbability 1.0\n").encode()
        found = _component_lines(reader, tmp_path / str(number), content)
        assert found == [0, -1, 1, -1] and _number_of_components(found) == 2, second


def test_readers_of_component_compare_whole_words():
    # The readers are not executed here (see the limits at the top): their statements are checked as text, with
    # comments and all white space removed.
    source = _read("read_data.cpp")
    count = "".join(_function(source, "read_simulation_input").split())
    assert "if(IsComponentLine(str,tempNComp)){tempNComp++;}" in count, (
        "read_simulation_input does not count the adsorbate components with IsComponentLine(str, tempNComp)")
    reader_of_one = "".join(_function(source, "read_component_values_from_simulation_input").split())
    # 1. the line number of the first line of the component
    assert "while(std::getline(file,str)){if(IsComponentLine(str,AdsorbateComponent)){break;}start_counter++;}" in reader_of_one, (
        "read_component_values_from_simulation_input: the first line of the component is not looked for with IsComponentLine")
    # 2. the reading stops at the first line of the next component
    assert "size_tTerminatecomponent=AdsorbateComponent+1;" in reader_of_one
    assert "while(std::getline(file,str)){if(IsComponentLine(str,Terminatecomponent)){break;}if(counter>=start_counter){" in reader_of_one, (
        "read_component_values_from_simulation_input: the first line of the next component does not end the reading")
    # 3. the molecule name is the fourth word of the first line, and a line without it stops the run with a message
    assert re.search(r"if\(counter>=start_counter\)\{if\(IsComponentLine\(str,AdsorbateComponent\)\)\{Split_Tab_Space\(termsScannedLined,str\);"
                     r"if\(termsScannedLined\.size\(\)<4\)throwstd::runtime_error\(\"[^\"]*\"\);MolName=termsScannedLined\[3\];", reader_of_one), (
        "read_component_values_from_simulation_input: the molecule name is not read from the line found by IsComponentLine")
    for name, body in (("read_simulation_input", count), ("read_component_values_from_simulation_input", reader_of_one)):
        assert '.find("Component"+' not in body and ".find(start_string" not in body and ".find(terminate_string" not in body, (
            f"{name}: search for the text \"Component <index>\" with one space")
        assert body.count("IsComponentLine(") == (1 if name == "read_simulation_input" else 3), name


def test_components_of_shipped_examples_are_found_as_before(reader, tmp_path):
    # In every simulation.input of the examples, the new rule counts the components that the search for the text
    # "Component <index>" counted, and starts each of them at the same line.
    files, components = 0, 0
    for number, path in enumerate(sorted(glob.glob(os.path.join(EXAMPLES, "**", "simulation.input"), recursive=True))):
        with open(path, "rb") as handle:
            content = handle.read()
        lines = content.decode().split("\n")
        first_lines = []
        for position, line in enumerate(lines):
            if f"Component {len(first_lines)}" in line:
                first_lines.append(position)
        found = _component_lines(reader, tmp_path / str(number), content)
        assert _number_of_components(found) == len(first_lines), path
        assert [found.index(index) for index in range(len(first_lines))] == first_lines, path
        files += 1
        components += len(first_lines)
    assert files >= 30 and components > files, (files, components)


# ---------------------------------------------------------------------------------------------------------------
# Whole program (needs a GPU): set GRASPA_BIN to a gRASPA executable, as for run_designated_folders.py
# ---------------------------------------------------------------------------------------------------------------

def _run_example(folder, example, replace):
    """Run a copy of Examples/<example> for zero cycles with lines of simulation.input replaced (a dictionary: line
    as shipped -> line to write). Returns the exit code and the text printed."""
    binary = os.environ.get("GRASPA_BIN")
    if not binary:
        pytest.skip("set GRASPA_BIN to a gRASPA executable to run the whole-program checks (they need a GPU)")
    assert os.path.exists(binary), f"GRASPA_BIN: no such file: {binary}"
    folder.mkdir(parents=True, exist_ok=True)
    for name in os.listdir(os.path.join(EXAMPLES, example)):
        path = os.path.join(EXAMPLES, example, name)
        if os.path.isfile(path) and not name.startswith("output") and name != "simulation.input":
            shutil.copy(path, str(folder / name))
    with open(os.path.join(EXAMPLES, example, "simulation.input")) as handle:
        lines = handle.read().split("\n")
    for shipped in replace:
        assert lines.count(shipped) == 1, f"Examples/{example}/simulation.input: expected one line '{shipped}'"
    lines = [replace.get(line, line) for line in lines]
    lines = [re.sub(r"^(NumberOf(?:Initialization|Equilibration|Production)Cycles\s+)\d+\s*$", r"\g<1>0", line) for line in lines]
    assert sum(re.search(r"^NumberOf\w+Cycles\s+0$", line) is not None for line in lines) == 3, example
    (folder / "simulation.input").write_text("\n".join(lines))
    out = subprocess.run([os.path.abspath(binary)], cwd=str(folder), capture_output=True, text=True, timeout=1800)
    return out.returncode, out.stdout + out.stderr


def _box_volume(text):
    found = re.search(r"^Box Volume:\s+(\S+)", text, flags=re.M)
    assert found, "no 'Box Volume:' line in the output:\n" + text[-2000:]
    return float(found.group(1))


def test_whole_program_reads_the_same_box(tmp_path):
    code, text = _run_example(tmp_path / "shipped", "CO2-MFI", {})
    assert code == 0, text[-2000:]
    volume = _box_volume(text)
    for name, line in (("two-spaces", "UnitCells  0 1 1 1"), ("tabs", "UnitCells\t0\t1\t1\t1"), ("end-space", "UnitCells 0 1 1 1 ")):
        code, text = _run_example(tmp_path / name, "CO2-MFI", {"UnitCells 0 1 1 1": line})
        assert code == 0, f"'{line}': the run stopped:\n" + text[-2000:]
        assert _box_volume(text) == volume, line
    # Two cells along c: twice the volume (printed with five decimals)
    code, text = _run_example(tmp_path / "two-cells", "CO2-MFI", {"UnitCells 0 1 1 1": "UnitCells \t0 1 1  2"})
    assert code == 0, text[-2000:]
    assert abs(_box_volume(text) - 2.0 * volume) < 1e-4


def _components(text):
    """The lines of the output that name the components: how many there are, and each adsorbate as it is read."""
    return re.findall(r"^.*(?:There are \d+ framework, \d+ Adsorbates, \d+ total Components|READING AdsorbateComponent \d+ \(.*\)).*$", text, flags=re.M)


def test_whole_program_reads_the_same_components(tmp_path):
    first = "Component 0 MoleculeName              CO2"
    second = "Component 1 MoleculeName              methane"
    code, text = _run_example(tmp_path / "shipped", "Bae-Mixture", {})
    assert code == 0, text[-2000:]
    shipped = _components(text)
    assert len(shipped) == 3 and "There are 1 framework, 2 Adsorbates, 3 total Components" in shipped[0], shipped
    assert "AdsorbateComponent 0 (CO2)" in shipped[1] and "AdsorbateComponent 1 (methane)" in shipped[2], shipped
    volume = _box_volume(text)
    for name, replace in (("two-spaces", {second: "Component  1 MoleculeName              methane"}),
                          ("tabs", {first: "Component\t0\tMoleculeName\tCO2", second: "Component\t1 MoleculeName methane"}),
                          ("both", {first: "  Component   0 MoleculeName CO2", "UnitCells 0 3 3 2": "UnitCells\t 0 3 3 2"})):
        code, text = _run_example(tmp_path / name, "Bae-Mixture", replace)
        assert code == 0, f"{name}: the run stopped:\n" + text[-2000:]
        assert _components(text) == shipped, name
        assert _box_volume(text) == volume, name


def test_whole_program_stops_on_a_component_line_without_a_name(tmp_path):
    # "Component  0" alone is counted as a component; its reader stops with a message instead of reading a fourth
    # word that is not there.
    code, text = _run_example(tmp_path, "CO2-MFI", {"Component 0 MoleculeName             CO2": "Component  0"})
    assert code != 0 and "Component <index> MoleculeName <name>" in text, text[-2000:]
