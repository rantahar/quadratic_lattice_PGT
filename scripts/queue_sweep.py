"""Queue a parameter sweep: one job per combination of the given values.

Usage, from the repository root:
    pixi run python -I scripts/queue_sweep.py <base.toml> key=values [key=values ...]

A key is a parameter name, dotted with its section when the bare name is not
unique (`kappa`, `start.method`, `hmc.steps`); a bare name that is a top-level
parameter means that one (`steps`). Values are TOML: a single value
(`beta=5`, `method="hot"`) or an array of values to sweep (`kappa=[1, 5, 10]`,
`size=[[4, 4, 4, 4], [6, 6, 6, 6]]`). Every combination is written as
`output/L<size>/beta<b>_kappa<k>_gamma<g>_lambda<l>_<start>.toml`, a copy of
the base file with the values replaced (comments kept, by tomlkit), and added
to the queue with `scripts/queue.sh add`. A new run replaces runs with the
same couplings: their files in the same folder, with any start, are deleted
when the job is added.
"""

import itertools
import subprocess
import sys
import tomllib
from pathlib import Path

import tomlkit

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
QUEUE = ROOT / "scripts" / "queue.sh"


def parse_assignment(arg):
    """Splits `key=values` into the key and the list of values to sweep."""
    key, sep, text = arg.partition("=")
    if not sep:
        sys.exit(f"not key=values: {arg}")
    value = tomllib.loads(f"v = {text}")["v"]
    is_sweep = isinstance(value, list) and not (key.split(".")[-1] == "size" and
                                                 all(isinstance(x, int) for x in value))
    return key.strip(), value if is_sweep else [value]


def resolve(key, base):
    """Section and name of a key: a top-level parameter, or one section's."""
    if "." in key:
        section, name = key.rsplit(".", 1)
        table = base.get(section)
        if not isinstance(table, dict) or name not in table:
            sys.exit(f"no parameter {key} in the base file")
        return section, name
    if key in base and not isinstance(base[key], dict):
        return "", key
    found = [(s, key) for s, t in base.items() if isinstance(t, dict) and key in t]
    if len(found) != 1:
        sys.exit(f"parameter {key} is {'ambiguous' if found else 'not in the base file'}")
    return found[0]


def table(doc, section):
    """The table a resolved key lives in: the document itself or one section."""
    return doc[section] if section else doc


def fmt(x):
    """Short number text for file names."""
    return f"{x:g}"


def run_path(params):
    """Output folder and file stem of a run, and the stem without the start."""
    size, a = params["size"], params["action"]
    folder = f"L{size[0]}" if len(set(size)) == 1 else "L" + "x".join(map(str, size))
    couplings = (f"beta{fmt(a['beta'])}_kappa{fmt(a['kappa'])}_gamma{fmt(a['gamma'])}"
                 f"_lambda{fmt(a['lambda'])}")
    return OUT / folder, couplings, f"{couplings}_{params['start']['method']}"


def queue_run(base_text, overrides):
    """Writes the parameter file of one combination, removes replaced runs and queues it."""
    doc = tomlkit.parse(base_text)
    for (section, name), value in overrides.items():
        table(doc, section)[name] = value
    params = doc.unwrap()

    folder, couplings, stem = run_path(params)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{couplings}_*.*"):
        old.unlink()
    toml = folder / f"{stem}.toml"
    toml.write_text(tomlkit.dumps(doc))
    subprocess.run([str(QUEUE), "add", str(toml), str(folder / f"{stem}.csv")], check=True)
    print(f"queued {toml.relative_to(ROOT)}")


def main():
    """Parses the command line and queues every combination."""
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    base_text = Path(sys.argv[1]).read_text()
    base = tomllib.loads(base_text)
    sweeps = [parse_assignment(a) for a in sys.argv[2:]]
    keys = [resolve(key, base) for key, _ in sweeps]
    # Integers for float parameters are written as floats (kappa=5 -> 5.0).
    sweeps = [[float(v) if isinstance(table(base, s)[n], float) and type(v) is int else v
               for v in values]
              for (_, values), (s, n) in zip(sweeps, keys)]
    for combination in itertools.product(*sweeps):
        queue_run(base_text, dict(zip(keys, combination)))


if __name__ == "__main__":
    main()
