"""Compare the logs written by compare.sh: tabulate.py <work dir> <label> [<label> ...]

Checks that all trees print the same RESULT lines, then lists the best time
of each case (minimum over the runs) and its ratio to the first tree.
"""
import re
import sys

work, labels = sys.argv[1], sys.argv[2:]


def load(label):
    results, best, order = None, {}, []
    for rep in (1, 2, 3):
        res = []
        for line in open(f"{work}/{label}/run{rep}.log", errors="replace"):
            if line.startswith("RESULT "):
                res.append(line.rstrip())
            m = re.match(r"BENCH (\S+) best (\S+) median (\S+) ms", line)
            if m:
                name = m.group(1)
                if name not in best:
                    order.append(name)
                best.setdefault(name, []).append(float(m.group(2)))
        if results is None:
            results = res
    return results, best, order


data = {label: load(label) for label in labels}
ref = labels[0]
nres = len(data[ref][0])
for label in labels[1:]:
    res = data[label][0]
    ndiff = sum(a != b for a, b in zip(data[ref][0], res)) + abs(len(res) - nres)
    print(f"RESULT lines: {label} vs {ref}: {nres} lines, {ndiff} differ")
    if ndiff:
        for a, b in list(zip(data[ref][0], res))[:400]:
            if a != b:
                print(f"    {ref}: {a}\n    {label}: {b}")
                break

head = f"{'case (best time in ms)':34s}" + "".join(f"{label:>12s}" for label in labels)
head += "".join(f"{label + '/' + ref:>18s}" for label in labels[1:])
print(head)
for name in data[ref][2]:
    t = {label: min(data[label][1].get(name, [float('nan')])) for label in labels}
    line = f"{name:34s}" + "".join(f"{t[label]:12.4f}" for label in labels)
    line += "".join(f"{t[label] / t[ref]:18.3f}" for label in labels[1:])
    print(line)
