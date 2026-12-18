import argparse
import json
import re
from pathlib import Path

PICK_PLACE = re.compile(r"^(pick up|put|place)\b")
HARD = re.compile(r"\b(open|close|turn|push|stack|both|and (put|place|pick|open|close|turn))\b")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="outputs/baseline")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--max-rate", type=float, default=0.2)
    args = p.parse_args()

    rows = []
    for path in sorted(Path(args.dir).glob(f"*_n{args.n}.json")):
        r = json.loads(path.read_text())
        instr = r["instruction"]
        rows.append(
            {
                "name": path.stem,
                "rate": r["success_rate"],
                "pick_place": bool(PICK_PLACE.match(instr)) and not HARD.search(instr),
                "instruction": instr,
            }
        )
    rows.sort(key=lambda x: (not x["pick_place"], x["rate"]))
    for x in rows:
        flag = "PP" if x["pick_place"] else "  "
        mark = "*" if x["rate"] <= args.max_rate and x["pick_place"] else " "
        print(f"{mark} {flag} {x['rate']:.2f}  {x['name']:24s} {x['instruction']}")
    (Path(args.dir) / f"ranking_n{args.n}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
