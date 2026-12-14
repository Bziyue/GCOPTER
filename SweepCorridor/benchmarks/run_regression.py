#!/usr/bin/env python3
"""解包并校验冻结输入，逐例核对 H3 状态、原始障碍审计和导出几何。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[2]
VALIDATION = ROOT / "docs/validation"


def unpack(manifest, cases, directory):
    """只读取清单指定的普通文件，不沿用归档中的路径或链接。"""
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {}
    with tarfile.open(manifest.with_suffix(".tar.gz"), "r:gz") as archive:
        for case in cases:
            for key in ("seed", "map"):
                name = Path(case[key]).name
                digest = case[key + "_sha256"]
                if name != f"{key}_{digest}.xyz":
                    raise ValueError(f"清单文件名和摘要不符: {name}")
                if name in inputs:
                    continue
                member = archive.getmember(name)
                if not member.isfile():
                    raise ValueError(f"不是普通文件: {name}")
                data = archive.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"输入 SHA256 不符: {name}")
                path = directory / name
                path.write_bytes(data)
                inputs[name] = path
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=VALIDATION / "h3_volume/inputs.json")
    parser.add_argument("--baseline", type=Path, default=VALIDATION / "h3_core/paired.csv")
    parser.add_argument("--output", type=Path, default=ROOT / ".scratch/h3_regression")
    args = parser.parse_args()

    cases = json.loads(args.inputs.read_text())["cases"]
    with args.baseline.open(newline="") as source:
        rows = list(csv.DictReader(source))
    baseline = {int(row["case"]): row for row in rows}
    if (len(cases) != 71 or len(rows) != 71 or set(baseline) != set(range(71)) or
            {case["case"] for case in cases} != set(baseline)):
        raise ValueError("清单与基线必须分别包含 0 至 70，且每例恰好一次")
    inputs = unpack(args.inputs, cases, args.output / "inputs")
    resolutions = {case["map"]: case["resolution"] for case in cases if "resolution" in case}

    failures = []
    mismatches = []
    audited = 0
    matched = 0
    with (args.output / "results.jsonl").open("w") as report:
        for case in cases:
            index = case["case"]
            expected = baseline[index]
            target = args.output / f"case_{index:02d}"
            resolution = case.get("resolution", resolutions.get(case["map"], .25))
            command = [args.benchmark.resolve(), inputs[Path(case["seed"]).name],
                       inputs[Path(case["map"]).name], target,
                       *map(str, case["bounds_lower"] + case["bounds_upper"]),
                       "--mode", "voxels", "--resolution", str(resolution)]
            result = json.loads(subprocess.check_output(command, text=True, timeout=180))
            result["case"] = index
            ok = result["status"] == expected["after_status"]
            if result["status"] == "SUCCESS":
                digest = hashlib.sha256((target / "corridor.csv").read_bytes()).hexdigest()
                same = digest == result["geometry_sha256"] == expected["after_sha256"]
                matched += same
                audited += result["obstacle_audit"] is True
                ok = ok and same and result["obstacle_audit"] is True
            else:
                failures.append(index)
            if not ok:
                mismatches.append(index)
            result["matches_baseline"] = ok
            print(json.dumps(result), file=report, flush=True)
            print(f"{index:02d} {result['status']} {result['wall_ms']:.3f} ms "
                  f"{'OK' if ok else 'MISMATCH'}", flush=True)

    print(f"成功 {71 - len(failures)}/71，失败 {failures}，八角点审计 {audited}/70，"
          f"SHA256 匹配 {matched}/70，基线不符 {mismatches}")
    return int(failures != [65] or audited != 70 or matched != 70 or bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
