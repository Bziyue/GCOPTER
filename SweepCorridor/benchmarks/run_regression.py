#!/usr/bin/env python3
"""解包并校验冻结输入，逐例核对 H3 状态、原始障碍审计和导出几何。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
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
    parser.add_argument("--repeat", type=int, default=1, help="每例生成次数；大于 1 时另预热一次并取中位数")
    parser.add_argument("--inputs", type=Path, default=VALIDATION / "h3_volume/inputs.json")
    parser.add_argument("--baseline", type=Path, default=VALIDATION / "h3_core/paired.csv")
    parser.add_argument("--output", type=Path, default=ROOT / ".scratch/h3_regression")
    parser.add_argument("--allow-sha-change", action="store_true",
                        help="允许几何改变，仍核对导出摘要、全部既有成功例和证书")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 必须为正整数")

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
    paired = []
    successes = []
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
            if args.repeat != 1:
                command.extend(["--repeat", str(args.repeat)])
            result = json.loads(subprocess.check_output(command, text=True, timeout=180))
            result["case"] = index
            matches = result["status"] == expected["after_status"]
            ok = matches
            if result["status"] == "SUCCESS":
                digest = hashlib.sha256((target / "corridor.csv").read_bytes()).hexdigest()
                same = digest == expected["after_sha256"]
                matches = matches and same
                audited += result["obstacle_audit"] is True
                successes.append(result)
                ok = (digest == result["geometry_sha256"] and (args.allow_sha_change or matches)
                      and result["obstacle_audit"] is True and result["c1_error"] < 1e-12
                      and result["jacobian_relative_lower_bound"] >= .15)
                if expected["after_status"] == "SUCCESS":
                    matched += same
                    changes = {key: 100 * (result[key] / float(expected[column]) - 1)
                               for key, column in [("wall_ms", "after_ms"),
                                                   ("core_swept_volume", "core_swept_volume"),
                                                   ("swept_volume", "swept_volume")]}
                    result["change_pct"] = changes
                    paired.append(changes)
                result["matches_sha256"] = same
            else:
                failures.append(index)
            if not ok:
                mismatches.append(index)
            result["matches_baseline"] = matches
            result["passes_regression"] = ok
            print(json.dumps(result), file=report, flush=True)
            print(f"{index:02d} {result['status']} {result['wall_ms']:.3f} ms "
                  f"{'OK' if ok else 'MISMATCH'}", flush=True)

    print(f"成功 {len(successes)}/71，失败 {failures}，八角点审计 {audited}/{len(successes)}，"
          f"SHA256 匹配 {matched}/{len(paired)}，验收不符 {mismatches}")
    if paired:
        print(f"共同成功 {len(paired)}，逐例变化中位数：" + ", ".join(
            f"{key} {median(row[key] for row in paired):+.4f}%" for key in paired[0]))
        print(f"最大 C1 误差 {max(row['c1_error'] for row in successes):.10g}，"
              f"最小 Jacobian 下界 {min(row['jacobian_relative_lower_bound'] for row in successes):.15g}")
    return int(len(paired) < 70 or bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
