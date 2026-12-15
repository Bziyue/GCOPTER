# 样条与优化内核来源

## SplineTrajectory

三个公共头文件原样同步自 `/home/zdp/WorkSpace/SplineTrajectory`，固定提交 `92b3a56cf29ea90d4e80791e9752a886d40d9112`。该版本已移除 MINVO，凸包仅使用 Bézier 基。三个文件均按 MIT 许可分发，版权和许可全文保留在各自文件头。

| 本仓库文件 | 上游文件 | SHA256 |
|---|---|---|
| `gcopter/include/SplineTrajectory/SplineTrajectory.hpp` | `include/SplineTrajectory.hpp` | `cb61d7352a6b2ae4c85f7e53e93f1ca6fa3084d9cbec195f4c71ae199beb62d3` |
| `gcopter/include/SplineTrajectory/SplineOptimizer.hpp` | `include/SplineOptimizer.hpp` | `bad1822fcf5463a02d7c92b4737082bff3f422efd9ef1bcbc19577d7ff738a2b` |
| `gcopter/include/SplineTrajectory/SplineConvexHull.hpp` | `include/SplineConvexHull.hpp` | `787b52637047de0cfe7e61812f9cba5d85f2181c35a33c46bf3a303e39bea888` |

SmoothUnion 安装包只随附样条与凸包两个头文件。需要优化器的应用使用同一提交的 `SplineOptimizer.hpp`。升级时逐文件核对哈希并重跑数值与安装回归。

## L-BFGS

`lbfgs.hpp` 沿用 `/home/zdp/WorkSpace/ubuntu2004/SwarmDevelop/diff-planner-swarm` 的提交 `7e41f0d1d1771aadc3e36e447d321e3bea4e59ff`，保留该来源的求解器修改。归属与 MIT 许可见 [GCOPTER/LICENSE](../GCOPTER/LICENSE)。

| 本仓库文件 | 来源文件 | SHA256 |
|---|---|---|
| `gcopter/include/gcopter/lbfgs.hpp` | `include/DiffSwarm/planning/backend/optimizer/lbfgs.hpp` | `f42f908cea57fb2feabc676826e50bcc038e3459fca5739cb50091b0910c31be` |
