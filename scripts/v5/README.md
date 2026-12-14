# v5 本机验证

从仓库根目录执行。依赖经 SHA-256 固定的本地 v4 候选 11。样例原图、模型、签名产物与原始证据不进 Git。不要在已签名的应用或其硬链接目录里就地修改文件。打包脚本只写新目录，默认使用 analyze，仅诊断。fuse 仅供明确标为实验的本地候选。

```bash
export PYTHONDONTWRITEBYTECODE=1
D="$PWD/build/v5-depth"
R="$PWD/build/v4-quantization/runtime-candidate-12"
P="$R/python/bin/python3.12"
python3 -B scripts/v4/storage_budget.py --reserve-mib 512 -- swift build -c release
python3 -B scripts/v5/freeze.py
bash scripts/v5/diagnose.sh A B
PYTHONPATH=Runtime "$P" -B scripts/v5/test-depth.py
PYTHONPATH=Runtime "$P" -B scripts/v5/test-contract.py
PYTHONPATH=Runtime "$P" -B scripts/v5/review-alignment.py A B
```

复核 review.jpg 和 report.json 后，才制作启用辅助融合的本地对照。重跑必须使用新目录，保持基线不变。首次准备会临时生成 24 MP PNG，诊断模式只保留摘要和工作图。两组照片都在同一个工作区预算内。

```bash
"$P" -B scripts/v5/package-runtime.py "$D/runtime" --mode fuse
"$P" -B scripts/v4/build-app.py "$D/runtime" "$D/离线 测试/Rebuild3D v5.app" \
  --binary .build/release/Rebuild3D --bundle-id org.rebuild3d.v5depth --display-name 'Rebuild3D v5 Depth Preview'
bash scripts/test.sh -c release
swift package clean
"$P" -B scripts/v5/measure.py "$D/runtime" A-off-1 A-fuse-1 B-fuse-1 B-off-1 \
  A-fuse-2 A-off-2 B-off-2 B-fuse-2 A-off-3 A-fuse-3 B-fuse-3 B-off-3
"$P" -B scripts/v5/summarize.py --gallery A B
"$P" -B scripts/v5/compare-baseline.py A B
```

新任务从原件读入，进程树按 250 ms 采样，端到端的应用等待时间另测。每个新任务只在成功、校验 USDZ 及保存内容摘要后压缩实验目录。保留下来的检查点仅供复查，不能用作速度样本的缓存。照片角度由模型相机决定，转台按展示坐标 30° 步进。表格中的轮廓是照片人工粗描，独立于模型结果，但这些照片也参与了相机估计。

单独登记外部样本时，用 python3 -B scripts/v5/freeze.py 数据集代号 目录。Agisoft 公共示例使用 python3 -B scripts/v5/independent.py，只按字节范围读取 8 个 JPG，验证 ZIP 目录摘要与每个文件 CRC。任何组别的图像无辅助数据时都不能冒充独立深度测试组。

## 补充验收及压缩

scripts/v5/acceptance.sh 在完成首批 12 次后串行执行外部样本、v4 同环境对照、故障注入和稳定性实验。H 是 B 中不带视差的五张原件，J 来自 D-skull-v3-auto.rebuild3d 的 12 份 JPEG，I 的两份质量对照通过 withhold.py 从第一张移除辅助图，随后用完整原件走原版 v5 组件。v4 与 v5 同机对照使用 A-off-4 和 B-off-4。B-analyze-1 和 B-fuse-5 只做回退检查，不计入三轮中位数。

补充数据集要在运行 acceptance.sh 前登记一次。I 组严格保留原始预登记与独立审核历史。重跑这些已使用的样本只能作复查。

```bash
python3 -B scripts/v5/independent.py
python3 -B scripts/v5/freeze.py J build/v3-oneclick/delivery/D-skull-v3-auto.rebuild3d/images
PYTHONPATH=scripts/v5 python3 -B - <<'PY'
from freeze import OUT, inspect, json
photos = json.loads((OUT/'B/photos.json').read_text())[1:6]
assert all(not row['found'] for row in inspect('H', photos))
PY
```

```bash
bash scripts/v5/acceptance.sh
"$P" -B scripts/v5/compact.py
bash scripts/v5/build-probes.sh
"$P" -B scripts/v5/retry.py Retry01 --high .213
```

compact.py 仅处理本轮 measurements 中已验证且留有 retained.json 的成品。只有 USDZ 除 ZIP 时间字段外逐字节相同时才共享文件。timestamp-delta.json 记录原始时间字节与两份摘要，脚本会即时验证可恢复性。若需原始容器，执行下列命令，目标路径必须不存在。

```bash
"$P" -B scripts/v5/compact.py --restore "$D/measurements/A-off-2" "$D/restored.usdz"
```

retry.py 使用 v4 的测试探针，唯一额外动作是转发进程级 MPS 分配器限制。此探针用于触发真实分配错误，保留正式协调器的重试判断。只清理测试项目里已失效或完成阶段的可再生大文件。不能等同于低内存真机或生产窗口自动出现了资源不足。

以下步骤串行执行。新目录不得与旧记录重名，失败时保留日志。offline.sb 是 prepare-offline-ui.py 生成的进程级沙盒，只约束本次测试进程。

```bash
"$P" -B scripts/v5/audit-retry.py Retry01 --reduce
"$P" -B scripts/v4/prepare-offline-ui.py "$D/offline" --app "$D/离线 测试/Rebuild3D v5.app"
"$P" -B scripts/v5/recovery.py 1
bash scripts/v5/build-app-check.sh
"$P" -B scripts/v5/check-app-model.py 1
"$P" -B scripts/v5/audit-sources.py AppModel01
export PYTHONPATH=Runtime PYTORCH_ENABLE_MPS_FALLBACK=0
export REBUILD3D_RASTER_LIBRARY="$D/runtime/worker/rebuild3d_worker/raster.dylib"
export REBUILD3D_UV_LAYOUT_LIBRARY="$D/runtime/worker/rebuild3d_worker/uv_layout.dylib"
"$P" -B -m unittest discover -s Runtime/tests
```

恢复测试使用 B 的隔离副本，结束时自动压缩本次测试副本。audit-retry.py 传入 --reduce 才压缩重试副本。两项均保留原项目、日志和新导出的 USDZ。AppModel 测试静态链接仓库内的 Swift 代码，使用同一应用内组件和默认协调器，另建对象重开项目。三种来源视图用 RealityKit 读入，用 CPU 光栅化检查材质。此步骤不能替代真实窗口验收。

```bash
"$P" -B scripts/v5/relocate.py 1
bash scripts/v5/independent-stability.sh
```

relocate.py 仅适用于之前新建的 AppModel01 测试副本。会在验证后导出生成日志，移除副本中已成功发布的任务缓存，搬移项目并让相同的只读测试文件共享存储。独立稳定性检查沿用 I-fuse-1 的留出配置，要求重跑得到与之前逐数组相同的预测；不重新筛选或修改独立组。

## 最终审核

```bash
"$P" -B scripts/v5/footprint.py
"$P" -B scripts/v5/review-geometry.py
"$P" -B scripts/v5/damaged-payload.py
python3 -B scripts/v5/freeze.py C59 build/datasets/mcneel/source/Shoe-Photos
bash scripts/v5/conventional.sh 01
"$P" -B scripts/v5/audit-conventional.py 1 --reduce
"$P" -B scripts/v5/check-draft.py
"$P" -B scripts/v5/audit.py
"$P" -B scripts/v5/compact-diagnostics.py
```

audit.py 面向这轮固定的 01 号本机实验及冻结候选，输出 audit.json。程序正常退出表示证据完整。是否通过数值门槛以 numericalGate 为准，人工成品和实际窗口须分开审核。compact-diagnostics.py 使用 SHA-256 确认相同的诊断文件后共享存储，移除可再生的工作图与扰动预测，保留所有原件、原始辅助数据、拟合、网格、贴图成品、视角对照和验收记录。压缩后可直接重跑 audit.py、footprint.py、review-geometry.py 和 damaged-payload.py。重新测量务必使用独立任务和原图。
