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
