# 手势检测微调与对比实验

_2026-11-29 制定的个人使用场景实验协议；2026-12-02 更新执行状态。实际结果见 [测试结果](TEST_RESULTS.md)。_

---

## 🎯 目标与当前状态

保留可运行的游戏交互系统作为基线，补充本人多批次手势数据，微调 YOLO11n，评估检测与分类表现。YOLO11 支持自定义目标检测训练；本项目选择 nano 尺寸控制显存和推理开销，不宣称其一定优于其他网络。[^1]

| 内容 | 状态 |
| --- | --- |
| 当前交互基线源码快照 | `experiments/baseline_rules_v1/source.zip` |
| GPU 环境 | RTX 4070 Laptop，8GB，CUDA 推理检查通过 |
| 采集、人工复核、数据导出工具 | 已实现 |
| 微调、离线预测、比较和绘图工具 | 已实现，正式测试已执行 |
| 本人真实采集数据 | 1151 张采集，1133 张批准，18 张排除 |
| 微调权重与检测指标 | 两组训练及 285 张独立测试图评估已完成 |
| 本人游戏实验 | 待检测器接入实时系统后测量 |

模型推理检查只证明环境可运行，不能写成完成微调或报告检测分数。单人数据的结论限定为该人员、多批次条件下的使用表现；未来增加其他人员时另设跨人员实验。

## 🗂️ 数据和标注流程

```mermaid
flowchart TB
    accTitle: Gesture Dataset Experiment Workflow
    accDescr: Human review separates candidate annotations from ground truth. Capture sessions define independent training, validation and final test splits.
    capture["本人多批次采集"] --> proposals["提示类别与关键点生成候选框"]
    proposals --> review["逐张人工检查类别和完整手框"]
    review --> export["审核哈希与拍摄批次隔离"]
    export --> train["训练批次：更新模型权重"]
    export --> val["验证批次：选模型与阈值"]
    export --> test["测试批次：最终评估"]
    train --> checkpoint["冻结最佳验证权重"]
    val --> checkpoint
    checkpoint --> test
```

### 类别定义

| ID | 类别 | 标注与演示约定 |
| ---: | --- | --- |
| 0 | `pinch` | 拇指和食指接触，采用本人实际操作的捏合姿态，与握拳明显区分 |
| 1 | `open_palm` | 手掌展开，四指伸展 |
| 2 | `fist` | 四指弯曲成拳，与捏合姿态区分 |
| 3 | `victory` | 食指和中指伸展，其余手指弯曲 |

每个框覆盖完整可见的手部：包括手腕连接处和所有可见指尖，不包含大段前臂。左右手使用相同四类。过渡姿态如果无法归入四类，跳过该图或作为确实无目标类别的负样本，不能强行套用当前提示类别。有多只目标手时必须全部标注。

候选类别来自采集时的动作提示，框来自 MediaPipe 关键点范围；这两者都可能错误。候选文件在 `proposals/`，人工确认后才进入 `labels/`，不能用候选标注直接充当测试真值。

### 采集安排

完整安排见 `data/collection_plan.csv`。先使用人员编号 `p01`，共 12 个独立批次，每批依次采集四种姿态与无手背景；默认每段 10 秒、每秒约 2 帧，每批约 100 张。实际计数以导出清单为准。

| 批次 | 用途 | 光照 |
| --- | --- | --- |
| s01、s02 | train | 正常 |
| s03、s04 | train | 偏亮 |
| s05、s06 | train | 偏暗 |
| s07、s08、s09 | val | 分别正常、偏亮、偏暗 |
| s10、s11、s12 | test | 分别正常、偏亮、偏暗 |

每段姿态缓慢覆盖中心、四角、远近距离和轻微转动。左右手可轮流单独出现；尽量保留手指细节，避免为了“强光样本”拍成全白图。独立批次应实际改变拍摄时间、位置、背景或光线布置；不能把同一段录像拆成多个名字来绕过隔离。最终约 50%/25%/25% 按批次划分，具体图片比例以统计为准。

先关闭占用摄像头的手势控制程序，在普通 PowerShell 启动第一批：

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\capture_dataset.py' --session s01 --person p01 --split train --condition normal
```

按空格开始。每种姿态有 3 秒准备时间，然后采集 10 秒；自动进入下一种。最后一段需让两只手离开画面。按 Q 可保留已采集部分并退出。程序只保存本地数据，不发送游戏输入。重复批次名会被拒绝，避免覆盖原图。

中断后可在相同命令末尾增加 `--resume` 安全续采：保留原图、原标签和记录，从新编号继续，重新走一遍姿态顺序。续采不能更改该批次的人员、光照标签或 train/val/test 分配。

随时查看进度和下一条操作命令：

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\dataset_status.py'
```

连续录制剩余批次可运行以下命令。每批都会停在等待空格的画面，先按该批次的光照要求调整环境，再开始；一批自动结束后打开下一批。按 Q 退出或关闭采集窗口会停止队列并保留照片。已有照片但缺少完成标记的批次会暂停队列，需要检查后单独续采，不会自动覆盖。

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\capture_remaining.py' --start s02
```

### 人工复核

全部采集后可连续复核：程序从第一张未完成决策的图开始，一批处理完自动进入下一批。按 Q 退出时保留进度，下次继续同一条命令即可。

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\review_remaining.py'
```

单独处理一个批次：

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\review_dataset.py' --session s01
```

| 操作 | 用途 |
| --- | --- |
| 1 / 2 / 3 / 4 | 修改选中框的类别，同时设置新框类别；只有一个框时默认选中 |
| 鼠标拖动 | 添加一个手框 |
| X | 清空候选框并重新绘制 |
| U | 撤销最后一个框 |
| 0 | 明确确认当前图中没有四类目标 |
| Enter 或 S | 人工批准并保存，进入下一张 |
| N / B / Q | 保存排除决定 / 上一张 / 退出 |

有框和类别都正确时可直接按 Enter。候选框缺失时应手工补框。空标签必须先明确按 0，不能因检测器漏检就直接当作背景。复核后记录图像与标签 SHA256；之后修改任何一项都需要重新复核。

类别错但框正确时，点击框选中后直接按 1/2/3/4 修改，无需重画。N 用于确实无法辨认、严重模糊或不适合使用的图，记录在 `excluded.json`，不会当作负样本训练。清楚的手势即使自动框漏了也应补框保留。重新检查已经决定的图可用单批次命令加 `--all`。导出前，所有已捕获图像都必须有有效的批准或排除记录。

全部批次复核完成后导出：

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\prepare_dataset.py'
```

仅导出已审核样本，保持原批次 train/val/test 分配；精确重复图像不能跨集合出现。每个集合必须具备四类目标。生成 `data/gesture_v1/dataset.yaml`、带来源与哈希的 `manifest.json` 及分类别、条件、人员、批次计数。YOLO 标签采用归一化中心坐标与宽高格式。[^2]

精确哈希检查不能发现所有近似重复，仍需遵守真实批次隔离。数据集目录不允许覆盖，修改数据后应导出 `gesture_v2` 等新版本。

## 🧪 实验设计

| 编号 | 方法 | 学习或改动 |
| --- | --- | --- |
| E0 | MediaPipe + 几何规则 | 冻结预训练关键点模型，固定规则阈值 |
| E1 | YOLO11n 基础微调 | 从相同 COCO 预训练权重开始，四类任务适配，关闭本协议的数据增强 |
| E2 | YOLO11n 增强微调 | 与 E1 同数据、种子、优化器和预算，仅启用下述增强 |

微调通过带标签图像和损失函数更新网络权重，区别于原型的 C 键阈值校准。Ultralytics 的预训练 `.pt` 加载与自定义数据训练流程见官方文档。[^3]

| 共同设置 | 初始配置 |
| --- | --- |
| 输入尺寸 | 640 |
| batch | 8 |
| 最多 epochs | 60 |
| 优化器 | AdamW |
| lr0 / lrf | 0.001 / 0.01 |
| patience | 15，基于验证集 |
| seed | 第一轮 42，预算允许后补 43、44 |
| Windows workers | 0 |
| AMP | GPU 训练启用 |

E2 增强设置：HSV 色调 0.015、饱和度 0.4、明度 0.45；旋转 12°、平移 0.08、缩放 0.25、错切 2°、水平翻转概率 0.5。两组均关闭 mosaic、mixup、上下翻转和 copy-paste，以减少额外变量。这些是预先指定的待验证设置，不能预先声称其提高性能。

### 训练命令

使用独立 `.venv-train`，不会改变已调好的摄像头交互环境：

```powershell
& 'F:\dl_lab\final\.venv-train\Scripts\python.exe' 'F:\dl_lab\final\tools\train_detector.py' --experiment basic --seed 42
& 'F:\dl_lab\final\.venv-train\Scripts\python.exe' 'F:\dl_lab\final\tools\train_detector.py' --experiment augmented --seed 42
```

训练读取 train，早停与最佳 checkpoint 选择读取 val。脚本校验导出数据的哈希，并保存配置、初始权重哈希、数据清单哈希、代码哈希和软件环境。已有运行不会覆盖，失败时先检查保留的记录。模型产物在 `experiments/runs/`，协议记录在 `experiments/protocols/`。测试集不参与模型训练、阈值选择和最佳 epoch 选择。

## 📊 离线预测与比较

### 同一测试集上的三组预测

规则基线在原 `.venv` 运行，YOLO 在 `.venv-train` 运行。规则输出的置信度固定为 1，没有学习得到的手势分数；默认捏合阈值 0.35，若要调整，应只使用训练/验证数据并记录参数。

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\predict_dataset.py' --backend rules --output 'F:\dl_lab\final\experiments\predictions\rules.json'
& 'F:\dl_lab\final\.venv-train\Scripts\python.exe' 'F:\dl_lab\final\tools\predict_dataset.py' --backend yolo --weights 'F:\dl_lab\final\experiments\runs\yolo11n_basic_seed42\weights\best.pt' --output 'F:\dl_lab\final\experiments\predictions\basic.json'
& 'F:\dl_lab\final\.venv-train\Scripts\python.exe' 'F:\dl_lab\final\tools\predict_dataset.py' --backend yolo --weights 'F:\dl_lab\final\experiments\runs\yolo11n_augmented_seed42\weights\best.pt' --output 'F:\dl_lab\final\experiments\predictions\augmented.json'
```

默认设备是 CPU，便于在同一机器上比较两种管线的 CPU 耗时；GPU 推理应另存为独立记录并标明设备。计时包括预处理、网络推理和框生成，排除模型加载、磁盘读图和游戏输入，不能称为游戏端到端响应时间。

```powershell
& 'F:\dl_lab\final\.venv\Scripts\python.exe' 'F:\dl_lab\final\tools\compare_experiments.py' --predictions 'F:\dl_lab\final\experiments\predictions\rules.json' 'F:\dl_lab\final\experiments\predictions\basic.json' 'F:\dl_lab\final\experiments\predictions\augmented.json'
```

共同评价使用 IoU ≥ 0.5 下的类别感知匹配，给出 precision、recall、micro/macro F1、逐类指标、按光照分组指标、混淆矩阵和耗时。类别错误同时计为 FP 与 FN；背景上的错误检测计为 FP。比较工具要求各方法使用相同的数据版本、相同集合及完整图像列表。

生成 `comparison.csv`、`metrics.json`、macro F1 柱图和各方法混淆矩阵。这里的 F1 不等于 mAP。YOLO 训练日志中的验证 mAP 与规则方法的固定阈值 F1 应分别报告，不放在同一指标列里。

冻结最终方案后，可单独计算每个检测器的测试 mAP；以下为基础微调组，增强组替换权重和输出目录即可：

```powershell
& 'F:\dl_lab\final\.venv-train\Scripts\python.exe' 'F:\dl_lab\final\tools\validate_detector.py' --weights 'F:\dl_lab\final\experiments\runs\yolo11n_basic_seed42\weights\best.pt' --split test --output 'F:\dl_lab\final\experiments\detector_eval\basic_test'
```

用于调参时改用 `--split val` 并另设输出目录。生成验证图和 `evaluation.json`，记录 mAP50、mAP50-95、权重哈希与数据版本。

### 游戏系统评估

离线检测改进不代表游戏操作一定更好。取得可信的四类 checkpoint 后，再接入现有控制系统，沿用相同指针映射、左右手追踪及安全释放逻辑，比较人工点击、拖动部署、朝向调整和按键触发的成功率。

建议固定关卡与目标位置，为每种方法安排相同数量的点击、部署和按键任务，交替方法顺序降低练习效应；记录失败类型、误触发、意外松开与是否完成。若使用视频估算响应时间，报告视频帧率、起止事件定义及分辨率，不把网络推理耗时直接代替响应时间。当前还未完成检测模型接入或这组游戏测量。

## 📝 报告与复现材料

最终报告应包含：真实数据来源和本人采集说明、手框与类别定义、批次划分、网络结构、迁移学习策略、硬件与超参数、训练曲线、独立测试结果、光照与角落失败案例、本人实时演示视频，以及代码 Git 链接。说明 Google、Ultralytics、PyTorch 等外部组件及本项目自己实现的模块；不能把调用预训练模型、阈值校准、脚本检查写成完成微调。

需要保留的证据包括：采集 metadata、逐帧记录、人工复核哈希、数据集 manifest、协议 JSON、原始训练日志、最终权重哈希和未改写的预测文件。若补充多个训练种子，报告每个种子及均值/标准差；若仅一个种子，应说明该限制。

## 🔗 参考

[^1]: Ultralytics. “YOLO11.” https://docs.ultralytics.com/models/yolo11/
[^2]: Ultralytics. “Object detection datasets.” https://docs.ultralytics.com/datasets/detect/
[^3]: Ultralytics. “Train mode.” https://docs.ultralytics.com/modes/train/
