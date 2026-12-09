"""桌面界面的最小中英双语支持。

约定：**中文原文就是 key**，翻译表把中文映射为英文；查不到的 key 原样返回中文，
所以缺翻译时既不会崩溃、也不会出现空标签。只有 GUI 使用本模块；
图表、CLI 输出和报告按设计要求始终是英文。
"""

from __future__ import annotations

__all__ = ["LANGUAGES", "LANGUAGE_LABELS", "set_language", "get_language", "tr",
           "is_supported", "next_language"]

# 支持的语言代码（顺序即切换顺序：中文 → 英文）
LANGUAGES: tuple[str, ...] = ("zh", "en")
# 语言代码 → 按钮上显示的名字（显示的是“可切换到的目标语言”）
LANGUAGE_LABELS: dict[str, str] = {"zh": "中文", "en": "English"}
# 首次启动默认中文；settings.json 里的 language 会覆盖它
DEFAULT_LANGUAGE = "zh"

# 中文 UI 文案 → 英文翻译。键必须与源码里 tr("...") 的入参逐字一致，
# 否则查不到就回落成中文（这是有意的安全兜底）。
_EN: dict[str, str] = {
    ' · 耗时 {0} ms': ' · {0} ms',
    'CSV (*.csv);;所有文件 (*)': 'CSV (*.csv);;All files (*)',
    'PNG 图片 (*.png);;JPEG 图片 (*.jpg)': 'PNG image (*.png);;JPEG image (*.jpg)',
    "PyQt6 未安装，无法启动桌面界面。\n请安装 GUI 依赖：python -m pip install -e '.[gui]'\n（命令行检测/训练/绘图不需要 Qt，可继续使用 python -m uavdet）": "PyQt6 is not installed, so the desktop GUI cannot start.\nInstall the GUI dependencies: python -m pip install -e '.[gui]'\n(CLI detection/training/plotting do not need Qt: python -m uavdet)",
    'PyTorch 权重 (*.pt *.pth);;所有文件 (*)': 'PyTorch weights (*.pt *.pth);;All files (*)',
    'VisDrone 无人机小目标检测桌面界面（PyQt6）': 'VisDrone UAV small-object detection desktop app (PyQt6)',
    'VisDrone2019-DET · 10 类\n键盘/鼠标操作 · 离屏可测': 'VisDrone2019-DET · 10 classes\nKeyboard/mouse · offscreen testable',
    'best.pt 权重': 'best.pt weights',
    'examples:\n  python -m uavdet.app\n  python -m uavdet.app --config configs/project.yaml\n  QT_QPA_PLATFORM=offscreen python -m uavdet.app   # 离屏/无显示环境\n': 'examples:\n  python -m uavdet.app\n  python -m uavdet.app --config configs/project.yaml\n  QT_QPA_PLATFORM=offscreen python -m uavdet.app   # offscreen / headless',
    'formal 正式': 'formal',
    'imgsz 不是整数：{0}': 'imgsz is not an integer: {0}',
    'imgsz 必须是 32 的正整数倍，收到 {0}': 'imgsz must be a positive multiple of 32, got {0}',
    'options 必须是 InferenceOptions，收到 {0}': 'options must be an InferenceOptions instance, got {0}',
    'outputs/<run_id> 目录…': 'outputs/<run_id> directory…',
    'settings.json 不是 JSON 对象，已使用默认参数': 'settings.json is not a JSON object; defaults are used',
    'settings.json 参数非法（{0}），已使用默认参数': 'invalid settings.json parameter ({0}); defaults are used',
    'settings.json 的 imgsz={0} 不是 32 的倍数，已忽略': 'settings.json imgsz={0} is not a multiple of 32; ignored',
    'settings.json 的 max_det={0} 小于 1，已忽略': 'settings.json max_det={0} is below 1; ignored',
    'settings.json 的 {0} 不是字符串，已忽略': 'settings.json {0} is not a string; ignored',
    'settings.json 的 {0} 不是数字，已忽略': 'settings.json {0} is not a number; ignored',
    'settings.json 的 {0} 不是整数，已忽略': 'settings.json {0} is not an integer; ignored',
    'smoke 小样本': 'smoke',
    'torch 不可用：{0}': 'torch is unavailable: {0}',
    'ultralytics 不可用：{0}': 'ultralytics is unavailable: {0}',
    '{0} · {1} · {2}/{3} 阶段完成': '{0} · {1} · {2}/{3} stages complete',
    '{0} 下还没有实验目录（先运行 CLI 训练/验证）': 'no experiment directories under {0} yet (run the CLI training/validation first)',
    '{0} 无法解析：{1}': '{0} cannot be parsed: {1}',
    '{0} 类': '{0} classes',
    '● 任务运行中': '● Task running',
    '● 就绪': '● Ready',
    '⚠ 文件不存在（加载时会报错）：{0}': '⚠ file does not exist (loading will fail): {0}',
    '✔ 文件存在：{0}': '✔ file exists: {0}',
    '五阶段完成': 'All five stages complete',
    '产物齐全：本 run 的审计 / 训练 / 评价 / 测速产物都存在': 'All products present: audit / train / evaluation / benchmark of this run exist',
    '例如 outputs/formal_001/train/weights/best.pt': 'e.g. outputs/formal_001/train/weights/best.pt',
    '启动后自动加载的权重 .pt（可选）': 'weights .pt to load automatically after startup (optional)',
    '自动加载时使用的设备（cpu / 0 / mps）': 'device for the automatic load (cpu / 0 / mps)',
    '保存参数': 'Save settings',
    '保存当前帧': 'Save current frame',
    '停止': 'Stop',
    '共 {0} 张 PNG，标签：{1}': 'Total {0} PNG, tags: {1}',
    '关闭旧模型时出错：{0}': 'failed to close the previous model: {0}',
    '内存图像': 'in-memory image',
    '分类计数（当前图片）': 'Class counts (current image)',
    '分类计数（当前帧）': 'Class counts (current frame)',
    '创建：{0}    更新：{1}': 'Created: {0}    Updated: {1}',
    '刷新': 'Refresh',
    '功 能 导 航': 'N A V I G A T I O N',
    '加载失败（保留上一个有效模型）': 'Load failed (keeping the previous valid model)',
    '加载权重失败 {0}: {1}': 'failed to load weights {0}: {1}',
    '加载模型': 'Load model',
    '加载模型中：{0}': 'Loading model: {0}',
    '参数非法：{0}': 'Invalid parameter: {0}',
    '只能保存 BGR 三通道图像，收到 shape={0}': 'can only save a 3-channel BGR image, got shape={0}',
    '启动提示：': 'Startup notice:',
    '图像必须是 BGR 三通道，收到 shape={0}': 'image must be a 3-channel BGR array, got shape={0}',
    '图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;所有文件 (*)': 'Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;All files (*)',
    '图片为空或不是文件: {0}': 'image is empty or not a file: {0}',
    '图片数：{0}': 'images: {0}',
    '图片检测': 'Image detection',
    '图表': 'Figures',
    '图表缺项（{0}，status={1}）：{2} — {3}': 'Missing figure ({0}, status={1}): {2} — {3}',
    '存在未完成阶段': 'Some stages are incomplete',
    '实例数：{0}': 'instances: {0}',
    '实验': 'Experiment',
    '实验结果': 'Results',
    '导出 CSV': 'Export CSV',
    '导出标注图': 'Export annotated image',
    '导出检测结果 CSV': 'Export detections CSV',
    '尚未加载检测模型，请先在【模型与参数】页加载 10 类权重': 'No detection model loaded yet: load the 10-class weights on the Model & params page first',
    '尚未加载模型：请先在【模型与参数】页加载 10 类权重': 'No model loaded: load the 10-class weights on the Model & params page first',
    '尚未开始视频 / 摄像头检测': 'Video / camera detection has not started',
    '尚未载入实验': 'No experiment loaded',
    '尚未选择图片': 'No image selected',
    '尚未选择权重文件': 'No weights selected',
    '尝试': 'Attempts',
    '就绪': 'Ready',
    '就绪：请先在【模型与参数】页加载 10 类权重': 'Ready: load the 10-class weights on the Model & params page first',
    '已保存图表（figures/<tag>/*.png）': 'Saved figures (figures/<tag>/*.png)',
    '已保存当前帧：{0}': 'Current frame saved: {0}',
    '已保存设置：{0}': 'Settings saved: {0}',
    '已停止，共处理 {0} 帧': 'Stopped, {0} frames processed',
    '已关闭': 'Closed',
    '已刷新：发现 {0} 个实验目录': 'Refreshed: {0} experiment directories found',
    '已加载': 'Loaded',
    '已加载模型': 'Model loaded',
    '已填入最近一次训练的权重：{0}': 'Filled with the most recent trained weights: {0}',
    '已导出 CSV：{0}': 'CSV exported: {0}',
    '已导出标注图：{0}': 'Annotated image exported: {0}',
    '已恢复默认参数（点击【保存参数】后生效）': 'Defaults restored (click Save settings to apply)',
    '已接收帧：0': 'Frames received: 0',
    '已接收帧：{0}': 'Frames received: {0}',
    '已有任务正在运行，请等待结束或先停止': 'A task is already running; wait for it to finish or stop it first',
    '已清除，请重新选择图片': 'Cleared; choose another image',
    '已载入 {0}（{1}×{2}），点击【开始检测】运行模型': 'Loaded {0} ({1}×{2}); click Start detection to run the model',
    '已载入 {0}：{1} 张图表，{2} 条缺失提示': 'Loaded {0}: {1} figures, {2} missing-product notices',
    '已载入 {0}：图表尚未生成': 'Loaded {0}: figures have not been generated yet',
    '开始': 'Start',
    '开始检测': 'Start detection',
    '当前图片目标数：0': 'Objects in current image: 0',
    '当前图片目标数：{0}': 'Objects in current image: {0}',
    '当前已有任务在运行，无法加载模型': 'A task is already running; cannot load a model',
    '当前已有任务在运行，请等待结束或先停止': 'A task is already running; wait for it to finish or stop it first',
    '当前帧目标数：0': 'Objects in current frame: 0',
    '当前帧目标数：{0}': 'Objects in current frame: {0}',
    '当前有任务在运行，无法清除': 'A task is running; cannot clear',
    '当前有任务在运行：请先停止（或等待结束）后再切换模型': 'A task is running: stop it (or wait) before switching models',
    '恢复默认': 'Restore defaults',
    '打开图片': 'Open image',
    '推理参数（与 CLI predict / benchmark 使用同一套取值）': 'Inference parameters (same values as CLI predict / benchmark)',
    '推理尺寸 imgsz': 'Inference size imgsz',
    '推理必须在工作线程中执行；主线程不允许调用 Detector.predict': 'Inference must run on a worker thread; Detector.predict is not allowed on the main thread',
    '提示：': 'Notice:',
    '摄像头': 'Camera',
    '摄像头 {0}': 'Camera {0}',
    '摄像头序号': 'Camera index',
    '数据审计': 'Data audit',
    '数据清单': 'Data manifest',
    '数据集统计': 'Dataset statistics',
    '数量': 'Count',
    '无人机目标检测': 'UAV object detection',
    '无人机航拍小目标检测系统': 'UAV small-object detection system',
    '无人机航拍小目标检测系统 · uavdet': 'UAV small-object detection system · uavdet',
    '无法写入设置文件 {0}: {1}': 'cannot write the settings file {0}: {1}',
    '无法创建主窗口：{0}: {1}': 'cannot create the main window: {0}: {1}',
    '无法创建检测器 {0}: {1}': 'cannot create the detector {0}: {1}',
    '无法创建视频/摄像头采集对象': 'cannot create the video/camera capture object',
    '无法打开输入源：{0}': 'cannot open the input source: {0}',
    '无法汇总 run（{0}: {1}）': 'cannot summarise the run ({0}: {1})',
    '无法编码图像为 {0}: {1}': 'cannot encode the image as {0}: {1}',
    '无法解码图片（格式不受支持或文件损坏）: {0}': 'cannot decode the image (unsupported format or corrupt file): {0}',
    '无法读取图片 {0}: {1}': 'cannot read the image {0}: {1}',
    '无法读取实验': 'cannot read the experiment',
    '无法读取实验目录': 'cannot read the experiment directory',
    '无法读取设置 {0}（{1}）；已使用默认参数': 'cannot read settings {0} ({1}); defaults are used',
    '无法读取输出目录 {0}: {1}': 'cannot read the output directory {0}: {1}',
    '最近实验 best.pt': 'Most recent best.pt',
    '期望类别：{0} 类（{1}）': 'Expected classes: {0} ({1})',
    '未加载': 'Not loaded',
    '未找到 configs/project.yaml，界面使用代码默认值（相对当前目录）': 'configs/project.yaml was not found; the GUI uses code defaults (relative to the current directory)',
    '未指定权重文件，无法加载模型': 'No weights file given; cannot load a model',
    '未知': 'unknown',
    '未载入图表': 'No figures loaded',
    '未选择图片': 'No image selected',
    '未选择实验': 'No experiment selected',
    '未选择视频文件': 'No video file selected',
    '标注绘制失败，显示原图：{0}': 'annotation drawing failed; showing the original frame: {0}',
    '检测中：{0}': 'Running: {0}',
    '检测中：{0} …': 'Running: {0} …',
    '检测中：{0} … 点击【停止】结束': 'Running: {0} … click Stop to finish',
    '检测器工厂返回了 None': 'the detector factory returned None',
    '检测失败：{0}': 'Detection failed: {0}',
    '检测完成：{0} 个目标{1}': 'Detection finished: {0} objects{1}',
    '检测权重（必须是本项目训练的 10 类模型）': "Detection weights (must be this project's 10-class model)",
    '检测结果明细（按置信度降序）': 'Detections (sorted by confidence)',
    '模型与参数': 'Model & params',
    '模型加载失败：{0}': 'Model load failed: {0}',
    '模型：{0} · {1}': 'Model: {0} · {1}',
    '模型：未加载': 'Model: not loaded',
    '正在停止…': 'Stopping…',
    '正在加载模型：{0}（device={1}）': 'Loading model: {0} (device={1})',
    '没有可导出的标注图，请先执行检测': 'Nothing to export: run a detection first',
    '没有可导出的检测结果，请先执行检测': 'Nothing to export: run a detection first',
    '没有可显示的图像': 'No image to display',
    '没有已保存的 PNG 图表': 'No saved PNG figures',
    '没有找到任何实验的 train/weights/best.pt，请先完成训练': 'No train/weights/best.pt found in any experiment; train a model first',
    '测速': 'Speed',
    '测速摘要': 'Speed summary',
    '测速：mean {0} ms · p95 {1} ms · FPS {2} · device {3}': 'Speed: mean {0} ms · p95 {1} ms · FPS {2} · device {3}',
    '浏览…': 'Browse…',
    '清除': 'Clear',
    '状态': 'Status',
    '状态未知': 'Unknown status',
    '状态：{0}': 'Status: {0}',
    '目录不存在：{0}': 'directory does not exist: {0}',
    '类别': 'Class',
    '结束时间': 'Finished at',
    '缺失产物（figures 阶段当前状态 {0}）：figures/<tag>/*.png — 尚未生成图表': 'Missing product (figures stage is {0}): figures/<tag>/*.png — no figures generated yet',
    '缺失产物（{0} 阶段当前状态 {1}）：{2} — {3}': 'Missing product ({0} stage is {1}): {2} — {3}',
    '缺少 manifest.json：这不是本项目生成的实验目录，无法确认阶段状态': 'manifest.json is missing: this is not a run directory produced by this project, so the stage states cannot be confirmed',
    '置信度': 'Confidence',
    '置信度阈值 conf': 'Confidence threshold conf',
    '英文名': 'English name',
    '覆盖本地 settings.json 路径（默认 <app_data_root>/settings.json）': 'Override the local settings.json path (default <app_data_root>/settings.json)',
    '视频 (*.mp4 *.avi *.mov *.mkv *.m4v);;所有文件 (*)': 'Video (*.mp4 *.avi *.mov *.mkv *.m4v);;All files (*)',
    '视频/摄像头检测失败：{0}': 'Video / camera detection failed: {0}',
    '视频与摄像头': 'Video & camera',
    '视频文件': 'Video file',
    '视频文件不存在：{0}': 'video file does not exist: {0}',
    '视频文件或摄像头逐帧检测；停止与关闭都会释放采集资源': 'Frame-by-frame detection on a video file or camera; stop and close both release the capture',
    '视频检测中：{0}': 'Video detection running: {0}',
    '训练': 'Train',
    '设备 (cpu / mps / 0)': 'Device (cpu / mps / 0)',
    '评价划分：{0}': 'Evaluation split: {0}',
    '评价器：{0} {1}': 'Evaluator: {0} {1}',
    '该 run 没有 evaluation/metrics.json，指标显示 N/A（不是 0）': 'This run has no evaluation/metrics.json, so the metrics show N/A (not 0)',
    '请先填写或选择 10 类训练权重文件': 'Fill in or select the 10-class trained weights first',
    '请先填写或选择训练权重路径': 'Fill in or select the weights path first',
    '请先打开一张图片': 'Open an image first',
    '请先选择或填写实验目录': 'Select or enter an experiment directory first',
    '请先选择视频文件，或切换到摄像头输入': 'Select a video file first, or switch the input to camera',
    '请点击【打开图片】选择一张图片': 'Click Open image to choose an image',
    '读取 run 目录：阶段状态、验证指标、已保存图表与缺失产物提示': 'Read a run directory: stage states, validation metrics, saved figures and missing-product notices',
    '调整参数后可点击【保存参数】，再点击【加载模型】': 'Adjust the parameters, click Save settings, then click Load model',
    '载入': 'Load',
    '输入已结束，共处理 {0} 帧': 'Input finished, {0} frames processed',
    '输入：{0}': 'Input: {0}',
    '输入：未选择视频文件': 'Input: no video file selected',
    '输入：摄像头 {0}': 'Input: camera {0}',
    '输入：未选择': 'Input: none',
    '还没有可保存的帧，请先开始检测': 'No frame to save yet; start a detection first',
    '选择 mp4 / avi / mov 视频文件…': 'Select an mp4 / avi / mov video file…',
    '选择 outputs/<run_id> 目录后点击【载入】': 'Select an outputs/<run_id> directory, then click Load',
    '选择单张图片，加载 10 类模型检测并导出标注图 / CSV': 'Pick one image, run the 10-class model and export the annotated image / CSV',
    '选择实验目录': 'Select experiment directory',
    '选择要检测的图片': 'Choose an image to detect',
    '选择视频文件': 'Select video file',
    '选择视频文件或摄像头后点击【开始】': 'Select a video file or camera, then click Start',
    '选择训练权重': 'Select training weights',
    '选择训练权重，设置 conf / iou / max_det / imgsz / device 并保存': 'Pick trained weights, set conf / iou / max_det / imgsz / device and save',
    '逐类指标': 'Per-class metrics',
    '逐轮训练 CSV': 'Per-epoch training CSV',
    '配置文件无法加载（{0}）；界面使用代码默认值': 'Cannot load the config file ({0}); the GUI uses code defaults',
    '释放采集资源失败：{0}': 'failed to release the capture: {0}',
    '错误': 'Error',
    '阶段': 'Stage',
    '阶段状态（来自 manifest.json）': 'Stage states (from manifest.json)',
    '项目 YAML 配置（默认自动查找 configs/project.yaml）': 'Project YAML config (configs/project.yaml is discovered automatically)',
    '验证指标': 'Validation metrics',
    '验证指标（metrics.json 原值 ×100，仅显示层换算）': 'Validation metrics (raw ×100 from metrics.json; display-layer conversion only)',
    '验证评价': 'Validation',
    '（继续使用上一个有效模型）': '(keeping the previous valid model)',
    '（见下方缺失提示）': '(see the missing-product notices below)',
    '（选择实验目录）': '(select an experiment directory)',
}

# 进程内的当前语言。GUI 是单实例，所以用模块级全局即可；
# 所有页面都通过 tr() 读它，切换语言后重建界面就能整体生效。
_current = DEFAULT_LANGUAGE


def is_supported(language: str) -> bool:
    """判断语言代码是否受支持（``zh`` / ``en``）。

    参数:
        language: 待检查的语言代码。
    返回:
        受支持返回 True，否则 False；用于 settings.json 的容错校验。
    """
    return str(language) in LANGUAGES


def set_language(language: str) -> str:
    """切换界面语言（``zh`` 或 ``en``），返回实际生效的语言。

    参数:
        language: 目标语言代码；非法值不会被接受。
    返回:
        生效语言代码；非法输入回落为 :data:`DEFAULT_LANGUAGE`（中文）。
    """
    global _current
    # 只接受受支持的语言；非法值静默回落默认中文，避免界面卡在未知状态
    _current = str(language) if is_supported(language) else DEFAULT_LANGUAGE
    return _current


def get_language() -> str:
    """返回当前界面语言代码（``zh`` / ``en``），供界面与测试查询。"""
    return _current


def next_language(language: str | None = None) -> str:
    """返回“另一种语言”，用于右上角切换按钮。

    参数:
        language: 当前语言；省略时读模块全局 ``_current``。
    返回:
        当前是中文则返回 ``en``，否则返回 ``zh``。
    """
    current = language or _current
    return "en" if current == "zh" else "zh"


def tr(text: str) -> str:
    """把中文 UI 文案翻译成当前语言。

    参数:
        text: 源码里写的中文文案（同时也是翻译表的 key）。
    返回:
        英文模式下返回查表结果；查不到或当前是中文时，原样返回 ``text``。
        这种“缺翻译回落原文”的行为保证界面永远不会出现空字符串。
    """
    if _current == "en":
        # 英文模式才查表；查不到就返回中文原文
        return _EN.get(text, text)
    # 中文模式不需要查表，直接返回原文
    return text
