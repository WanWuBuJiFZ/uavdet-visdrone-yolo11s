"""uavdet 测试包。

本目录下所有测试都只用合成 fixture：临时目录里的项目、生成的 PNG、
tests.helpers 里的假模型/假验证器；不依赖真实数据集、真实权重或 GPU。

运行方式（项目根目录）：
    .venv/bin/python -m unittest discover -s tests -v
或单个模块：
    .venv/bin/python -m unittest tests.test_integration -v

少数用例需要可选依赖：PyQt6（tests.test_gui）、torch（构造假检查点的用例）、
ultralytics（参数校验用例）；缺失时这些用例/类会自动 skip。
只有 tests/test_integration.py 的 RealModelIntegrationTests 需要真实权重，
且必须通过环境变量 UAVDET_REAL_WEIGHTS 显式开启。
"""
