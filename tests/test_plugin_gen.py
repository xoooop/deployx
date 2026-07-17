import pytest
import os
import tempfile
import shutil
from deployx.generator.plugin_gen import (
    PluginGenerator,
    generate_plugin_for_unsupported_ops,
)


def _read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


class TestPluginGenerator:

    @pytest.fixture(autouse=True)
    def setup_teardown(self):
        self.tmpdir = tempfile.mkdtemp()
        yield
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_generates_all_files(self):
        gen = PluginGenerator(
            op_name="MyCustomOp",
            inputs=[("data", (1, 3, 224, 224))],
            outputs=[("output", (1, 10))],
        )
        files = gen.generate(self.tmpdir)

        filenames = [os.path.basename(f) for f in files]
        assert "mycustomop_plugin.h" in filenames
        assert "mycustomop_plugin.cu" in filenames
        assert "CMakeLists.txt" in filenames
        assert "test_mycustomop_plugin.py" in filenames
        assert len(files) == 4

    def test_header_contains_plugin_type(self):
        gen = PluginGenerator(
            op_name="DeformableConv",
            inputs=[("x", (1, 256, 200, 200))],
            outputs=[("y", (1, 256, 200, 200))],
        )
        gen.generate(self.tmpdir)

        h = _read(os.path.join(self.tmpdir, "deformableconv_plugin.h"))
        assert "DeformableConvPlugin" in h
        assert "IPluginV2DynamicExt" in h
        assert "getPluginType()" in h
        assert 'return "DeformableConv"' in h

    def test_cu_file_contains_kernel(self):
        gen = PluginGenerator(op_name="TestOp", inputs=[], outputs=[])
        gen.generate(self.tmpdir)

        cu = _read(os.path.join(self.tmpdir, "testop_plugin.cu"))
        assert "__global__" in cu
        assert "enqueue" in cu
        assert "REGISTER_TENSORRT_PLUGIN" in cu

    def test_cmake_contains_project(self):
        gen = PluginGenerator(op_name="Scatter", inputs=[], outputs=[])
        gen.generate(self.tmpdir)

        cmake = _read(os.path.join(self.tmpdir, "CMakeLists.txt"))
        assert "project(scatter_plugin" in cmake
        assert "TENSORRT_INCLUDE_DIR" in cmake
        assert "TENSORRT_LIBRARY" in cmake

    def test_test_py_checks_registration(self):
        gen = PluginGenerator(op_name="RoiAlign", inputs=[], outputs=[])
        gen.generate(self.tmpdir)

        py = _read(os.path.join(self.tmpdir, "test_roialign_plugin.py"))
        assert "get_plugin_registry" in py
        assert "get_plugin_creator" in py

    def test_workspace_setting(self):
        gen = PluginGenerator(
            op_name="MyOp", inputs=[], outputs=[], workspace_mb=4
        )
        gen.generate(self.tmpdir)

        cu = _read(os.path.join(self.tmpdir, "myop_plugin.cu"))
        assert "4194304" in cu  # 4 * 1024 * 1024 evaluated by f-string

    def test_multi_input_output(self):
        gen = PluginGenerator(
            op_name="MultiIO",
            inputs=[("a", (1, 3)), ("b", (1, 5))],
            outputs=[("c", (1, 8)), ("d", (1, 2))],
        )
        gen.generate(self.tmpdir)

        h = _read(os.path.join(self.tmpdir, "multiio_plugin.h"))
        assert "('c', (1, 8))" in h
        assert "('d', (1, 2))" in h


class TestBatchGeneration:

    @pytest.fixture(autouse=True)
    def setup_teardown(self):
        self.tmpdir = tempfile.mkdtemp()
        yield
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_generate_for_unsupported_ops(self):
        unsupported = ["DeformableConv", "RoiAlign"]
        model_info = {'input_shape': (1, 3, 224, 224)}
        files = generate_plugin_for_unsupported_ops(
            unsupported, model_info, self.tmpdir
        )
        assert len(files) == 8
        assert os.path.isdir(os.path.join(self.tmpdir, "deformableconv"))
        assert os.path.isdir(os.path.join(self.tmpdir, "roialign"))

    def test_empty_unsupported_list(self):
        files = generate_plugin_for_unsupported_ops(
            [], {'input_shape': (1, 3, 224, 224)}, self.tmpdir
        )
        assert files == []
