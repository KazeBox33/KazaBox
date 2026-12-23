"""Build the TinyLLM and KazeBox prefill modules for editable installs and wheels."""

from mlx import extension
from setuptools import setup

setup(
    ext_modules=[
        extension.CMakeExtension(
            "kazebox.extensions.tiny_llm_ext._ext", sourcedir="src/kazebox/extensions"
        ),
        extension.CMakeExtension(
            "kazebox.extensions.prefill._prefill", sourcedir="src/kazebox/extensions/prefill"
        ),
    ],
    cmdclass={"build_ext": extension.CMakeBuild},
)
