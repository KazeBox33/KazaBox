"""Build the TinyLLM native module for editable installs and platform wheels."""

from mlx import extension
from setuptools import setup

setup(
    ext_modules=[
        extension.CMakeExtension(
            "kazebox.extensions.tiny_llm_ext._ext", sourcedir="src/kazebox/extensions"
        )
    ],
    cmdclass={"build_ext": extension.CMakeBuild},
)
