"""Build the TinyLLM and KazeBox prefill modules for editable installs and wheels."""

import sys

from setuptools import setup

if sys.platform == "darwin":
    from mlx import extension

    modules = [
        extension.CMakeExtension(
            "kazebox.extensions.tiny_llm_ext._ext", sourcedir="src/kazebox/extensions"
        ),
        extension.CMakeExtension(
            "kazebox.extensions.prefill._prefill", sourcedir="src/kazebox/extensions/prefill"
        ),
    ]
    setup(ext_modules=modules, cmdclass={"build_ext": extension.CMakeBuild})
else:
    # Torch builds the CUDA operators for the installed driver/toolchain at first use.
    setup()
