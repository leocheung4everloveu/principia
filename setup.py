"""Compatibility shim for legacy pip (<21.3) editable installs; metadata lives in pyproject.toml."""
from setuptools import find_packages, setup

setup(
    name="principia",
    version="0.2.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    entry_points={"console_scripts": ["principia=principia.cli:main"]},
)
