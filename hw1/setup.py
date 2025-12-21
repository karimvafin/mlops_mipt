from setuptools import setup, find_packages
from glob import glob

so_files = glob("mac_op/python/mac_op_core*.so")

setup(
    name="mac-op",
    version="0.1",
    description="Linear algebra utilities with Python bindings",
    packages=find_packages(),
    package_data={
        "mac_op": ["python/*.so"],
    },
)