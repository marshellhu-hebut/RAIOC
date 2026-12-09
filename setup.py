"""Optional editable installation for the anonymous code excerpt."""

from setuptools import find_packages, setup

setup(
    name="frozen-correction-core",
    version="0.1.0",
    description="Anonymized core implementation for frozen multichannel correction",
    packages=find_packages(exclude=("tests", "tests.*")),
    python_requires=">=3.10",
    install_requires=["numpy>=1.26", "pandas>=2.1", "torch>=2.2"],
)
