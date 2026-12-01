"""Build the RULForge package and its scientific model presets."""
from setuptools import find_packages, setup


setup(
    name="rulforge",
    version="0.1.0",
    description="Remaining useful life estimation with PyTorch",
    python_requires=">=3.7",
    packages=find_packages(include=("rulforge", "rulforge.*")),
    package_data={"rulforge.configs": ["*.json", "methods/*/*.json"]},
    license_files=["third_party/licenses/*"],
    install_requires=["numpy", "scipy", "torch", "scikit-learn"],
)
