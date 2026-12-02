"""Build the RULForge package and its scientific model presets."""
from pathlib import Path
from runpy import run_path

from setuptools import find_packages, setup


setup(
    name="rulforge",
    version=run_path(str(Path(__file__).with_name("rulforge") / "_version.py"))["__version__"],
    description="Remaining useful life estimation with PyTorch",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/i82egjur/RULForge",
    project_urls={"Documentation": "https://i82egjur.github.io/RULForge/"},
    python_requires=">=3.7",
    packages=find_packages(include=("rulforge", "rulforge.*")),
    package_data={"rulforge.configs": ["*.json", "methods/*/*.json"]},
    license_files=["third_party/licenses/*"],
    install_requires=["numpy>=1.19.2", "scipy>=1.6.2", "torch>=1.0.1", "scikit-learn>=1.0.2"],
    extras_require={
        "docs": Path(__file__).with_name("docs").joinpath("requirements.txt").read_text(encoding="utf-8").splitlines(),
        "test": ["pandas", "requests", "tqdm"],
        "quantum": ["torchquantum"],
    },
)
