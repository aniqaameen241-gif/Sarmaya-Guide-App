"""
Dependency manifest for Sarmaya Guide.

This file documents and checks the Python packages used by app.py.
For standard installation, run the commands below from the project folder:

    python -m pip install -r requirements.txt

If you only have app.py and this requirements.py file, install with:

    python -m pip install streamlit numpy pandas plotly

Then launch the application with:

    streamlit run app.py
"""

REQUIRED_PACKAGES = {
    "streamlit": ">=1.35.0",
    "numpy": ">=1.26.0",
    "pandas": ">=2.0.0",
    "plotly": ">=5.20.0",
}


def print_install_command() -> None:
    """Print a pip command for installing the application's dependencies."""
    packages = " ".join(
        f'"{name}{version}"' for name, version in REQUIRED_PACKAGES.items()
    )
    print(f"python -m pip install {packages}")


def check_dependencies() -> bool:
    """Return True if all required packages are importable."""
    import importlib.util

    missing = [
        package for package in REQUIRED_PACKAGES
        if importlib.util.find_spec(package) is None
    ]
    if missing:
        print("Missing dependencies:", ", ".join(missing))
        print_install_command()
        return False
    print("All Sarmaya Guide dependencies are installed.")
    return True


if __name__ == "__main__":
    check_dependencies()
