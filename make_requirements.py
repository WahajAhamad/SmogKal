"""Run once on YOUR computer:  python make_requirements.py
Pins streamlit, scikit-learn and joblib to the versions you used locally (the saved model only loads on the same scikit-learn)."""
import sys
from importlib.metadata import version
pins = ["streamlit", "scikit-learn", "joblib"]
open("requirements.txt", "w").write("\n".join(f"{p}=={version(p)}" for p in pins) + "\npandas\nnumpy\n")
print(open("requirements.txt").read())
print(f"Your Python is {sys.version_info.major}.{sys.version_info.minor}: choose the same version in Streamlit Cloud > Advanced settings.")
