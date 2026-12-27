# Tests and summaries: project environment. Record regeneration and the three record analyses: package versions of requirements-original-versions.txt
#   uv venv --python 3.12 venv_orig; uv pip install --python venv_orig/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -r requirements-original-versions.txt
P="${P:-/d/TIM R2/venv_tim/Scripts/python.exe}"
T1='tim_r2/T1'
export KOLEKTOR_SDD2_ROOT='data/kolektor_sdd2' SAFERESTORE_ARCHIVE='.' PYTHONDONTWRITEBYTECODE=1
