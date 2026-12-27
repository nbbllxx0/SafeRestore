set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
T12_PYTHON="${T12_PYTHON:-/d/TIM R2/venv_tim/Scripts/python.exe}"
SRC="${SRC:-.}"
SUBMITTED="${SUBMITTED:-../../../input/manuscript/figures}"
mkdir -p data figures logs
"$T12_PYTHON" -W ignore::FutureWarning extract_data.py "$SRC" ../T1/out 2>&1 | tee logs/extract.log
"$T12_PYTHON" -W ignore::FutureWarning make_figures.py 2>&1 | tee logs/figures.log
"$T12_PYTHON" -W ignore::FutureWarning check_figures.py ../T1/out "$SUBMITTED" 2>&1 | tee logs/checks.log
