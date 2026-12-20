# Activate the toolkit's Python environment: $MASTERSET_VENV if set, else ./.venv
source "${MASTERSET_VENV:-$(dirname "${BASH_SOURCE[0]}")/.venv}/bin/activate"
