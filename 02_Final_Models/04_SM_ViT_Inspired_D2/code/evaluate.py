from pathlib import Path
import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
COMPARISON_CODE = PACKAGE_ROOT / "04_Final_Comparisons_and_Visualizations" / "code"
sys.path.insert(0, str(COMPARISON_CODE))
from evaluate_d2_test import main
if __name__ == "__main__":
    sys.argv.extend(["--models", "sm_guided"])
    main()
