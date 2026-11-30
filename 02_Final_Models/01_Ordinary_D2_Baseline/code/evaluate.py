from pathlib import Path
import sys
PACKAGE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PACKAGE / "01_Common_Code" / "code"))
from training.evaluate_d2 import main
if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "results"
    checkpoint = folder / "checkpoints" / "best_validation.pt"
    if "baseline" == "baseline": checkpoint = folder / "checkpoints" / "best_validation.pt"
    sys.argv.extend(["--model", "baseline", "--checkpoint", str(checkpoint), "--output-dir", str(folder / "evaluation")])
    main()
