from pathlib import Path
import sys
PACKAGE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PACKAGE / "01_Common_Code" / "code"))
from training.train_d2 import main
if __name__ == "__main__":
    sys.argv.extend(["--model", "kl", "--seed", "45", "--output-dir", str(Path(__file__).resolve().parents[1] / "results" / "checkpoints" / "reproduced_run")])
    main()
