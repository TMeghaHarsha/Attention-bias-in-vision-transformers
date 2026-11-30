from pathlib import Path
import sys
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from train_d2_experiment import main
if __name__ == "__main__":
    sys.argv.extend(["--model", "multitask", "--run-id", "multitask_lam1_reproduction", "--lambda-seg", "1.0"])
    main()
