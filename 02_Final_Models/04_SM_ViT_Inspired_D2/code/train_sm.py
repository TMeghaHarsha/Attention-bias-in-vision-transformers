from pathlib import Path
import sys
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from train_d2_experiment import main
if __name__ == "__main__":
    sys.argv.extend(["--model", "sm_guided", "--run-id", "sm_guided_adaptation_reproduction" ])
    main()
