# BONZO training workspace

Binary `BUY` / `SELL` Random Forest training for XAUUSD M5.

- Full documentation: [`../reports/training_guide.md`](../reports/training_guide.md)
- Code: [`../src/bonzo/training/`](../src/bonzo/training/)
- Colab notebook: [`BONZO_Training_Colab.ipynb`](BONZO_Training_Colab.ipynb)
- Configs: [`configs/`](configs/)
- CLI: [`scripts/run_training.py`](scripts/run_training.py)
- Dependencies: [`requirements-training.txt`](requirements-training.txt)

Quick local run from the repository root:

```powershell
.\.venv\Scripts\python.exe BONZO/training/scripts/run_training.py
```

Experiments are written to `training/experiments/<experiment_id>/` and are
ignored by Git. No generated model checkpoint or dataset is committed.
