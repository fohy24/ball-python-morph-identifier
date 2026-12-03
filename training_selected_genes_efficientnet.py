"""Entry point delegating to the unified training pipeline in `train.py`.

Kept for backward compatibility with existing commands/docs. Prefer calling
`python train.py --help` directly.
"""
from train import main

if __name__ == "__main__":
    main()
