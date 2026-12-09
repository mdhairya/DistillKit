# DistillKit

Train a small teacher and transfer probability targets to a narrower student. Student optimization mixes hard-label cross-entropy with temperature-scaled KL divergence multiplied by the temperature squared. A same-initialization hard-label student provides a comparison.

Python 3.11+ suffices. Run `python distillkit.py` to print held-out accuracy and parameter counts. Run `python -m unittest discover -v` to check finite-difference gradients and a seeded experiment.

`distillkit.py` contains models, loss, training and evaluation. `test_distillkit.py` contains verification. This is pure Python on a small synthetic classification task. Results do not imply a distillation advantage on external datasets or any runtime speedup.
