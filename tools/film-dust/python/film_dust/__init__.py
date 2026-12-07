"""Offline development tools for RAWmakase's experimental monochrome film dust detection.

Python prepares data, trains, evaluates and exports weights. It never decodes a scan
for training tensors, and nothing here is part of inference: the shipped
`film-dust` program and RAWmakase run the exported ONNX model natively. See
docs/film-dust.md.
"""

LABEL_CLEAN = 0
LABEL_DEFECT = 1
LABEL_IGNORE = 255
