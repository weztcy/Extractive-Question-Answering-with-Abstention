"""Extractive Question Answering with Abstention package."""

import os

# Avoid multithreaded safetensors slicing access violation in transformers 5.x on Windows
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
