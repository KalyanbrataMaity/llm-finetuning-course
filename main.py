"""
main.py
Minimal python script to illustrate how huggingface jobs are run 
using uv scripts
hf jobs run --flavour a10g-small main.py --input_text "'The answer is 42'"
"""

# Dependencies
import sys
import logging as log
import torch
import unsloth
import fire 

# Custom logs handling
root_logger = log.getLogger()
root_logger.setLevel(log.DEBUG)
handler = log.StreamHandler(sys.stdout)
handler.setLevel(log.DEBUG)
formatter = log.Formatter("%(asctime)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
root_logger.addHandler(handler)

def main(input_text: str) -> None:
    
    log.info("--- Environment Diagnostics ---")

    # 1. CUDA version
    if torch.cuda.is_available():
        cuda_version = torch.version.cuda
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
    else:
        cuda_version = "Not available (CPU Mode)"
        gpu_name = "None"
        gpu_count = 0

    # 2. Unsloth version
    unsloth_version = getattr(unsloth.__version__, "Unknown")

    # 3. Miscellaneous
    log.info(f"Pytorch version: {torch.__version__}")
    log.info(f"Unsloth version: {unsloth_version}")
    log.info(f"CUDA version: {cuda_version}")
    log.info(f"GPU name: {gpu_name}")
    log.info(f"GPU count: {gpu_count}")

    # 4. Sample input
    if not isinstance(input_text, str):
        log.error(f"Input text must be a string, got {type(input_text)}")
        raise ValueError("Input text must be a string")
    log.info(f"Input received: {input_text}")
    log.info("--- Diagnostics Complete ---")

# Where the code actually runs
if __name__ == "__main__":
    fire.Fire(main)
