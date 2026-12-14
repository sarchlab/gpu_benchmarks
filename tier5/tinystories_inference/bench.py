from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama_common"))
from collect import single

if __name__ == "__main__":
    single("tinystories_inference")
