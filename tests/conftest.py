import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Tests never use a real key or network.
os.environ["GROQ_API_KEY"] = ""
