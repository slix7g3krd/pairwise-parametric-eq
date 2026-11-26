import sys
from pathlib import Path

# 保证无论 pytest 从哪个 cwd / 以何种绝对路径调用，都能 import media.*
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
