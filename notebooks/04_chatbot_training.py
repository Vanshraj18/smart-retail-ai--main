# %% [markdown]
# # 04 - Chatbot Intent Model Training (Module B3)
#
# Trains the ML fallback classifier used by the hybrid chatbot on
# `data/intents.json`. Edit that file to add/adjust intents, then re-run this.

# %%
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scripts.train_all_models import train_chatbot_model  # noqa: E402

# %%
train_chatbot_model()

# %% [markdown]
# ## Adding a new intent
# Add a new object to the `intents` list in `data/intents.json`:
# ```json
# {
#   "tag": "student_discount",
#   "patterns": ["do you offer student discounts", "student discount code"],
#   "responses": ["Yes! Verify your student status at checkout for 10% off."]
# }
# ```
# Then re-run `train_chatbot_model()` above (or `python scripts/train_all_models.py`).
