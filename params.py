import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Read the parameters file
__path = os.path.join(BASE_DIR, "params.json")

with open(__path, "r") as f:
    __data = json.load(f)

SR = __data["SR"]
USERS_DB_PATH = os.path.join(BASE_DIR, __data["USER_PARAMS_PATH"])
TEXT_SIM_THRESHOLD = __data["TEXT_SIM_THRESHOLD"]
SPK_SIM_THRESHOLD = __data["SPK_SIM_THRESHOLD"]
SPOOF_THRESHOLD = __data["SPOOF_THRESHOLD"]
PROMPT_WORDS = __data["PROMPT_WORDS"]
