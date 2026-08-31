import os

OUTPUT_DIR = os.environ.get(
    "RADIO_DATA_ROOT",
    "./data_sample/KBS"
) + "/"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
