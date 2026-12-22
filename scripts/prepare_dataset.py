import subprocess, sys
subprocess.run([sys.executable, "external/PCB-Bank/prepare_data.py", "--split-type", "1cls",
    "--data-folder", "data/raw/PCB-Bank", "--save-folder", "data/processed",
    "--split-file", "external/PCB-Bank/1cls_clear.csv"], check=True)
