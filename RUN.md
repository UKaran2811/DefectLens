# Run VisionForge on your PC

Needs Python 3.10-3.12, Node 20+ and Git. Run commands from this folder.

    python -m venv .venv
    .venv\Scripts\Activate.ps1        # Windows
    source .venv/bin/activate         # macOS / Linux
    pip install -r requirements.txt
    pip install -e .
    cp .env.example .env
    pytest

Data: get PCB-Bank (see data/README.md) into data/raw/PCB-Bank/, so that paths look like data/raw/PCB-Bank/pcb1/Data/Images/...

    git clone https://github.com/SSRheart/PCB-Bank.git external/PCB-Bank
    python scripts/prepare_dataset.py
    python scripts/validate_dataset.py
    python scripts/train_anomaly_model.py --subsets pcb1
    python scripts/evaluate_vision.py --subsets pcb1

The first training run downloads ResNet18 weights, so it needs internet.
The split file expects all seven subsets; a missing one stops the prepare step.

Start (two terminals, the first with the venv active):

    uvicorn visionforge.api.main:app --reload
    cd frontend; npm install; npm run dev

Open the address Vite prints (usually http://localhost:5173).
