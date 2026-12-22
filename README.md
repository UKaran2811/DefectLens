# DefectLens — VLM-Powered PCB Quality Inspection & Defect Intelligence

> DefectLens is a multimodal PCB inspection prototype that combines industrial computer vision, a vision-language model (VLM), deterministic inspection rules, and human review. It detects and localizes visible printed-circuit-board (PCB) anomalies, explains evidence in natural language, and creates traceable inspection reports.

**Project type:** Computer Vision + Vision-Language Models (VLM) + GenAI  
**Target industry:** Electronics manufacturing, PCB assembly, industrial quality assurance  
**Primary dataset:** [PCB-Bank](https://github.com/SSRheart/PCB-Bank)  
**Initial scope:** Offline inspection of PCB images across seven PCB subsets; no connection to live production equipment.

---

## What is built

A working local prototype:

- Anomaly detection with a PatchCore-style baseline (ResNet18 features), with suspicious regions drawn as boxes.
- Deterministic review rules, structured reports, human review and an audit log.
- Optional VLM questions and report summaries through any OpenAI-compatible vision API.
- FastAPI backend, React screen, dataset and evaluation scripts, and a Colab training notebook.

**Not built yet:** automatic defect-type classification (`predicted_class` and `confidence` are `null`; the inspector picks the class), the human-verified VQA benchmark, and deployment. Sections 1 to 12 describe the wider design. To run the project, go to [section 17](#17-setup-and-installation).

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Problem Statement](#2-problem-statement)
- [3. Project Objectives](#3-project-objectives)
- [4. Scope and Non-Goals](#4-scope-and-non-goals)
- [5. Dataset: PCB-Bank](#5-dataset-pcb-bank)
- [6. Defect Taxonomy](#6-defect-taxonomy)
- [7. Key Features](#7-key-features)
- [8. End-to-End Inspection Workflow](#8-end-to-end-inspection-workflow)
- [9. System Architecture](#9-system-architecture)
- [10. AI/ML and VLM Design](#10-aiml-and-vlm-design)
- [11. Dataset Preparation](#11-dataset-preparation)
- [12. VLM Evaluation Set](#12-vlm-evaluation-set)
- [13. Technology Stack](#13-technology-stack)
- [14. Database Design](#14-database-design)
- [15. API Design](#15-api-design)
- [16. Repository Structure](#16-repository-structure)
- [17. Setup and Installation](#17-setup-and-installation)
- [18. Evaluation Strategy](#18-evaluation-strategy)
- [19. Safety, Limitations, and Data Governance](#19-safety-limitations-and-data-governance)
- [20. Testing Strategy](#20-testing-strategy)
- [21. Development Roadmap](#21-development-roadmap)
- [22. Current Status](#22-current-status)
- [23. Future Enhancements](#23-future-enhancements)
- [24. Learning Outcomes](#24-learning-outcomes)
- [25. Dataset Attribution and Citation](#25-dataset-attribution-and-citation)
- [26. License](#26-license)

---

## 1. Project Overview

Printed circuit boards are used in computers, consumer electronics, automotive systems, industrial controllers, and many other products. Manufacturing defects such as scratches, missing components, contamination, burnt areas, misplaced parts, and physical damage can affect product reliability.

DefectLens is designed as an AI-assisted inspection workflow. It uses a computer-vision model to identify and localize visible anomalies. A VLM then interprets the image together with structured detector results and produces a grounded explanation. A deterministic rules layer turns configured inspection criteria into a review recommendation, while a human inspector makes the final disposition.

The system deliberately separates responsibilities:

- **Computer vision** detects and localizes visual anomalies.
- **VLM / GenAI** describes visible evidence, answers questions about the image, and drafts inspection reports.
- **Rules engine** evaluates explicit, versioned inspection criteria.
- **Human inspector** reviews evidence and records the final decision.

The VLM is not treated as a source of pixel-accurate defect localization or the sole authority for pass/fail decisions.

### Example interaction

An inspector uploads a PCB image and asks:

> "Inspect this board. Identify visible defects, describe where they appear, and prepare a quality report."

Illustrative response structure:

```json
{
  "inspection_id": "PCB-INSP-0001",
  "pcb_subset": "pcb4",
  "overall_anomaly_status": "anomaly_detected",
  "detected_regions": [
    {
      "region_id": "R1",
      "predicted_class": "scratch",
      "confidence": 0.91,
      "location": {
        "x_min": 120,
        "y_min": 84,
        "x_max": 260,
        "y_max": 172
      },
      "evidence_source": "computer_vision_model"
    }
  ],
  "vlm_summary": "A scratch-like surface anomaly is visible in the highlighted region.",
  "inspection_recommendation": "human_review_required",
  "final_decision": null
}
```

This is a proposed schema example, not an actual model result. Coordinates, confidence values, and explanations must come from implemented and evaluated components.

---

## 2. Problem Statement

PCB inspection requires attention to small visual differences across complex layouts. Inspectors may need to find a defect, determine its location and type, compare it with quality criteria, and document the result. A basic image classifier can say that an image looks anomalous, but it may not explain which region is affected or provide an auditable report.

DefectLens aims to assist this process by:

- Detecting normal versus anomalous PCB images.
- Localizing anomalous regions using available pixel-level masks and/or a trained localization model.
- Mapping regions to the PCB-Bank defect taxonomy where the available annotations support it.
- Allowing inspectors to ask natural-language questions about the image.
- Generating evidence-grounded summaries and structured inspection reports.
- Recording model versions, rule versions, inspector feedback, and final decisions.

The first version is a research and portfolio prototype. It is not a certified automated optical inspection (AOI) system and does not replace qualified inspection.

---

## 3. Project Objectives

1. Use PCB-Bank as the primary industrial anomaly dataset.
2. Build a reproducible data-loading and preprocessing pipeline for the seven PCB subsets.
3. Establish a visual anomaly-detection baseline using normal training images and normal/anomalous test images.
4. Evaluate pixel-level localization against the provided anomaly masks.
5. Investigate defect-category prediction where the source annotations support class-level labels.
6. Integrate a VLM that can describe image evidence and answer a controlled set of PCB-inspection questions.
7. Build a mask-grounded question-answer evaluation set because PCB-Bank does not provide native conversational VQA annotations.
8. Generate structured inspection reports with explicit evidence references and uncertainty.
9. Provide a human-review dashboard and persistent inspection history.
10. Evaluate computer vision, VLM responses, and workflow reliability independently.

---

## 4. Scope and Non-Goals

### Minimum viable product (MVP)

- PCB image upload and selection of PCB subset/profile.
- Support for the PCB-Bank `pcb1` through `pcb7` subsets.
- Normal/anomalous image classification or anomaly scoring.
- Anomaly-region visualization using model outputs and ground-truth masks during evaluation.
- A VLM interface for image description and evidence-based inspection questions.
- Structured report generation with schema validation.
- Human review, comments, and recorded disposition.
- An inspection history dashboard.

### Recommended implementation stages

**Stage 1 — Dataset and vision baseline**

- Prepare PCB-Bank using the official split protocol where possible.
- Train/evaluate a baseline anomaly-detection method.
- Visualize anomaly maps and compare them with ground-truth masks.

**Stage 2 — VLM inspection assistant**

- Pass the full PCB image and selected crops to a VLM.
- Provide model-generated regions as structured context.
- Ask the VLM to describe only visible evidence and distinguish observation from inference.

**Stage 3 — Operational workflow**

- Add inspector review, defect annotations, report persistence, and audit history.
- Create a small quality dashboard with defect counts and model performance summaries.

### Non-goals for the first version

- Controlling or stopping a real PCB production line.
- Claiming compliance with an industrial quality standard.
- Inferring electrical functionality from a photograph.
- Treating a VLM-generated statement as proof that a PCB is defective or safe.
- Claiming complete defect coverage beyond the selected dataset and supported taxonomy.
- Converting pixel areas into physical dimensions without calibrated imaging metadata.

---

## 5. Dataset: PCB-Bank

### 5.1 Primary dataset

**PCB-Bank repository:** https://github.com/SSRheart/PCB-Bank

PCB-Bank is an industrial PCB anomaly-detection collection assembled from publicly available datasets. According to its repository README, it contains:

- **6,749 PCB images** in total.
- **5,352 normal images**.
- **1,397 anomalous images**.
- **7 PCB subsets**, named `pcb1` through `pcb7`.
- Pixel-level anomaly masks for anomalous samples.
- Different defect taxonomies across subsets.

The seven subsets originate from multiple sources: PCB1–PCB4 are from VisA, PCB5 is from RealIAD, and PCB6–PCB7 are derived from the VISION PCB2 subset. As a result, image appearance, defect types, and annotation conventions may differ across subsets.

### 5.2 Dataset composition

Counts and defect names below are reproduced from the PCB-Bank repository README. Validate the downloaded copy and its file counts before training.

| Subset | Source dataset | Normal samples | Anomalous samples | Defect classes listed by PCB-Bank |
|---|---|---:|---:|---|
| PCB1 | VisA | 1,004 | 100 | Bent, Melt, Scratch, Missing |
| PCB2 | VisA | 1,001 | 100 | Bent, Melt, Scratch, Missing |
| PCB3 | VisA | 1,006 | 100 | Bent, Melt, Scratch, Missing |
| PCB4 | VisA | 1,005 | 100 | Burnt, Scratch, Missing, Damage, Extra, Wrong Place, Dirt |
| PCB5 | RealIAD | 445 | 493 | Scratch, Missing parts, Presence of foreign objects, Contamination |
| PCB6 | VISION | 505 | 425 | Missing IC, Missing HD06-7, Missing US9, Missing T5, Missing IC2, Missing D2 |
| PCB7 | VISION | 386 | 79 | Missing Switch |
| **Total** | — | **5,352** | **1,397** | — |

> **Note:** the upstream split file `1cls_clear.csv` lists 6,467 images. It has 493 normal and 445 anomalous images for PCB5 (the table above appears to swap these), and 374 normal and 274 anomalous for PCB6. Report the counts you actually use.

### 5.3 Data files and annotations

The repository currently exposes these key files:

- `README.md` — dataset description, download instructions, split details, citation, and licence statement.
- `prepare_data.py` — script for reorganizing the dataset into the documented training/test folder structure.
- `id2class.py` — mapping from mask pixel IDs to defect class names for the multi-class masks.
- `1cls_clear.csv` — a split CSV file in the repository.
- `PCBBank_samples.png` — example dataset image.

The downloaded dataset is organized by PCB subset. The original data contains image and mask directories. The official preparation script creates a MVTec-AD-style structure for the 1-class setup, with `train`, `test`, and `ground_truth` directories. Normal-image masks are not stored because they are not needed for anomaly localization evaluation.

### 5.4 Download and access notes

Follow the instructions in the [official PCB-Bank README](https://github.com/SSRheart/PCB-Bank) for dataset retrieval. The repository README provides a BaiduYun download link and access code. It also notes that PCB5 and PCB6 have additional access instructions involving the dataset maintainers. Check the upstream instructions for the latest availability and requirements before planning experiments.

Do not commit the full dataset to this project repository. Keep the data outside Git and document how to obtain it.

### 5.5 Official preparation command

After downloading and arranging the raw dataset and split file as described upstream, run the official preparation script:

```bash
python prepare_data.py \
  --split-type 1cls \
  --data-folder /path/to/PCB-Bank \
  --save-folder /path/to/PCB-Bank-processed \
  --split-file /path/to/1cls_clear.csv
```

The script reorganizes images into normal training and normal/anomalous testing directories and copies anomaly masks into `ground_truth`. Review the script and split CSV before running it; the paths must correspond to your local download.

### 5.6 Dataset licence and provenance

The PCB-Bank repository states that its data is released under **CC BY 4.0**. Since PCB-Bank aggregates data originating from VisA, RealIAD, and VISION, retain attribution to PCB-Bank and verify the upstream terms for each component dataset before redistribution or other uses. The licence statement in the dataset repository should not be interpreted as automatically overriding third-party terms.

---

## 6. Defect Taxonomy

PCB-Bank does not use one identical list of defect classes for all seven subsets. The repository's `id2class.py` maps mask IDs as follows:

| Subset | Mask ID → class mapping |
|---|---|
| PCB1 | 1 Bent; 2 Melt; 3 Scratch; 4 Missing |
| PCB2 | 1 Bent; 2 Melt; 3 Scratch; 4 Missing |
| PCB3 | 1 Bent; 2 Melt; 3 Scratch; 4 Missing |
| PCB4 | 1 Burnt; 2 Scratch; 3 Missing; 4 Damage; 5 Extra; 6 Wrong Place; 7 Dirt |
| PCB5 | 1 Scratch; 2 Missing parts; 3 Presence of foreign objects; 4 Contamination |
| PCB6 | 1 Missing IC; 2 Missing HD06-7; 3 Missing US9; 4 Missing T5; 5 Missing IC2; 6 Missing D2 |
| PCB7 | 1 Missing Switch |

Mask ID `0` represents background. The exact mapping should be loaded from the upstream `id2class.py` or maintained in a versioned local configuration rather than hard-coded independently in multiple services.

### Taxonomy design recommendation

For the first implementation, preserve the original subset-specific labels. Do not merge labels such as `Missing`, `Missing parts`, and `Missing IC` into one class unless you explicitly define and validate a cross-subset mapping. A hierarchical taxonomy can be introduced later, for example:

- `surface_damage`: scratch, burnt, dirt, contamination, damage
- `deformation`: bent, melt
- `component_presence_or_placement`: missing, missing parts, missing IC, missing switch, extra, wrong place
- `foreign_object`: presence of foreign objects

This hierarchy is a project design proposal, not a replacement for the official mask IDs.

---

## 7. Key Features

| Feature | Purpose | Suggested implementation |
|---|---|---|
| PCB image upload | Accept inspection images | FastAPI upload validation |
| Subset/profile selection | Select `pcb1`–`pcb7` context and label map | PostgreSQL product profile |
| Anomaly detection | Determine whether an image differs from normal examples | Anomalib-supported or other suitable anomaly model |
| Anomaly localization | Highlight suspicious pixels/regions | Segmentation/anomaly map compared with masks |
| Defect class mapping | Map mask/model IDs to subset-specific labels | Versioned taxonomy config |
| VLM inspection questions | Ask natural-language questions about an image | Vision-language model API or local model |
| Evidence-grounded explanation | Explain predicted regions without fabricating details | Constrained VLM prompt using detector output |
| Structured report | Generate a consistent inspection record | Pydantic schema + LLM narrative fields |
| Human review | Confirm/correct the AI-assisted result | React review interface |
| Inspection analytics | View anomaly counts and defect trends | PostgreSQL queries and charts |

---

## 8. End-to-End Inspection Workflow

1. The inspector selects a PCB subset/profile (`pcb1`–`pcb7`) and uploads an image.
2. The backend validates the image type, size, dimensions, and readability.
3. The image is stored and assigned an inspection ID.
4. The vision model produces an anomaly score and, where supported, an anomaly map or region prediction.
5. The service converts model outputs into a common coordinate convention and maps supported labels using the selected subset taxonomy.
6. The VLM receives the image or selected crops plus structured model output and the user's question.
7. The VLM drafts an explanation and report fields. It must distinguish directly visible evidence from model predictions and uncertainty.
8. A deterministic validation layer checks report structure and ensures all referenced region IDs exist.
9. The rules engine assigns a recommendation such as `review_required`, `anomaly_detected`, or `no_anomaly_detected`; this is not a certified product disposition.
10. A human inspector reviews the original image, anomaly overlay, model output, and explanation.
11. The inspector records a decision, corrections, and comments.
12. The system saves the image references, model version, prompt version, rule version, report, and review event for traceability.

---

## 9. System Architecture

```mermaid
flowchart TD
    A[Inspector] --> B[React Inspection Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Image Validation and Storage]
    D --> E[Preprocessing and PCB Profile]
    E --> F[Vision Anomaly Detection / Localization]
    F --> G[Anomaly Score, Map and Regions]
    G --> H[Subset-Specific Defect Taxonomy]
    G --> I[VLM Image Understanding and Q&A]
    H --> I
    J[PCB Profile and Inspection Rules] --> I
    I --> K[Structured Report Builder]
    K --> L[Pydantic Validation and Rule Checks]
    L --> M[Human Review]
    M --> N[Confirm / Correct / Reinspect]
    N --> O[(PostgreSQL Inspection History)]
    O --> P[Quality Dashboard and Evaluation]
```

### Architectural principles

- The detector/localizer is responsible for model-based regions and anomaly scores.
- The VLM is responsible for image-level descriptions and user-facing explanations.
- The VLM may not invent defect coordinates, confidence values, or mask-derived measurements.
- Any class label supplied to the VLM must be identified as a model prediction unless verified by a human.
- Rules are deterministic, versioned, and testable outside the LLM.
- A human decision is stored separately from an AI recommendation.

---

## 10. AI/ML and VLM Design

### 10.1 Establish a baseline first

PCB-Bank documents a **1-class anomaly-detection setup**: train on normal samples and test on both normal and anomalous samples. The upstream README says PCB1–PCB4 follow the VisA split setting, while 200 normal samples from PCB5, PCB6, and PCB7 are used for training, with remaining samples for testing.

Start by following the upstream 1-class split to make results comparable with the dataset's intended protocol. Record any deviations. Do not create random train/test splits across the same source images without checking for leakage.

Possible baseline approaches include:

- A pretrained feature-extraction plus anomaly scoring method.
- An Anomalib-supported model appropriate for industrial anomaly detection.
- A segmentation/localization-capable anomaly method to produce pixel anomaly maps.

Select one baseline and get the data pipeline and metrics working before adding more models.

**Implemented baseline:** images are resized to 448 × 448 and ResNet18 `layer2` and `layer3` features are compared with a memory bank of up to 20,000 randomly sampled normal patches. 90% of the normal training images build the bank. The threshold is the 99th percentile of the peak scores on the other 10%. One model is saved per PCB subset.

### 10.2 Anomaly localization and defect type

PCB-Bank provides pixel-level masks for anomalous samples. Use those masks to evaluate localization. The upstream 1-class preparation script binarizes nonzero mask pixels into a single anomaly mask; its separate `id2class.py` maps multi-class mask IDs to defect names.

Important distinction:

- A **binary anomaly mask** answers where anomalous pixels are.
- A **multi-class mask** may additionally identify the defect type, subject to subset-specific mappings.
- A **model prediction** is not a ground-truth label.

If the prepared 1-class output contains only binary masks, use the original annotation files and class mapping for class-specific experiments. Do not expect the binarized output alone to preserve defect categories.

### 10.3 VLM integration

The VLM should be a reasoning and communication layer, not the only visual detector. Provide it with:

- The original PCB image, resized appropriately for the selected VLM.
- Optional crops of detector-highlighted regions.
- Structured anomaly scores and region coordinates.
- The selected PCB subset and its allowed defect labels.
- The user's inspection question.
- A strict response schema and instruction to state uncertainty.

Example prompt requirements:

```text
You are assisting a human PCB quality inspector.
Use the supplied image and structured model findings only.
Do not invent defect classes, pixel coordinates, confidence values,
physical dimensions, or electrical properties.
Separate directly visible observations from model predictions.
If the image is unclear or the evidence is insufficient, say so.
Do not make the final manufacturing release decision.
Return the requested JSON schema and cite the supplied region IDs.
```

Possible VLM capabilities to test:

- PCB scene description.
- Explanation of a detector-highlighted crop.
- Natural-language question answering about visible components and suspected anomalies.
- Comparison of a normal reference image and an inspection image.
- Drafting an inspection report from the supplied findings.

The VLM's responses should be tested against a human-reviewed question-answer set (see [VLM Evaluation Set](#12-vlm-evaluation-set)).

### 10.4 Structured report generation

Use Pydantic to validate a schema similar to:

```python
from typing import Literal
from pydantic import BaseModel, Field

class RegionFinding(BaseModel):
    region_id: str
    predicted_class: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    bbox_xyxy: list[float] | None = None
    evidence_source: Literal["vision_model", "human_inspector"]
    explanation: str

class InspectionReport(BaseModel):
    inspection_id: str
    pcb_subset: Literal["pcb1", "pcb2", "pcb3", "pcb4", "pcb5", "pcb6", "pcb7"]
    anomaly_status: Literal["anomaly_detected", "no_anomaly_detected", "uncertain"]
    findings: list[RegionFinding]
    summary: str
    recommendation: Literal["review_required", "reinspect", "no_anomaly_detected"]
    human_decision: Literal["accepted", "rejected", "reinspect"] | None = None
```

Adapt the schema to the actual output format of the selected model. Validate numeric ranges, allowed class names, and region references on the backend.

---

## 11. Dataset Preparation

### 11.1 Keep the source and processed data separate

Suggested local layout:

```text
data/
├── raw/
│   └── PCB-Bank/              # Downloaded source data; do not commit
├── split_files/
│   └── 1cls_clear.csv         # Split file from the upstream repository
├── processed/
│   └── 1cls/                  # Output generated by prepare_data.py
├── metadata/
│   ├── subset_summary.csv
│   └── class_mapping.json
└── samples/                   # Small approved demo samples only
```

### 11.2 Obtain the dataset preparation code

Clone the official repository or download its preparation files:

```bash
git clone https://github.com/SSRheart/PCB-Bank.git external/PCB-Bank
```

Use the upstream `prepare_data.py`, `id2class.py`, and split CSV rather than reimplementing the split without reason.

### 11.3 Run the official 1-class preparation

```bash
python external/PCB-Bank/prepare_data.py \
  --split-type 1cls \
  --data-folder data/raw/PCB-Bank \
  --save-folder data/processed \
  --split-file external/PCB-Bank/1cls_clear.csv
```

Expected output follows this general structure:

```text
data/processed/1cls/
├── pcb1/
│   ├── train/
│   │   └── good/
│   ├── test/
│   │   ├── good/
│   │   └── bad/
│   └── ground_truth/
│       └── bad/
├── pcb2/
├── pcb3/
├── pcb4/
├── pcb5/
├── pcb6/
└── pcb7/
```

The official script creates folders for all seven subsets. Confirm the actual files and counts after preparation.

### 11.4 Validate the prepared data

Before training, write and run a validation script that checks:

- Each subset has the expected train/test directories.
- The split contains no missing image files.
- Every anomalous test image has the expected mask file.
- Mask dimensions align with the corresponding image dimensions.
- Masks contain expected values and are not unexpectedly empty.
- The number of files per subset matches the local download and split file.
- Normal samples are not incorrectly assigned anomalous masks.
- No duplicate or near-duplicate samples leak across train and test.

Save a reproducible summary (counts by subset, split, and label) to `data/metadata/subset_summary.csv`.

### 11.5 Preserve binary and multi-class annotations separately

The official 1-class preparation script converts nonzero mask pixels to 255, producing a binary anomaly mask. This is useful for binary localization evaluation but discards the original class IDs in that processed mask.

For class-aware experiments, retain the original multi-class masks and use the official `id2class_map` from `id2class.py`. Store both annotation forms when possible:

- `mask_binary`: normal vs anomalous pixel ground truth.
- `mask_multiclass`: subset-specific defect ID map.

Do not recreate a multi-class mask from a binarized mask; the original class information cannot be recovered from it.

---

## 12. VLM Evaluation Set

### Important dataset limitation

PCB-Bank is an industrial anomaly-detection dataset, not a ready-made conversational VQA dataset. It provides PCB images, normal/anomalous labels, pixel-level masks, and defect-class mappings, but it does **not** provide a native set of natural-language questions and ground-truth answers for VLM evaluation.

Therefore, DefectLens must not report a VQA accuracy score on PCB-Bank as though the dataset supplied official question-answer annotations.

### Build a small, mask-grounded QA benchmark

Create a curated evaluation file from held-out images. For each selected image, an annotator should review the original image, mask, subset, and official class mapping, then write a small set of questions and verified answers.

Suggested question categories:

| Category | Example question | Expected evidence |
|---|---|---|
| Image-level status | "Does this sample contain an annotated anomaly?" | Image label / mask presence |
| Defect category | "Which defect class is annotated in this region?" | Original multi-class mask and `id2class.py` mapping |
| Localization | "Where is the anomalous area?" | Ground-truth mask or region coordinates derived from it |
| Visual description | "Describe the visible appearance of the highlighted region." | Image crop, reviewed by annotator |
| Evidence consistency | "Does the highlighted region overlap the annotated anomaly?" | Predicted region and ground-truth mask |
| Uncertainty | "Can the image support a confident defect identification?" | Human judgement and image quality |

A suitable JSONL record format:

```json
{
  "sample_id": "pcb4_test_000123",
  "subset": "pcb4",
  "image_path": "data/processed/pcb4/test/bad/example.png",
  "mask_path": "data/processed/pcb4/ground_truth/bad/example_mask.png",
  "question_id": "Q003",
  "question_type": "defect_category",
  "question": "Which defect category is annotated in the highlighted region?",
  "ground_truth_answer": "Scratch",
  "evidence": {
    "source": "original_multiclass_mask_and_id2class_mapping",
    "region_id": "GT-R1"
  },
  "answerable": true,
  "review_status": "human_verified"
}
```

The sample record is illustrative; adapt paths and region representation to the actual dataset. Do not fabricate class answers for a binary-only mask. If the question cannot be answered from the image and available annotations, mark it as unanswerable or exclude it.

### Benchmark construction guidelines

- Use held-out test samples only for final reporting.
- Avoid writing questions that leak the answer in the wording.
- Include normal images and anomalous images.
- Include answerable and unanswerable questions.
- Balance question types and subsets where sample counts allow.
- Have a human review the ground truth and answer wording.
- Keep the QA annotation file separate from model-generated outputs.
- Document how many questions were created, by whom, and how they were verified.

### Suggested evaluation split

Create training/development QA examples only if you plan to prompt-tune or fine-tune a model. Keep a separate untouched evaluation set for model comparison. The original PCB-Bank test split should remain the basis of visual anomaly evaluation; do not tune model parameters on the final test annotations.

---

## 13. Technology Stack

| Layer | Suggested technology | Responsibility |
|---|---|---|
| Programming | Python | Data pipeline, inference, evaluation, backend |
| Deep learning | PyTorch | Vision model training and inference |
| Anomaly detection | Anomalib or another selected implementation | Image-level anomaly scoring and localization |
| Image processing | OpenCV, Pillow, NumPy | Validation, preprocessing, overlays |
| VLM | Hosted vision-language API or locally hosted VLM | Visual question answering and explanation |
| API backend | FastAPI | Image, inspection, report, and review endpoints |
| Schema validation | Pydantic | Validate detections, QA output, and reports |
| Database | PostgreSQL / Supabase | Inspections, findings, feedback, users, rule versions |
| Image storage | Local storage for development; object storage for deployment | Original images, crops, overlays |
| Frontend | React.js | Inspection upload, image viewer, report review |
| Evaluation | scikit-learn + custom mask metrics | Classification and localization metrics |
| Testing | Pytest | Unit, API, and integration tests |
| Experiment tracking | MLflow or Weights & Biases (optional) | Model configs and experiment results |

Choose a VLM based on image resolution support, cost, rate limits, privacy requirements, latency, and licence. Record the exact provider and model identifier in each experiment. Avoid hard-coding a model name into the README as if it were a permanent requirement.

---

## 14. Database Design

> **Implemented:** two tables, `inspections` (findings, report, review and versions stored as JSON) and `audit_events`. SQLite is the default; PostgreSQL is configurable but untested. The tables below are the fuller target design.

Suggested relational entities:

### `pcb_profiles`

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| subset_code | VARCHAR | `pcb1` through `pcb7` |
| display_name | VARCHAR | Human-readable PCB profile |
| taxonomy_version | VARCHAR | Version of subset-specific class mapping |
| is_active | BOOLEAN | Whether profile is available |

### `inspections`

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| profile_id | UUID | PCB profile |
| source_image_path | TEXT | Stored original image path |
| annotated_image_path | TEXT | Optional overlay path |
| anomaly_status | VARCHAR | `anomaly_detected`, `no_anomaly_detected`, `uncertain` |
| anomaly_score | FLOAT | Model score, if available |
| model_version | VARCHAR | Vision model/checkpoint version |
| vlm_model | VARCHAR | VLM provider/model identifier |
| prompt_version | VARCHAR | Prompt template version |
| created_at | TIMESTAMP | Inspection time |

### `inspection_findings`

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| inspection_id | UUID | Parent inspection |
| region_id | VARCHAR | Stable region reference |
| defect_class | VARCHAR | Predicted or human-confirmed class |
| confidence | FLOAT | Optional model confidence |
| bbox_json | JSONB | Optional bounding box |
| mask_path | TEXT | Optional predicted region mask |
| evidence_source | VARCHAR | `vision_model` or `human_inspector` |
| explanation | TEXT | Finding explanation |

### `inspection_reports`

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| inspection_id | UUID | Parent inspection |
| report_json | JSONB | Validated structured report |
| recommendation | VARCHAR | AI/workflow recommendation |
| human_decision | VARCHAR | Final human disposition, nullable until reviewed |
| reviewer_comment | TEXT | Review notes |
| reviewed_at | TIMESTAMP | Review time |

### `qa_annotations`

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| sample_id | VARCHAR | Dataset sample reference |
| question | TEXT | Curated question |
| question_type | VARCHAR | QA category |
| ground_truth_answer | TEXT | Human-verified answer |
| evidence_json | JSONB | Mask, class-map, and region references |
| answerable | BOOLEAN | Whether evidence supports an answer |
| review_status | VARCHAR | Annotation review state |

### `audit_events`

Store important state changes, including report creation, inspector corrections, final decisions, and model/prompt/rule version references. Keep user identity and timestamps for traceability.

---

## 15. API Design

Suggested REST endpoints. Final paths and request schemas may evolve during implementation.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/inspections` | Create inspection and upload PCB image |
| GET | `/api/v1/inspections/{inspection_id}` | Retrieve inspection details |
| POST | `/api/v1/inspections/{inspection_id}/analyze` | Run vision inference |
| POST | `/api/v1/inspections/{inspection_id}/ask` | Ask a VLM question about the image |
| POST | `/api/v1/inspections/{inspection_id}/report` | Generate structured draft report |
| POST | `/api/v1/inspections/{inspection_id}/review` | Save human decision and feedback |
| GET | `/api/v1/profiles` | List PCB subset profiles |
| GET | `/api/v1/analytics/summary` | Retrieve inspection and defect summaries |
| GET | `/api/v1/health` | Health check |

Also implemented: `GET /api/v1/inspections/{inspection_id}/image?annotated=true`. The question endpoint currently uses only `question`; `region_ids` and `include_full_image` are ignored.

### Example VLM question request

```json
{
  "question": "Describe the highlighted anomaly without assuming its physical cause.",
  "region_ids": ["R1"],
  "include_full_image": true
}
```

### Example review request

```json
{
  "decision": "reinspect",
  "reviewer": "inspector_name",
  "corrected_classes": [{"region_id": "R1", "defect_class": "Scratch"}],
  "comment": "Please verify under the inspection microscope."
}
```

Validate allowed decisions, region IDs, class labels, and user permissions server-side. The VLM must not directly call the review endpoint or approve a report.

---

## 16. Repository Structure

```text
DefectLens/
├── README.md, RUN.md, pyproject.toml, requirements.txt, .env.example, .gitignore
├── configs/
│   ├── pcb_taxonomy.json
│   └── prompts/pcb_inspection_v1.txt
├── data/                 # raw, processed, metadata, qa_annotations
├── artifacts/            # pcb1.pt ... pcb4.pt, vision_metrics.json, split_used.csv
├── notebooks/            # put DefectLens_Colab.ipynb here
├── scripts/              # prepare, validate, train, evaluate_vision, evaluate_vlm
├── src/defectlens/
│   ├── api/              # main.py, routes/inspections.py
│   ├── core/             # config.py, security.py
│   ├── data/             # pcb_bank.py, taxonomy.py
│   ├── vision/           # detector.py, anomaly_localizer.py, visualization.py
│   ├── vlm/              # client.py, report_generator.py
│   ├── services/         # inspection, rules, review
│   ├── schemas/
│   └── db/
├── frontend/             # React + Vite
└── tests/unit/
```

Do not commit dataset images, model files or `.env`.

---

## 17. Setup and Installation

### 17.1 Prerequisites

Python 3.10+, Node.js 20+ and Git.

### 17.2 Train on Google Colab (PCB1 to PCB4)

1. Zip the project folder as `DefectLens.zip` (without `.venv` and `node_modules`).
2. Upload `DefectLens_Colab.ipynb` to Colab and select **Runtime > Change runtime type > T4 GPU**.
3. Run all cells and upload the zip when asked. The notebook downloads PCB1 to PCB4 from the public VisA dataset and uses the official split.
4. Unzip the downloaded `trained_models.zip` into `artifacts/`.

PCB5 to PCB7 need the [PCB-Bank download](https://github.com/SSRheart/PCB-Bank).

### 17.3 Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env              # first time only
python -m uvicorn defectlens.api.main:app --reload
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. API docs are at http://127.0.0.1:8000/docs.

### 17.4 Optional VLM

Add one of these to `.env`, then restart the backend. Free tiers and model names change, so check the provider's page.

```dotenv
# Google Gemini (key from aistudio.google.com)
VLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
VLM_MODEL=gemini-3.8-flash
VLM_API_KEY=your_key

# Or Groq (key from console.groq.com)
# VLM_BASE_URL=https://api.groq.com/openai/v1
# VLM_MODEL=qwen/qwen3.8-27b
```

Images are sent to the provider. Do not send confidential boards to a free tier. Without a VLM, detection and review still work.

### 17.5 Tests

```bash
pytest
```

### 17.6 Troubleshooting

| Problem | Fix |
|---|---|
| `uvicorn.exe` blocked by Application Control | Use `python -m uvicorn ...` |
| PyTorch `DLL load failed ... Application Control` | Check Windows Security > App & browser control > Smart App Control. Turning it off lowers protection for the whole PC. On a managed laptop, ask IT. |
| ResNet18 weight download is reset | Download [resnet18-f37072fd.pth](https://download.pytorch.org/models/resnet18-f37072fd.pth) on another network into `%USERPROFILE%\.cache\torch\hub\checkpoints\` |
| Sharp good boards show `uncertain` | Set `BLUR_THRESHOLD=0` in `.env` and restart |
| `No trained model for pcbX` | Put `pcbX.pt` in `artifacts/` |

---

## 18. Evaluation Strategy

Evaluate the vision model, VLM, report generator, and human-review workflow separately. A convincing natural-language explanation does not prove that anomaly detection is accurate.

### 18.1 Image-level anomaly detection

Report:

- Image-level AUROC.
- Image-level average precision where useful.
- Precision, recall, and F1 at a documented threshold.
- Confusion matrix.
- Per-subset results (`pcb1`–`pcb7`) as well as aggregate results.
- False negatives and false positives reviewed by subset.

Because class counts differ by subset, do not report only an aggregate metric that hides per-subset failure.

### 18.2 Pixel-level localization

Where the chosen model produces anomaly maps, compare them against provided binary ground-truth masks using appropriate metrics, such as:

- Pixel AUROC.
- Pixel average precision.
- Pixel-level F1 at a validation-selected threshold.
- Intersection over Union (IoU) or Dice score for thresholded masks.
- Per-subset localization results.

Clearly state the thresholding protocol and whether metrics are computed on original-resolution or resized masks.

### 18.3 Defect-class evaluation

Only evaluate class prediction where the original multi-class annotation is available and the subset mapping is known. Report per-class precision, recall, and F1. Do not evaluate multi-class predictions against binarized masks as if they contained class labels.

### 18.4 VLM question-answer evaluation

Use the curated, human-verified QA set described in [Section 12](#12-vlm-evaluation-set). Evaluate:

- Answer correctness against verified references.
- Evidence consistency (does the answer match the image/mask/model evidence?).
- Unsupported claim or hallucination rate.
- Correct handling of unanswerable questions.
- Correct use of subset-specific defect names.
- Output schema validity.
- Region-reference correctness.
- Latency and cost per request.

Use human review for ambiguous or open-ended answers. Automated text similarity alone is not sufficient to judge visual correctness.

### 18.5 Human-review and report quality

Measure:

- Percentage of reports accepted without edits.
- Human correction rate by field.
- Time required to review a report (compare against a documented baseline if measured).
- Rate of reports escalated due to uncertainty.
- Whether all decisions retain the associated model, prompt, and taxonomy versions.

### 18.6 Experiment result table

Fill in results only after running experiments. Do not put invented values in this table.

| Component | Evaluation setup | Metric | Result |
|---|---|---|---:|
| Baseline anomaly model | PCB-Bank official 1-class split | Image AUROC | — |
| Anomaly localizer | Binary test masks | Pixel AUROC / IoU | — |
| Defect classifier | Original multi-class annotations where available | Macro F1 | — |
| VLM | Human-verified held-out QA set | Answer accuracy / evidence support | — |
| Report generator | Human-reviewed reports | Schema validity / correction rate | — |

`scripts/evaluate_vision.py` writes image AUROC, average precision and F1, plus pixel AUROC and IoU (on every 4th pixel), to `artifacts/vision_metrics.json`. Copy real values from that file into this table.

---

## 19. Safety, Limitations, and Data Governance

- DefectLens is a prototype and is not certified for industrial production release decisions.
- A qualified inspector must make the final disposition.
- The VLM must not override model evidence, annotation mappings, or deterministic rules.
- PCB-Bank contains seven subsets from multiple source datasets; differences in capture conditions and defect definitions may affect generalization.
- PCB-Bank does not include native conversational VQA labels; VLM QA evaluation requires separately curated, human-verified annotations.
- The 1-class preparation script binarizes masks. Preserve original multi-class masks for class-aware tasks.
- Dataset splits must be respected to prevent test leakage.
- The data repository describes a CC BY 4.0 licence; verify source dataset terms and attribution obligations before redistribution or other use.
- Store images and reports securely. Define retention, access control, and deletion policies.
- Validate image content, not only filename extensions; limit file size and image dimensions.
- Treat image text, user prompts, and inspector notes as untrusted input. They must not be able to change system instructions or trigger arbitrary tools.
- Record model, prompt, taxonomy, and rule versions for every inspection.
- If the image is blurry, out of scope, or uncertain, return an uncertainty/reinspection state rather than a confident decision.

---

## 20. Testing Strategy

> **Currently included:** three unit tests (taxonomy, region extraction, rules). The list below is the target coverage.

- **Dataset tests:** file counts, subset structure, mask existence, mask/image dimensions, class-map validity, split integrity.
- **Vision tests:** normal image, anomalous image, empty prediction, multiple regions, confidence threshold boundaries, coordinate scaling.
- **Taxonomy tests:** correct mask ID to class conversion for every subset; invalid IDs must be handled safely.
- **VLM tests:** image question answering, unanswerable questions, misleading prompts, unsupported class requests, malformed output, API timeout, and retry handling.
- **Report tests:** schema validation, region ID existence, class allowed for selected subset, no fabricated numeric fields.
- **API tests:** upload, analysis, question answering, report creation, review, authorization, and error responses.
- **Integration tests:** complete upload-to-human-review flow with database persistence.
- **Regression tests:** run a fixed evaluation sample after model, prompt, or preprocessing changes.

---

## 21. Development Roadmap

- [x] Read the PCB-Bank documentation and confirm download/access requirements.
- [ ] Download data and preserve the upstream source files.
- [x] Run the official `1cls` preparation script.
- [ ] Validate file counts, split integrity, image-mask alignment, and subset structure.
- [ ] Preserve original multi-class masks and load the official `id2class.py` mapping.
- [ ] Explore normal/anomalous samples across all seven subsets.
- [x] Train/evaluate a baseline anomaly-detection model.
- [x] Add anomaly-map visualization and pixel-level evaluation.
- [ ] Investigate class-specific evaluation where original multi-class labels are available.
- [x] Build FastAPI upload and inference endpoints.
- [x] Integrate a VLM for visual questions and evidence-grounded explanations.
- [ ] Curate and human-verify a held-out VLM QA benchmark.
- [x] Add Pydantic report validation and uncertainty handling.
- [ ] Add PostgreSQL persistence and audit events.
- [x] Build the React inspection and human-review dashboard.
- [ ] Add analytics, tests, logging, and access controls.
- [ ] Deploy a demo with clear prototype limitations.
- [ ] Add actual metrics, screenshots, and demo links to this README.

---

## 22. Current Status

| Area | Status |
|---|---|
| PCB-Bank source review | Complete |
| Dataset | PCB1 to PCB4 from VisA in Colab; PCB5 to PCB7 not yet obtained |
| Official split | Used for PCB1 to PCB4 |
| Vision baseline and localization | Implemented; metrics not yet recorded here |
| VLM integration | Implemented; not yet verified with a live provider |
| Human-verified QA benchmark | Not started |
| Report generation | Implemented |
| Backend and database | Implemented with SQLite; PostgreSQL untested |
| Frontend and human review | Implemented |
| Evaluation and testing | Scripts and 3 unit tests; no integration tests |
| Deployment | Not started |

**Demo, screenshots and results:** add after testing.

---

## 23. Future Enhancements

- Compare several VLMs for PCB image understanding and explanation quality.
- Add reference-image comparison for a known-good PCB design.
- Implement region-level visual grounding and human correction tools.
- Add active learning using inspector corrections.
- Add batch inspection and defect-trend analytics.
- Explore cross-subset generalization and domain adaptation.
- Add calibrated imaging and physical measurement only when appropriate calibration data is available.
- Integrate a simulated quality-management-system (QMS) ticket workflow.
- Evaluate fine-tuning or visual instruction tuning only after creating a reliable, human-verified training/evaluation set.

---

## 24. Learning Outcomes

By completing DefectLens, the project should demonstrate practical experience with:

- Industrial anomaly detection and image localization.
- Binary and multi-class mask handling.
- Dataset provenance, split integrity, and evaluation protocols.
- Vision-language model integration and multimodal prompting.
- Building a custom image-question-answer evaluation set.
- Structured output validation with Pydantic.
- Combining ML outputs with deterministic business rules.
- Human-in-the-loop inspection and audit trails.
- FastAPI, PostgreSQL, React, image storage, and deployment.
- Hallucination control, uncertainty handling, and responsible AI system design.

---

## 25. Dataset Attribution and Citation

### PCB-Bank

Dataset repository: https://github.com/SSRheart/PCB-Bank

The PCB-Bank README requests citation of the following paper when the dataset is used:

```bibtex
@article{hang2024glad,
  title={GLAD: Towards Better Reconstruction with Global and Local Adaptive Diffusion Models for Unsupervised Anomaly Detection},
  author={Yao, Hang and Liu, Ming and Wang, Haolin and Yin, Zhicun and Yan, Zifei and Hong, Xiaopeng and Zuo, Wangmeng},
  journal={arXiv preprint},
  year={2024}
}
```

Also acknowledge the upstream source datasets as required by their respective terms, including VisA, RealIAD, and VISION where applicable. Retain links to original sources and document the exact data subset used in each experiment.

---

## 26. License

The PCB-Bank repository states that its data is released under **CC BY 4.0**. Review the upstream repository and the component datasets' terms before redistributing any data, images, masks, or derived assets. This project's source-code licence is separate from dataset licences and model-weight licences; select and add a `LICENSE` file for your own code after reviewing those dependencies.

---

**Author:** `<Your Name>`  
**GitHub:** `<Your GitHub Profile>`  
**Project repository:** `<Your DefectLens Repository URL>`