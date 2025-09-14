# People Flow Detection using YOLOv8 and SORT

## 🎯 Objective

Detect and track people in a video stream, count how many enter or exit a defined area, and generate a heatmap showing areas of activity. This project is submitted as part of the **Ostad AI Engineering – Module 10** assignment.

## ✅ Features

- **YOLOv8** (`yolov8n.pt`) used for real-time person detection
- **SORT** algorithm for lightweight object tracking
- **Two horizontal lines** define "IN" and "OUT" zones
- **IN/OUT counting** based on movement across those lines
- **Heatmap** generated based on tracked path centers
- **Virtual Environment Support** for better dependency management and isolation

---

## 🧠 IN/OUT Logic

- If a person crosses the **upper line** from **top to bottom** → counted as **IN**
- If a person crosses the **lower line** from **bottom to top** → counted as **OUT**

---

## 🔧 Line Coordinates

- `line_up` = 40% of frame height
- `line_down` = 60% of frame height

---

## 📦 Output

After processing the video, the following files are generated:

- `output_with_heatmap.mp4` → Final video with:
  - Bounding boxes
  - Unique tracking IDs
  - IN/OUT counters
  - Entry/exit lines
- `heatmap.png` → Static image showing areas with high activity (based on bounding box centers)

---

## 💻 Running the Project

### 1. Clone or download this repository

Place your input video in the `input` folder as `people-walking.mp4`.

### 2. (Recommended) Set Up Virtual Environment

Using a virtual environment helps avoid conflicts with system-wide packages and ensures consistent dependencies.

#### For Windows (Command Prompt):

```bash
python -m venv venv
venv\Scripts\activate
```

#### For Windows (PowerShell):

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### For Unix/Linux/Mac:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Packages

Once the virtual environment is activated:

```bash
pip install -r requirements.txt
```

### 4. Run the Project

Execute the main script:

```bash
python main.py
```

---

## 📁 Notes for Submission

- Exclude the `venv` folder when zipping the project (to reduce size)
- A `.gitignore` or manual exclusion can be used to skip it
- Required files:
  - All `.py` scripts
  - `input/people-walking.mp4`
  - `README.md`
  - `requirements.txt`
  - Output files (optional if mentor doesn't require them)

---

## 📌 Updates Done

- Refactored project to use `main.py`, `utils.py`, and `sort.py`
- Added virtual environment support and `requirements.txt`
- Improved IN/OUT count logic
- Heatmap generation finalized and saved as `heatmap.png`

---

Feel free to modify line positions or detection model (`yolov8n.pt`) based on performance or accuracy requirements.

---

🧠 **Tip:** Always activate the virtual environment before running or modifying the project.

