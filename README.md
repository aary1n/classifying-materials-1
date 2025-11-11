# 🧠 Classifying Materials - Team 1
### Imperial College London | MATE50001 Computational Challenge 2025-26

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![License](https://img.shields.io/badge/License-Academic-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)
![Team](https://img.shields.io/badge/Team-1-gold)

---

## 🧩 Overview
This repository contains **Team 1’s** submission for the *Computational Challenge 2025-26* module component of **MATE50001 - Mathematics & Computing**.  
The project explores **machine learning techniques for classifying materials** based on their physical and structural properties, integrating data processing, model training, and results interpretation.

---

### 👥 Team Members
| Role | Name |
|:--|:--|
| TBD | **Aaryan Sharif** |
| TBD | **Ken Ogawa** |
| TBD | **Aaroh Jain** |
| TBD | **Vanessa Zhang** |
| TBD| **Li Zhen Ong** |

---

### 🗂️ Repository Structure
`/data` → input datasets (CSV, TXT, etc.)

`/src` → Python source code (models, utils, preprocessing)

`/notebooks` → exploratory notebooks & prototyping

`/results` → generated plots, metrics, and tables

`/report` → final write-up & figures

---

---

## 🧭 Git & Contribution Guide

To keep our workflow clean and avoid merge chaos, please follow these steps whenever you contribute:

---

### ⚙️ 1. Set up the repository

**Clone the repo**
```bash
git clone https://github.com/<your-username>/classifying-materials-1.git
cd classifying-materials-1
```

Create or activate the environment

```bash
conda env create -f environment.yml
conda activate mate50001
```

or, if using pip:

```bash
pip install -r requirements.txt
```

### 🌱 2. Create your own branch

Never work directly on `main`.

```bash
git checkout -b <your-name>/<feature-name>
```

Examples:
- `ken/data-visualisation`
- `vanessa/theory-section`
- `aaroh/world-domination`
- `lizhen/testing-script`

### ✏️ 3. Make and save changes

After editing or adding files:

```bash
git add .
git commit -m "Add baseline model and accuracy plot"
```

💡 Use short but descriptive commit messages - no generic “update” commits, please...

### 🚀 4. Push your branch to GitHub

```bash
git push origin <your-branch-name>
```

Then go to the Pull Requests tab on GitHub → New Pull Request → set base = main and compare = your branch.

### 🔍 5. Request review & merge

Assign Aaryan as reviewer.

Wait for the review before merging to main.

Resolve any comments or conflicts that appear.

⚠️ Only Aaryan merges into main for now.

### 🔄 6. Keep your local copy up to date

```bash
git checkout main
git pull origin main
```

If you already have a feature branch:

```bash
git checkout <your-branch>
git merge main
```

| Command                   | Action                |
| ------------------------- | --------------------- |
| `git status`              | See what’s changed    |
| `git add .`               | Stage all changes     |
| `git commit -m "message"` | Commit your work      |
| `git pull`                | Update local files    |
| `git push`                | Upload branch         |
| `git log --oneline`       | View commit history   |
| `git diff`                | Compare current edits |

✅ Contribution Checklist

Before pushing, try to ensure:
- Code runs without errors

- Notebook outputs cleared if not needed

- Figures saved in `/results`

- Descriptive commit message used

- Branch up to date with main

💡 Tip: Keep commits small and frequent - easier to review, easier to revert if something breaks.

