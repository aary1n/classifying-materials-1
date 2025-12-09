---

# **🧠 Classifying Materials - Team 1**

### Imperial College London | MATE50001 Computational Challenge 2025-26

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![License](https://img.shields.io/badge/License-Academic-green)
![Status](https://img.shields.io/badge/Status-In_Progress-yellow)
![Team](https://img.shields.io/badge/Team-1-gold)

---

## 🧩 Overview

This repository contains **Team 1’s** submission for the *Computational Challenge 2025-26*, part of **MATE50001 - Mathematics & Computing**.
Our goal is to classify materials based on their physical and structural properties using **machine learning**, following a fully reproducible and collaborative workflow.

The project integrates:

* data processing
* exploratory analysis
* feature engineering
* model training
* visualisation
* documentation & reporting

All development follows a **flat, co-owned structure** where every team member contributes across multiple domains.

---

## 👥 Team Members

* **Aaryan Sharif**
* **Ken Ogawa**
* **Aaroh Jain**
* **Vanessa Zhang**
* **Li Zhen Ong**

We work as a **peer group**, not a hierarchy.

---

## 🗂️ Repository Structure

```
/data          → datasets (CSV/TXT)
/src           → preprocessing, utilities, ML code
/notebooks     → EDA, prototyping, modelling
/results       → plots, metrics, saved figures
/report        → final write-up & assets
/docs          → role matrix, decisions, pipeline notes
```

---

# 🌐 Team Culture - **Flat Structure, Shared Ownership**

We operate as a **flat engineering team**.

Our principles:

* **No hierarchy, no leads, no gatekeepers**
* **Every directory is co-owned by multiple people**
* **Anyone may contribute to any domain**
* **Code, not individuals, is the source of authority**
* **Pull requests replace managerial approval**
* **Decision logs capture choices, not “owners”**
* **Shared authorship is the default**
* **Learning is expected, not optional**

This team is composed of five highly capable individuals, and our workflow reflects mutual trust, competence, and respect.

---

# 🧭 Contribution Workflow (Flat Model)

### ⚙️ 1. Clone and set up environment

```bash
git clone https://github.com/<your-username>/classifying-materials-1.git
cd classifying-materials-1
```

Conda:

```bash
conda env create -f environment.yml
conda activate mate50001-team1
```

or pip:

```bash
pip install -r requirements.txt
```

---

### 🌱 2. Always create a feature branch

Never work directly on `main`.

```bash
git checkout -b feature/<feature-name>
```

Examples (work-based, don't worry. PRs will credit you 😉):

* `feature/data-cleaning`
* `feature/eda-correlation`
* `feature/model-evaluation`
* `feature/report-discussion`

---

### ✏️ 3. Commit your work

```bash
git add .
git commit -m "Add confusion matrix plot and explanation"
```

Keep commits *small, clear,* and *easy to revert.*

---

### 🚀 4. Push and open a Pull Request

```bash
git push origin feature/<feature-name>
```

Then open a PR on GitHub.
Describe your change and link any relevant notebooks or decisions.

---

### 🔍 5. Peer Review (Decentralised)

* Any **two team members** can approve a PR.
* The **author cannot merge their own PR**.
* Reviewers rotate or self-select - completely flat.
* Use comments to discuss modelling choices or plots.

This reinforces shared responsibility and cross-domain understanding.

---

### 🔄 6. Keep branches up to date

```bash
git checkout main
git pull origin main
git checkout feature/<feature-name>
git merge main
```

---

## 🗃️ Commit & Git Tips

| Command                 | Meaning           |
| :---------------------- | :---------------- |
| `git status`            | See changed files |
| `git add .`             | Stage all changes |
| `git commit -m "<msg>"` | Commit            |
| `git pull`              | Update local repo |
| `git push`              | Push branch       |
| `git log --oneline`     | View history      |
| `git diff`              | See changes       |

---

# 📄 Additional Documentation

* **Role Matrix (Flat Structure):** `/docs/ROLEMATRIX.md`
* **ML Pipeline Plan:** `/docs/ML_Pipeline.md`
* **Decision Log:** `/docs/decisions.md` *(to be added)*

---

> *“I would like to die on Mars. Just not on impact.”*
> - Team 1 | Imperial College London


