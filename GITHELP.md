---

## 💬 Git FAQ (for new contributors)

Below are answers to the most common questions when first using Git and GitHub.

---

### ❓ How do I open this project?
1. Install Git and VSCode.  
2. In VS Code, open a terminal (Ctrl + Shift + ') and run:

```bash
git clone https://github.com/aary1n/classifying-materials-1.git
cd classifying-materials-1
```

You’ll now see the project folders in VS Code.

---

### ❓ What does “clone” mean?
Cloning downloads the repository *and* links it to GitHub, so you can later push changes back.

---

### ❓ What is `main`?
`main` is the primary branch - the official version of the project.
Think of it like the “master copy.”
No one edits it directly except Aaryan. Everyone works on their own branch, then merges when it’s ready.

---

### ❓ How do I know which branch I’m on?
Run:

```bash
git branch
```

It should show:

```bash
* ken/data-visualisation
  main
```

The one with the `*` is the one you’re on.

---

## ❓ Wait, what even is a branch?!

Whenever you add something new, **do it on your own branch** instead of pushing directly to `main`.

### 1. Check what branch you're on
```bash
git branch
```

You should see `* main` highlighted if you're on main.

### 2. Make a new branch.

Name it after what you're working on. Examples:

`aaroh-ml-pipeline`
`ken-preprocessing`
`vanessa-graphs`
`lz-cleanup`

```bash
git checkout -b <your-branch-name>
```

### 3. Do your work on the branch and commit it.

```bash
git add .
git commit -m "Add preprocessing script"
```

### 4. Push your branch to GitHub.

The first push needs `-u` to link it.

```bash
git push -u origin <your-branch-name>
```

After that, future pushes are just:

```bash
git push
```

### 5. Create a Pull Request

Go to GitHub. You’ll see a banner saying:

“Your branch had recent pushes. Compare & pull request.”

Click it, write a short description, and submit.

### 6. Wait for approval → then merge into `main`

---

### ❓ I made edits but nothing shows on GitHub!
You probably didn’t push them yet. Run:

```bash
git add .
git commit -m "your message"
git push origin <your-branch>
```

Then refresh the repo page on GitHub.

---

### ❓ It says “Your branch is behind main.” What now?
Update your branch:

```bash
git checkout main
git pull origin main
git checkout <your-branch>
git merge main
```

---

### ❓ What’s a merge conflict?

It happens when two people edit the **same lines** differently.  
Git marks the file like this:

```diff
<<<<<<< HEAD
# 👈 This is *your* version (current branch)
print("Hello from my branch!")
=======
# 👈 This is *someone else’s* version (main branch)
print("Hello from main!")
>>>>>>> main
```

Just keep the correct section, delete the markers, then:

```bash
git add .
git commit -m "resolve merge conflict"
git push
```

---

### ❓ Do I make a new branch every time?
Only for new features or sections (e.g. `ken/data-visualisation`).  
Keep committing to it until it’s merged.

---

### ❓ Where do I see my branch on GitHub?
At the top-left drop-down where it says **main** → select your branch.  
You can also start a Pull Request from there.

---

### ❓ What’s a Pull Request?
A Pull Request (PR) is how you ask to merge your branch into `main`.  
It lets the lead review your work before merging.

---

### ❓ How do I update my local files after someone else merges?

```bash
git checkout main
git pull origin main
```

If you’re still on your branch:

```bash
git merge main
```

---

### ❓ I broke something - can I undo it?
Before pushing:

```bash
git restore .
```

After committing:
```bash
git revert <commit-hash>
```


---

### ❓ Do I have to use the terminal?
No.  
In VS Code, open the **Source Control** panel (branch icon) - you can stage, commit, push, and pull with buttons.

---

### ❓ Why use branches at all?
They keep everyone’s work separate so nobody overwrites anyone else’s progress.

---

### ❓ How often should I push?
Small, frequent commits are best. Ideally after every working change or each day.

---

### ❓ Two of us edited the same notebook!
Git can’t merge Jupyter notebooks cleanly.  
Only one person should edit a notebook at a time.  
Always `git pull` before opening one.

---

### ❓ Can I upload files via the GitHub web interface?
Please don’t - it can desynchronise your local copy.  
Use `git push` from your terminal instead.

---

### ❓ How do I delete a file?
Delete it locally, then run:
```bash
git add -A
git commit -m "remove unused file"
git push
```

---

💡 Tip: Don’t be afraid of Git - it’s just version control.  
If something breaks, we can always revert. The golden rule: **pull before you push.**

---
