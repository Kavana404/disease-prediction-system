# Life Guard AI — Publish on GitHub & Deploy on Vercel

Follow these steps in order.

---

## Part 1: Put the project on GitHub

### Step 1: Install Git (if you don’t have it)

1. Go to **https://git-scm.com/download/win**
2. Download and run the installer (use default options).
3. **Close and reopen** your terminal or Cursor after installing.

---

### Step 2: Create a new repository on GitHub

1. Go to **https://github.com/new**
2. **Repository name:** e.g. `LGAI` or `Life-Guard-AI`
3. **Public**
4. **Do not** check “Add a README”, “Add .gitignore”, or “Choose a license”
5. Click **Create repository**
6. Leave the page open — you’ll need the repo URL (e.g. `https://github.com/YOUR_USERNAME/LGAI`)

---

### Step 3: Upload the project from your PC

**Option A — Using terminal (PowerShell or Command Prompt)**

1. Open a terminal and go to this folder:
   ```bash
   cd c:\Users\hp\Documents\LGAI-GitHub
   ```
2. Run these commands **one by one** (replace `YOUR_USERNAME` and `YOUR_REPO` with your GitHub username and repo name):
   ```bash
   git init
   git add .
   git status
   ```
   You should **not** see `venv`, `.venv`, or `__pycache__` in the list.

3. Then:
   ```bash
   git commit -m "Initial commit: Life Guard AI"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
   git push -u origin main
   ```
4. When asked for login, use your **GitHub username** and a **Personal Access Token** (not your GitHub password).  
   To create a token: GitHub → **Settings** → **Developer settings** → **Personal access tokens** → **Generate new token** → enable “repo” → copy the token and paste it when `git push` asks for password.

**Option B — Using GitHub Desktop**

1. Install **GitHub Desktop**: https://desktop.github.com/
2. **File** → **Add local repository**
3. Click **Choose...** and select: `c:\Users\hp\Documents\LGAI-GitHub`
4. If it says “not a Git repository”, click **create a repository** and use that folder, then **Create Repository**
5. You’ll see all files; ensure **venv** and **.venv** are not there (they’re in .gitignore).
6. Write summary: `Initial commit: Life Guard AI` → **Commit to main**
7. **Publish repository** (or **Push origin**). Sign in to GitHub if asked. Choose **Public** and **Publish**.

---

### Step 4: Check on GitHub

- Open `https://github.com/YOUR_USERNAME/YOUR_REPO` in your browser.
- You should see your files (app.py, templates, static, vercel.json, README.md, etc.).

---

## Part 2: Deploy on Vercel

### Step 5: Sign up / log in to Vercel

1. Go to **https://vercel.com**
2. Click **Sign Up** or **Log In**
3. Choose **Continue with GitHub** and authorize Vercel to access your GitHub account.

---

### Step 6: Import the GitHub repo

1. On Vercel dashboard, click **Add New...** → **Project**
2. Under **Import Git Repository**, find your repo (e.g. `YOUR_USERNAME/LGAI`) and click **Import**
3. **Configure Project**:
   - **Framework Preset:** Vercel should detect **Flask** (because of `vercel.json`). If not, choose **Flask**.
   - **Root Directory:** leave as **./** (project root)
   - **Build Command:** leave default (or empty)
   - **Output Directory:** leave default
   - **Install Command:** leave default (`pip install -r requirements.txt` is fine)
4. Click **Deploy**
5. Wait 1–3 minutes. Vercel will install dependencies and deploy.

---

### Step 7: Open your live app

1. When the deployment finishes, click **Visit** (or the generated URL, e.g. `https://your-project.vercel.app`)
2. Your Life Guard AI app should load.

---

### Step 8: (Optional) Custom domain or env vars

- **Custom domain:** Project → **Settings** → **Domains** → add your domain.
- **Environment variables:** Project → **Settings** → **Environment Variables** → add e.g. `SECRET_KEY` if you want a custom secret (optional).

---

## Summary

| Step | What you do |
|------|------------------|
| 1 | Install Git |
| 2 | Create empty repo on GitHub |
| 3 | Push `LGAI-GitHub` folder to that repo (terminal or GitHub Desktop) |
| 4 | Confirm files on GitHub |
| 5 | Sign in to Vercel with GitHub |
| 6 | Import repo → Deploy |
| 7 | Open the Vercel URL |

**Note:** On Vercel, user accounts and history are stored in temporary storage and can be reset on new deployments. For a production app you’d later add a real database (e.g. Vercel Postgres or Supabase).
