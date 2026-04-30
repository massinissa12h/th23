# One-shot script to push the cleaned th23 to GitHub.
# Run from PowerShell inside C:\Users\Massi\Downloads\th23-main

$ErrorActionPreference = "Stop"

# 1. Remove any broken .git directory left over from the sandbox
if (Test-Path ".git") {
    Write-Host "Removing existing .git directory..."
    Remove-Item -Recurse -Force ".git"
}

# 2. Initialize a fresh git repo on the main branch
Write-Host "Initializing git repo..."
git init -b main

# 3. Configure local identity (won't override your global config)
git config user.name "massinissa"
git config user.email "massinissa.bns@gmail.com"

# 4. Stage everything (.gitignore already excludes .env / venv / logs / __pycache__ / .idea)
Write-Host "Staging files..."
git add .

# 5. Sanity check — confirm no secrets are about to be committed
$bad = git ls-files --cached | Select-String -Pattern '^\.env$|^venv/|__pycache__|\.log$|^\.idea/'
if ($bad) {
    Write-Host "ERROR: secrets or junk files staged. Aborting." -ForegroundColor Red
    Write-Host $bad
    exit 1
}
Write-Host "Sanity check passed — no secrets staged." -ForegroundColor Green

# 6. Initial commit
git commit -m "Initial commit: th23 recommender (comments stripped)"

# 7. Add the GitHub remote and push
git remote add origin https://github.com/massinissa12h/th23.git
Write-Host "Pushing to GitHub (may prompt for credentials)..."
git push -u origin main

Write-Host ""
Write-Host "Done. Repo is at https://github.com/massinissa12h/th23" -ForegroundColor Green
