# GitHub Security Protection Report — DeepFake Detection FYP

**Date:** 2026-12-22  
**Repository:** `c:\Users\Malik Asasa\Desktop\fyp` (`branch: main`, remote `origin: https://github.com/asasa0x/DeepFake-Detection-FYP-2026.git`)  
**GitHub Push Performed:** **NO** (local hardening and verification only; no commits or pushes were executed)  
**Original Data Preserved:** **YES** (zero local datasets, model checkpoints, uploads, certificates, or project files were deleted or altered)

---

## 1. Executive Summary

A full workspace, `.gitignore`, Git index, and Git commit-history security audit was completed for the DeepFake Detection FYP repository, followed by permanent multi-layer GitHub upload protection:

1. **Hardened Root `.gitignore`:** Covers all 13 sensitive/artifact categories (environment files, credentials/tokens, private keys/TLS certificates, sessions, databases, logs/caches, datasets, unapproved `.pth`/`.pt` model weights, user uploads, backups, Python, Flask, Jupyter Notebook, and Windows/IDE metadata).
2. **Tracked Index Audit (`31` tracked files):** Confirmed `0` sensitive ignored files (`.env`, private keys, uploads, datasets, databases, or unapproved checkpoints) are currently tracked in Git (`git ls-files -i -c --exclude-standard` returned `0` entries).
3. **Automated Git Hooks (`.git/hooks/pre-commit` & `.git/hooks/pre-push`):** Installed a fail-closed, dependency-free Python security scanner (`.git/hooks/pre_commit_security_scan.py`) that inspects every staged file before commit and every unpushed commit before push—blocking force-staged sensitive paths, files over 25 MB, and hardcoded secret patterns without ever printing secret values.
4. **Prior Git History Review (`commit 0237792`):** Identified client-side EmailJS fallback identifiers and personal recipient email addresses already present in the initial pushed commit (`0237792`) that require dashboard rotation/origin restriction. Confirmed zero backend secrets, private keys, database passwords, or `.env` files exist in Git history.

---

## 2. Protected File Categories & `.gitignore` Rules

The root [`.gitignore`](.gitignore) enforces 13 structured protection groups:

| # | Protected Category | Key `.gitignore` Patterns | Explicit Safe Exceptions |
| :---: | :--- | :--- | :--- |
| 1 | **Environment Files** | `.env`, `.env.*`, `*.env`, `.flaskenv` | `!.env.example`, `!backend/.env.example` (placeholders only) |
| 2 | **API Keys, Tokens & Passwords** | `secrets/`, `secret/`, `*secret*.{json,yaml,yml,toml,ini,cfg,txt}`, `*credential*`, `*credentials*`, `*.token`, `*token*.{json,txt}`, `api_keys.*`, `apikeys.*`, `kaggle.json`, `client_secret*.json`, `serviceAccountKey*.json`, `*-firebase-adminsdk-*.json`, `google-services*.json`, `GoogleService-Info.plist`, `*password*`, `*.pwd`, `*.passwd`, `.pgpass`, `.my.cnf`, `.netrc`, `.htpasswd` | None |
| 3 | **Private Keys & TLS/SSL Material** | `backend/certs/`, `certs/`, `ssl/`, `private/`, `*.key`, `*.pem`, `*.crt`, `*.cer`, `*.csr`, `*.der`, `*.p12`, `*.pfx`, `*.jks`, `*.keystore`, `*.p8`, `*.ppk`, `id_rsa*`, `id_ed25519*` | None |
| 4 | **Auth Sessions & Local Secret Configs** | `flask_session/`, `sessions/`, `*.session`, `*.sess`, `cookies.txt`, `*.cookie`, `auth.json`, `token.json`, `token.pickle`, `instance/`, `config.local.*`, `local_settings.py`, `settings.local.*`, `*.local.{json,yaml,yml,toml,ini}` | None |
| 5 | **Database Dumps & Local DBs** | `*.db`, `*.db-journal`, `*.db-shm`, `*.db-wal`, `*.sqlite`, `*.sqlite3`, `*.sql`, `*.dump`, `dump.rdb`, `*.rdb`, `*.mdb`, `*.accdb` | None |
| 6 | **Logs, Temporary Files & Caches** | `*.log`, `*.log.*`, `logs/`, `log/`, `tmp/`, `temp/`, `*.tmp`, `*.temp`, `*.swp`, `*.swo`, `*~`, `.cache/`, `cache/`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `.tox/`, `.coverage`, `coverage.xml`, `htmlcov/`, `.hypothesis/`, `.webassets-cache/` | None |
| 7 | **Datasets & Packaging** | `backend/DF-DATASET/`, `DF-DATASET/`, `datasets/`, `dataset/`, `dataset_count.py/`, `validation_report.txt`, `kaggle_package/`, `kaggle_package.zip` | None |
| 8 | **Large Model Weights (`.pth`, `.pt`, etc.)** | `*.pth`, `*.pt`, `*.ckpt`, `*.safetensors`, `*.h5`, `*.hdf5`, `*.pb`, `*.weights`, `*.pkl`, `*.pickle`, `*.joblib`, `backend/model/*.pth`, `backend/model/experiments/*` | `!backend/model/experiments/efficientnet_b0_new_best_inference.pth` *(explicitly approved 16.84 MB deployment checkpoint tracked since commit `0237792`)* |
| 9 | **User Uploads & Private Test Data** | `backend/debug_uploads/`, `debug_uploads/`, `backend/uploads/*`, `uploads/*`, `user_uploads/`, `test_uploads/`, `private_data/`, `private_tests/` | `!backend/uploads/.gitkeep`, `!uploads/.gitkeep` |
| 10 | **Backups, Audit Reports & Archives** | `audit_reports/`, `backend/audit_reports/`, `backups/`, `backup/`, `*backup*/`, `*.bak`, `*.backup`, `*.orig`, `*.old`, `*.zip`, `*.tar`, `*.tar.gz`, `*.tgz`, `*.7z`, `*.rar` | None |
| 11 | **Python Environments & Build Artifacts** | `__pycache__/`, `*.py[cod]`, `*$py.class`, `*.so`, `build/`, `dist/`, `*.egg-info/`, `wheels/`, `.venv/`, `venv/`, `env/`, `ENV/` | None |
| 12 | **Jupyter Notebook Checkpoints** | `.ipynb_checkpoints/`, `*/.ipynb_checkpoints/*` | None |
| 13 | **Windows, macOS & IDE Metadata** | `Thumbs.db`, `Thumbs.db:encryptable`, `ehthumbs*.db`, `[Dd]esktop.ini`, `$RECYCLE.BIN/`, `*.lnk`, `*.stackdump`, `.DS_Store`, `._*`, `.vscode/`, `.idea/`, `*.sublime-*`, `*.code-workspace` | None |

---

## 3. Sensitive Files & Folders Detected in Workspace

Every sensitive local directory and file present on disk was audited (all secret values strictly redacted):

| Path / Asset | Category | Local Count & Size | Git Tracking Status | Protection Status |
| :--- | :--- | :---: | :---: | :--- |
| `backend/certs/local_dev_ca.key`, `backend/certs/server.key` | **CRITICAL:** 2048-bit RSA Private Keys | 2 files (~3.4 KB) | Not tracked | Ignored by `.gitignore` + blocked by hooks (`certs/`, `*.key`, PEM header scan) |
| `backend/certs/local_dev_ca.crt`, `backend/certs/server.crt` | Local Dev TLS Certificates | 2 files (~2.6 KB) | Not tracked | Ignored by `.gitignore` + blocked by hooks (`certs/`, `*.crt`) |
| `backend/debug_uploads/` | **HIGH:** Private user/WhatsApp/camera uploads & test images | 123 files (25.11 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks |
| `backend/uploads/` | User runtime upload folder | 0 files (0.00 MB) | Not tracked | Ignored by `.gitignore` (except `.gitkeep`) + blocked by hooks |
| `backend/DF-DATASET/` | **HIGH:** Full cleaned Real/Fake dataset & splits | 144,665 files (4,513.64 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks |
| `backend/model/deepfake_detector.pth` | Unapproved legacy checkpoint | 1 file (50.09 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks (`*.pth`, >25 MB) |
| `backend/model/efficientnet_b0_rwightman-7f5810bc.pth` | Unapproved pretrained backbone cache | 1 file (20.45 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks (`*.pth`) |
| `backend/model/experiments/efficientnet_b0_new_best.pth` | Unapproved full training checkpoint | 1 file (50.11 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks (`*.pth`, >25 MB) |
| `audit_reports/` (incl. `removed_images_backup/`) | Audit CSVs & backed-up dataset images | 9,032 files (296.76 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks |
| `backend/audit_reports/` | Detailed test prediction CSV & report | 2 files (2.19 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks |
| `kaggle_package/` & `kaggle_package.zip` | Training splits & export archive | 9 files (5.20 MB) | Not tracked | Ignored by `.gitignore` + blocked by hooks |
| `validation_report.txt` | Local validation log (contains local path) | 1 file (5.6 KB) | Not tracked | Ignored by `.gitignore` + blocked by hooks |
| `.vscode/settings.json`, `.pytest_cache/`, `backend/__pycache__/` | IDE settings & Python/pytest caches | Local caches | Not tracked | Ignored by `.gitignore` + blocked by hooks |
| `backend/.env.example` | Non-secret environment template (`<...>` placeholders only) | 1 file (1.0 KB) | Untracked (safe) | Explicitly allowed (`!backend/.env.example`); verified zero real credentials |
| `backend/model/experiments/efficientnet_b0_new_best_inference.pth` | Explicitly approved deployment inference model | 1 file (16.84 MB) | **Tracked** (`commit 0237792`) | Explicitly whitelisted in `.gitignore`; see Section 4 if you prefer to untrack it |
| `backend/model/face_detection_yunet_2023mar.onnx`, `face_landmarker.task` | Runtime face detector & MediaPipe task assets | 2 files (3.81 MB total) | Untracked (required for deploy) | Non-`.pth`/`.pt` compact runtime assets allowed for deployment |

---

## 4. Git Tracking Status & Untracking Audit

- **Total Tracked Files (`git ls-files`):** `31` files.
- **Tracked Files Matching `.gitignore` (`git ls-files -i -c --exclude-standard`):** **`0` files**.
- **Untracking Action Required:** **None needed**—no `.env`, private key, TLS certificate, database file, upload, backup, dataset, or unapproved `.pth`/`.pt` weight file is currently in the Git index.
- **Optional Untracking of Approved Inference Weights:** `backend/model/experiments/efficientnet_b0_new_best_inference.pth` (`16.84 MB`) remains tracked solely because it was explicitly whitelisted in `commit 0237792` for cloud deployment. If you later prefer to remove all `.pth` files from GitHub tracking (without deleting the local file), remove the `!backend/model/experiments/efficientnet_b0_new_best_inference.pth` line from `.gitignore` and run:
  ```powershell
  git rm --cached backend/model/experiments/efficientnet_b0_new_best_inference.pth
  ```

---

## 5. Previously Exposed Identifiers in Git History (Credential Rotation Advisory)

Scanning all commits in repository history (`commit 0237792`, pushed to `origin/main`) revealed **zero** backend secrets, `.env` files, private keys, AWS/GitHub/Google/OpenAI/Stripe tokens, JWTs, or database/Redis passwords. Backend configuration (`backend/config.py`) reads `ADMIN_API_TOKEN` and `REDIS_URL` exclusively from `os.getenv(...)`.

However, the following items from `commit 0237792` **do** appear in Git history and require review/hardening:

1. **Client-Side EmailJS Fallback Identifiers (`Frontend/script.js`, lines 18–20 — values redacted):**
   - `EMAILJS_PUBLIC_KEY`, `EMAILJS_SERVICE_ID`, and `EMAILJS_TEMPLATE_ID` fallback values were committed in `0237792`.
   - Although EmailJS public keys are browser-visible by design, public GitHub visibility allows third-party quota abuse unless locked down.
   - **Required Manual Action (EmailJS Dashboard -> Account -> Security):**
     1. **Rotate** the EmailJS Public Key and supply the new configuration at deploy time via `window.DF_EMAILJS_CONFIG` instead of committing new values.
     2. Restrict **Allowed Origins** strictly to your production HTTPS domain.
     3. Enable **Google reCAPTCHA** on the EmailJS contact template.
2. **Personal Recipient Email Addresses (`Frontend/script.js` lines 21–23, `PROJECT_DETAILS.md` — values redacted):**
   - Two personal Gmail addresses were committed in `0237792`. Consider replacing them with a dedicated project contact mailbox if spam exposure is undesirable.
3. **Local Filesystem Username Paths / LAN IP in Local Audit Docs (Informational):**
   - Local Markdown reports (`FYP_TECHNICAL_REPORT.md`, `PROJECT_DETAILS.md`, `MULTI_FACE_DETECTION_AUDIT.md`, `PHASE_1_BATCH_INFERENCE_REPORT.md`, `RENDER_DEPLOYMENT_REPORT.md`, `RESEARCH_PAPER_PROJECT_DOCUMENTATION.md`) and `backend/test_live_server_debug.py` contain local Windows path references (`C:\Users\...`) or a local RFC 1918 LAN IP (`192.168.x.x`). These are not secrets, but sanitize them before publishing if you want to avoid exposing local workstation metadata.

---

## 6. Automated Pre-Commit & Pre-Push Guard

To enforce protection even if `.gitignore` is bypassed (e.g., via `git add -f` or pasting a token into a tracked Python/JS file), three local Git hook files were installed:

- `.git/hooks/pre-commit` — Fail-closed POSIX shell wrapper (LF line endings) executed automatically by Git before every `git commit`.
- `.git/hooks/pre-push` — Defense-in-depth wrapper executed before every `git push` to catch commits even if `--no-verify` was used locally.
- `.git/hooks/pre_commit_security_scan.py` — Zero-dependency Python scanner enforcing:
  - **Path & Extension Policy:** Blocks `.env*` (allowing `.env.example` / `backend/.env.example`), private keys/TLS certs, credential/session/DB/log/backup files, uploads, datasets, caches, and all unapproved `.pth`/`.pt`/`.ckpt`/`.safetensors`/`.h5` weights.
  - **File Size Guard:** Blocks any non-approved staged file exceeding `25 MB`.
  - **Redacted Content Secret Scanning:** Scans staged index blobs (`git show :<path>`) for PEM private key headers, AWS Access Key IDs, GitHub tokens, Google API keys, OpenAI/Stripe keys, Slack tokens, HuggingFace tokens, JWTs, DB/Redis URIs with embedded passwords, and hardcoded secret assignments (`ADMIN_API_TOKEN`, `SECRET_KEY`, `DB_PASSWORD`, etc.), while safely allowing `os.getenv(...)`, placeholder `<...>` templates, and unit tests.
  - **Zero Secret Leakage:** Prints only filename, line number, and rule name—never the secret value.

> **Important Portability Note:** Files inside `.git/hooks/` are local to this clone and are not uploaded to GitHub. If you clone this repository onto another computer, copy or re-install the hooks there as well.

---

## 7. Security Verification Results

All automated checks were executed locally after finalizing `.gitignore` and the Git hooks:

| Verification Check | Result | Details |
| :--- | :---: | :--- |
| **Tracked Index Audit (`git ls-files -i -c --exclude-standard`)** | **PASS** | `0` tracked files violate `.gitignore` (`31` tracked files total). |
| **`.gitignore` Sensitive Path Matrix (`git check-ignore -q --no-index`)** | **PASS (`48/48`)** | 100% of tested `.env*`, keys, certs, DBs, sessions, logs, uploads, datasets, backups, unapproved `.pth`/`.pt` weights, Jupyter checkpoints, and Windows/IDE paths ignored. |
| **`.gitignore` Safe/Approved Path Matrix** | **PASS (`17/17`)** | All legitimate source files, `backend/.env.example`, `backend/uploads/.gitkeep`, runtime detector assets, and the approved `16.84 MB` inference model remain unignored. |
| **Dry-Run Stage Check (`git add -n .`)** | **PASS** | `43` candidate project code/doc files listed; **`0` sensitive files** (no certs, keys, uploads, datasets, audit backups, logs, or unapproved checkpoints). |
| **Live Hook Shell Execution (`sh.exe .git/hooks/pre-commit`)** | **PASS** | Pure LF line endings verified; clean index exits `0`. |
| **Isolated Repo Test — Clean Commit & Push** | **PASS** | Allowed `safe_app.py` (`os.getenv`) and `backend/.env.example`. |
| **Isolated Repo Test — Force-Staged `.env`** | **PASS** | `pre-commit` aborted commit (`exit 1`) with secret value redacted. |
| **Isolated Repo Test — Hardcoded Secret, Private Key, `.pt`, `.sqlite3`** | **PASS** | `pre-commit` blocked `leaked.py`, `priv.key`, `weights.pt`, and `local.sqlite3` without printing any secret value. |
| **Isolated Repo Test — Bypassed Commit (`--no-verify`) Blocked at Push** | **PASS** | `pre-push` aborted push to local bare remote (`exit 1`) with secret value redacted. |
| **Backend Security Hardening Suite (`pytest backend/test_security_hardening.py`)** | **PASS (`40/40`)** | `40 passed in 12.90s`, `0` failures, `0` warnings. |

---

## 8. Safe GitHub Upload Workflow (Going Forward)

Before any future push to GitHub:

1. Check changes: `git status`
2. Preview staging safely: `git add -n .`
3. Stage and commit normally (never pass `-f` on ignored files or `--no-verify` on commits):
   ```powershell
   git add .
   git commit -m "Describe your changes"
   ```
4. If the pre-commit guard blocks a file, unstage it safely without deleting your local file:
   ```powershell
   git reset HEAD <file>
   ```
5. Push only after confirming `git status` and hook checks pass (`pre-push` runs automatically as a second gate).
