# DataGenius AI — Autonomous Hybrid Multi-Agent Data Intelligence Workspace

Phase 2 Foundation + Universal Ingestion Kernel + Live SSE Control Center + Human Approval Gates + Two-Level Reporting.

## Features Implemented & Tested
- **4-Zone Interactive Workspace (`http://localhost:8000`):** Left Projects/Datasets/Version Rollback, Center 6-tab Workspace (AI Chat, Paginated DuckDB Data Grid, Quality Studio, Python & SQL Sandbox, Interactive BI Canvas, Coordinated Report A & Report B), Right Live SSE AI Control Center, and Bottom Verified Download Center.
- **Universal File Ingestion:** CSV, TSV, XLSX, XLS, JSON, Parquet, and SQLite converted into immutable versioned Parquet files (`v0`, `v1`, ...) queried via DuckDB.
- **Quality & Approval Safety:** Detects missing values, duplicates, business-key repeats, text-numeric mismatches, IQR outliers, and constant columns with pros/cons and information-loss estimates; blocks destructive drops (`>= 5%` rows) behind human approval with 1-click rollback.
- **Isolated Sandboxes:** Read-only DuckDB SQL (`enable_external_access=false`) and AST-guarded child-process Python execution (`15s` timeout).
- **Verified Exports:** Generates and verifies checksums for CSV, XLSX, Parquet, Report A (Plain Executive HTML), Report B (Technical Audit HTML), `.py`, `.sql`, `.ipynb`, and full `.zip` packages.

## Quick Start (Localhost)
```powershell
cd datagenius-ai
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **http://localhost:8000** in your browser.

## Run Automated Tests
```powershell
cd datagenius-ai
python -m pytest -v
```
