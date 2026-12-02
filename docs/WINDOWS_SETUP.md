# Windows 11 Local Setup Guide (VS Code + Ryzen 7 + GTX 1650)

This guide explains how to run the full Python FastAPI + LangGraph backend and React Vite frontend natively on Windows 11.

## Prerequisites
- **Python 3.11+** (`winget install Python.Python.3.11`)
- **Node.js 20+** (`winget install OpenJS.NodeJS.LTS`)
- **Visual Studio Code** with Python and ESLint extensions
- **Google AI Studio API Key** (`GEMINI_API_KEY`)

## 1. Configure Environment Variables
From the project root in PowerShell:
```powershell
Copy-Item .env.example .env
notepad .env
```
Set `GEMINI_API_KEY` to your Google AI Studio key. Leave `DATABASE_URL="sqlite:///./data/researchmind.db"`.

## 2. Set Up the Python Backend (`backend/`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

> **Note for GTX 1650 (4 GB VRAM):** `faiss-cpu` and `BAAI/bge-small-en-v1.5` run on CPU to reserve your 4 GB GPU memory for PyTorch tabular/small-tensor experiments. If you want CUDA support for PyTorch experiments, install the matching PyTorch CUDA wheel from `https://pytorch.org/get-started/locally/`.

## 3. Start the FastAPI Server
From the project root (with `.venv` activated):
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify health at `http://127.0.0.1:8000/api/health` and interactive OpenAPI docs at `http://127.0.0.1:8000/docs`.

## 4. Start the React Frontend (`frontend/`)
Open a second PowerShell terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite automatically proxies all `/api/*` requests to `http://127.0.0.1:8000`.

## 5. Run the Test Suite
With `.venv` activated from the project root:
```powershell
pytest backend\tests
```
