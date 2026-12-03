---
title: MammoCBIR API
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.9.1
app_file: run.py
pinned: false
---

# MammoCBIR Backend API

FastAPI backend service for Medical Content-Based Image Retrieval (CBIR) & Mammogram Benchmark System using ResNet-50, MobileNetV3-Small, and FAISS on the Mini-MIAS dataset.

## Endpoints
- `POST /api/search` — Visual similarity search using ResNet-50 or MobileNetV3-Small
- `POST /api/evaluate` — Batch confusion matrix & latency benchmark evaluation
- `GET /api/dashboard-stats` — Dataset distribution and evaluation logs
- `GET /docs` — Interactive Swagger API documentation
