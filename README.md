# NuEdge AI Analysis

**Where freight agents evolve.**

NuEdge AI Analysis is a sales call coaching tool built for freight brokers. Upload a sales call recording and get instant AI-powered feedback grounded in the NuEdge Sales Principles — a freight-specific emotional intelligence framework.

## Features

- 🎙 **Call Transcription** — Powered by AssemblyAI with speaker diarization
- 🧠 **Cortex™ Coaching** — GPT-4 analysis against NuEdge Sales Principles (EQ-based freight coaching)
- 📊 **Section Scoring** — Intro, Discovery, and Close segments scored individually
- 📥 **PDF Reports** — Downloadable coaching reports with NuEdge branding
- 📋 **Admin Dashboard** — Usage tracking across all analyzed calls

## NuEdge Sales Principles

Cortex™ evaluates calls against freight-specific EQ techniques:
- Pattern interruption openers ("Is this a crazy time to call?")
- Neutral framing ("I'm not sure if this makes sense for you…")
- Soft closers ("Would it be crazy to…", "What would have to happen for…")
- Discovery questions and curiosity-based probing
- Emotional detachment from outcomes

## Setup

### Prerequisites

- Python 3.9+
- [AssemblyAI API key](https://www.assemblyai.com/)
- [OpenAI API key](https://platform.openai.com/)

### Installation

```bash
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file or set these in your environment:

```
OPENAI_API_KEY=your_openai_key
ASSEMBLYAI_API_KEY=your_assemblyai_key
SESSION_SECRET=your_secret_key
```

### Run

```bash
python main.py
```

Then open [http://localhost:5000](http://localhost:5000).

## Project Structure

```
nuedge-call-analyzer/
├── main.py                  # Flask app — all routes and logic
├── requirements.txt
├── templates/
│   ├── upload.html          # Upload form
│   ├── result.html          # Coaching results page
│   └── admin.html           # Admin usage dashboard
├── static/
│   ├── nuedge_logo.png      # NuEdge brand logo
│   └── cortex_logo.png      # Cortex™ logo
└── uploads/                 # Temporary audio file storage (gitignored)
```

## Deployment

This app was originally hosted on Replit. It can be deployed to any platform that supports Python/Flask (Railway, Render, Fly.io, etc.).

Set the three environment variables listed above and run `python main.py`.

---

*Powered by Cortex™ — The Emotional Intelligence Engine*
