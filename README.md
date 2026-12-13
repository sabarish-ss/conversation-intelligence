# Conversation Intelligence System

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sabarish-ss/conversation-intelligence/blob/main/notebook.ipynb)

Convert raw multi-speaker meeting audio into speaker-attributed transcripts, structured `MeetingRecord` JSON via LangGraph and Gemini 3.8 Flash (`google_genai:gemini-3.8-flash`), calibrated judge scores, and spoken audio summaries.

## Quick Start
- **Notebook:** [`notebook.ipynb`](./notebook.ipynb) | [Open directly in Google Colab](https://colab.research.google.com/github/sabarish-ss/conversation-intelligence/blob/main/notebook.ipynb)
- **Runtime:** **T4 GPU** required for Whisper and speaker diarization
- **LLM & Stack:** `google_genai:gemini-3.8-flash` (`langchain-google-genai`, `langgraph`), `faster-whisper`, `pyannote.audio`, `gTTS`
- **Colab Auth:** Reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and `HF_TOKEN` automatically from Colab Secrets
- **Run Modes:** `QUICK_RUN = True` (2 min audio) | `QUICK_RUN = False` (10 min audio, small vs large-v3, 2/5/10s chunks)

## Architecture & Decision Flowchart

```text
                        ● Start: notebook.ipynb
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 0-1: Auth, T4 & Audio Load  │
                 │  • load_gemini_key() + HF_TOKEN   │
                 │  • AMI split or local upload      │
                 └─────────────────┬─────────────────┘
                                   │
         Batch Mode ───────────────┴─────────────── Live Streaming Sim (Step 7)
              │                                            │
              ▼                                            ▼
 ┌─────────────────────────┐                  ┌─────────────────────────┐
 │ Step 2: Whisper Eval    │                  │ Chunk audio: 2s / 5s /10s│
 │ • small vs large-v3     │                  │ Measure chunk-edge WER  │
 │ • Compute WER + runtime │                  │ Fix: overlap / batch    │
 └────────────┬────────────┘                  └────────────┬────────────┘
              │                                            │
              ▼                                            │
 ┌─────────────────────────┐                               │
 │ Step 3-4: Diarization   │                               │
 │ • Extract speaker turns │                               │
 │ • assign_speakers()     │                               │
 └────────────┬────────────┘                               │
              └─────────────────────┬──────────────────────┘
                                    ▼
                 ┌───────────────────────────────────┐
                 │  Step 5: LangGraph Text Track     │
                 │  • StateGraph extract_record()    │
                 │  • gemini-3.8-flash MeetingRecord │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 6: LLM Judge Calibration    │
                 │  • JudgeScore (1-5) vs Human      │
                 └─────────────────┬─────────────────┘
                                   │
         |Judge - Human| <= 1? ────┴──── Gap > 1?
                  │                             │
                  ▼                             ▼
       [ ✔ Judge Calibrated ]     [ ✖ Tighten Rubric (2 vs 5) ]
                  │                             │
                  └──────────────┬──────────────┘
                                 ▼
                 ┌───────────────────────────────────┐
                 │  Step 8: Text-to-Speech Output    │
                 │  • gTTS speaks summary back       │
                 └─────────────────┬─────────────────┘
                                   ▼
                 ● Step 9: Record Winner in Decision Log
```
