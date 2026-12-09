# FitPulse-Health-Anomaly-Detection-from-Fitness-Devices-Infosys-Internship-Virtual

## Per-Stage AI Chatbot Setup (`Ask AI about this stage`)

Each stage across Milestones 1–4 includes an **"🤖 Ask AI about this stage"** expander powered by Anthropic Claude. It explains the actual results produced in that stage (and reminds you to run the stage first if you have not executed it yet).

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your Anthropic API key (never commit secrets)

Create `.streamlit/secrets.toml` (already listed in `.gitignore`):

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
# Optional: override the default model
# ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
```

Alternatively, set environment variables before launching Streamlit:

```bash
# PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
# Optional:
$env:ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
```

If no API key is configured, FitPulse displays a friendly setup message inside the chatbot expander while keeping all data-prep, ML, anomaly-detection, and dashboard features working normally.

### 3. Run the app

```bash
streamlit run main_app.py
```

### Privacy & Scoping Notes
- Only aggregate metrics, column metadata, caveats, and at most 10 sample rows are shared with the AI model—raw heart-rate and minute-level sleep rows are never sent.
- Each stage maintains its own isolated chat history (`st.session_state["chat_history"][stage_id]`) and recorded results (`st.session_state["stage_ctx"][stage_id]`), persisting when switching stages via the sidebar.
- Statistical anomalies and clusters are analytical results, not medical diagnoses.
