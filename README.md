# 📄 Resume2Job (formerly resume-matcher)
 
A Streamlit app that stores your profile in a local vector database and uses a [Groq](https://groq.com/) LLM to turn a job description into a tailored, ATS-friendly resume, built only from your real data.
 
## Live Demo
[https://resume2job.streamlit.app/](https://resume2job.streamlit.app/)
 
No setup needed. Enter your own Groq API key in the sidebar and run it in the browser.
 
## Features
- Bring your own Groq API key, entered in the sidebar and never stored
- Import an existing resume (PDF, DOCX or TXT): details are extracted automatically, missing fields are flagged, and you review and edit before saving
- Profile stored as small chunks (one per bullet or skill) in ChromaDB with local embeddings, so no extra API key is needed
- Only the chunks relevant to the job description are sent to the model, not your whole history
- Structured output validated against a schema, with automatic retries on invalid or cut-off replies
- Keyword coverage report: matched keywords and keywords your profile doesn't support
- Single-column `.docx` (standard headings, no tables) and Markdown download
- "Sent to the model" panel showing exactly which chunks were used and their relevance scores
- Multiple profiles, and a live list of the Groq models available to your key

## Setup
Requires Python 3.9+ and a [Groq API key](https://console.groq.com/keys).
 
```bash
git clone https://github.com/hamzaaumerr/resume2job.git
cd resume2job
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
 
Optional: pre-fill the key with the `GROQ_API_KEY` environment variable.
 
The first run downloads a small embedding model (about 80 MB). Your data is stored locally in `./chroma_db`.
 
## Usage 
1. Enter your Groq API key in the sidebar, click **Validate key & load models**, and choose a model.
2. In **My profile**, upload your resume (review the extracted details and fill in anything marked ⚠️ not found) or add entries manually.
3. In **Generate resume**, paste a job description and click **Generate tailored resume**.
4. Check the keyword coverage, then download the `.docx` or `.md`.
**Input:** your profile, by section, plus a pasted job description.
 
**Profile sections:**
 
| Section | How it's stored | Sent to the model |
|---|---|---|
| Contact info | One chunk | Always |
| Education | One chunk per entry | Always |
| Skills | One chunk per skill | Only relevant skills (plus any that appear word-for-word in the job post) |
| Experience | One chunk per bullet, embedded with its role header | Only relevant bullets, under their role header |
| Projects | One chunk per bullet, embedded with its project header | Only relevant bullets, under their project header |
 
Write experience and projects as a header line followed by `-` bullets so each bullet becomes its own searchable chunk:
 
```
Data Engineer, Acme GmbH (2022-2024)
- Built Airflow pipelines processing 2M rows/day
- Cut warehouse costs 30% by partitioning tables
```
 
**Output:** a resume (name, contact, summary, skills, experience, projects, education) plus:
 
| Field | Description |
|---|---|
| Matched keywords | Job-post keywords supported by your profile |
| Missing keywords | Job-post keywords with no support in your profile (never added to the resume) |
 
## Settings
| Setting | Description |
|---|---|
| Groq API key | Held in session memory only |
| Model | Fetched live from Groq after you validate your key (presets are used before that) |
| Profile name | Separate data sets, e.g. one per person |
| Max experience bullets | Cap on experience bullets sent to the model (default 8) |
| Max project bullets | Cap on project bullets sent to the model (default 4, 0 = none) |
| Max skills | Cap on skills sent to the model (default 15) |
| Min. relevance | Minimum similarity to the job description for a chunk to be sent (default 0.20). Raise it to send less, lower it to send more |
 
## Troubleshooting
| Problem | Fix |
|---|---|
| Malformed or invalid model output | The app retries automatically. If it keeps failing, pick another model, e.g. `openai/gpt-oss-120b` |
| Too much or too little profile data sent | Adjust **Min. relevance** and the max sliders, and check the *Profile data sent to the model* panel |
| Resume import finds nothing | Scanned/image-only PDFs aren't supported. Use a text-based file or add details manually |
| "Could not validate key" | Check the key at the [Groq console](https://console.groq.com/keys) and your network connection |
| Slow first run | The embedding model is downloaded once |
| Validation or `model_kwargs` errors | `pip install -U langchain-groq` |
| Deprecation warnings in the UI | `pip install -U streamlit` |
 
## Limitations
- No OCR, so scanned PDFs can't be imported.
- Output quality depends on the model you choose and how specific your profile is.
- LLM output can be wrong; always read the resume before sending it.
- Relevance scoring uses a small local embedding model, so you may need to tune **Min. relevance** for your data.

## Privacy 
- The API key is held in memory for the session and sent only to Groq.
- Your profile is stored locally in `./chroma_db`.
- Resume text (on import) and the retrieved profile chunks plus job description (on generation) are sent to Groq.
- If you deploy this publicly, the database is shared by everyone using that instance. Use unique profile names or add authentication first.