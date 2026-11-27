import os

import streamlit as st

from extract import CONTACT_FIELDS, compose_contact, extract_profile, extract_text, to_draft
from llm import DEFAULT_MODELS, generate_resume, list_chat_models, to_docx, to_markdown
from store import SECTIONS, ProfileStore, chunk_text, format_hits, format_skills

st.set_page_config(page_title="Resume2Job", page_icon="📄", layout="wide")


@st.cache_resource
def get_store(profile: str) -> ProfileStore:
    return ProfileStore(profile)


# ---------------- sidebar: key, model, profile ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    # Key lives only in this browser session's memory; it is never written to disk.
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get a free key at console.groq.com/keys. Not stored anywhere.",
    ).strip()

    if st.button("Validate key & load models", disabled=not api_key):
        try:
            st.session_state["models"] = list_chat_models(api_key)
            st.success(f"Key OK, {len(st.session_state['models'])} models available")
        except Exception as e:
            st.session_state.pop("models", None)
            st.error(f"Could not validate key: {e}")

    models = st.session_state.get("models") or DEFAULT_MODELS
    model = st.selectbox("Model", models)

    st.divider()
    profile = st.text_input("Profile name", value="default", help="Separate data sets, e.g. one per person.")
    st.subheader("Retrieval")
    k_exp = st.slider("Max experience bullets", 2, 20, 8)
    k_proj = st.slider("Max project bullets", 0, 15, 4)
    k_skill = st.slider("Max skills", 5, 30, 15)
    min_sim = st.slider(
        "Min. relevance", 0.0, 0.8, 0.20, 0.05,
        help="Only profile chunks at least this similar to the job description are sent to the model. "
             "Raise it to send less, lower it to send more.",
    )

store = get_store(profile)

st.title("📄 Resume2Job")
st.caption("Store your details once. Paste a job description. Get an ATS-friendly resume built only from your real data.")

tab_profile, tab_generate = st.tabs(["1 · My profile", "2 · Generate resume"])

# ---------------- profile tab ----------------
with tab_profile:
    hints = {
        "contact": "Jane Doe\njane@email.com | +1 555 0100 | Berlin, DE\nlinkedin.com/in/jane | github.com/jane",
        "education": "BSc Computer Science, TU Berlin, 2018–2022. GPA 3.8. Thesis on graph neural networks.",
        "skills": "Python, SQL, PyTorch, Docker, AWS (S3, Lambda), CI/CD",
        "experience": "Data Engineer, Acme GmbH (2022–2024)\n- Built Airflow pipelines processing 2M rows/day\n- Cut warehouse costs 30% by partitioning tables",
        "projects": "Resume2Job: RAG app using ChromaDB and Groq to tailor resumes to job descriptions.",
    }
    if msg := st.session_state.pop("flash", None):
        st.success(msg)

    # ----- import from an existing resume -----
    profile_empty = not store.list("contact") and not store.list("experience")
    with st.expander("📎 Import from an existing resume (PDF / DOCX / TXT)", expanded=profile_empty):
        st.caption(
            "The resume text is sent to Groq (using your key) to extract details. "
            "You review and edit everything before it is saved."
        )
        up = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt", "md"])
        if st.button("🔍 Extract details", disabled=up is None):
            if not api_key:
                st.error("Enter your Groq API key in the sidebar first.")
            else:
                try:
                    with st.spinner(f"Reading resume with {model}…"):
                        parsed = extract_profile(api_key, model, extract_text(up.name, up.getvalue()))
                    st.session_state["draft"] = to_draft(parsed)
                    st.session_state["draft_v"] = st.session_state.get("draft_v", 0) + 1
                except Exception as e:
                    st.session_state.pop("draft", None)
                    st.error(f"Could not extract details: {e}")

        draft = st.session_state.get("draft")
        if draft:
            v = st.session_state["draft_v"]
            missing = [lbl for k, lbl in CONTACT_FIELDS.items() if not draft["contact"][k].strip()]
            missing += [SECTIONS[k] for k in ("education", "skills", "experience", "projects") if not draft[k]]
            if missing:
                st.warning("Not found in your resume: " + ", ".join(missing) + ". Fill in what you want below.")
            else:
                st.success("Everything was found. Review it below.")

            st.markdown("**Contact info**")
            cols = st.columns(2)
            for n, (k, lbl) in enumerate(CONTACT_FIELDS.items()):
                cols[n % 2].text_input(
                    lbl + ("" if draft["contact"][k].strip() else "  ⚠️ not found"),
                    value=draft["contact"][k],
                    key=f"d{v}_contact_{k}",
                )

            for sec in ("skills", "education", "experience", "projects"):
                st.markdown(f"**{SECTIONS[sec]}**")
                for i, entry in enumerate(draft[sec]):
                    st.text_area(f"{SECTIONS[sec]} #{i + 1}", value=entry, key=f"d{v}_{sec}_{i}",
                                 height=130, label_visibility="collapsed")
                st.text_area(f"Add {SECTIONS[sec].lower()} manually", key=f"d{v}_{sec}_new", height=90,
                             placeholder="Optional: add anything that was missed." if draft[sec] else
                             "Nothing found. Add it here.")

            replace = st.checkbox("Replace my existing profile data", value=False,
                                  help="Off = import is added to what you already have (may duplicate).")
            c1, c2 = st.columns(2)
            if c1.button("💾 Save to profile", type="primary"):
                if replace:
                    for sec in SECTIONS:
                        for e in store.list(sec):
                            store.delete(e["id"])
                saved = 0
                contact = compose_contact({k: st.session_state.get(f"d{v}_contact_{k}", "") for k in CONTACT_FIELDS})
                if contact:
                    store.add("contact", contact)
                    saved += 1
                for sec in ("skills", "education", "experience", "projects"):
                    keys = [f"d{v}_{sec}_{i}" for i in range(len(draft[sec]))] + [f"d{v}_{sec}_new"]
                    for key in keys:
                        txt = st.session_state.get(key, "").strip()
                        if txt:
                            store.add(sec, txt)
                            saved += 1
                st.session_state.pop("draft", None)
                st.session_state["flash"] = f"Saved {saved} entries to your profile."
                st.rerun()
            if c2.button("Discard"):
                st.session_state.pop("draft", None)
                st.rerun()

    st.subheader("Add an entry manually")
    section = st.selectbox("Section", list(SECTIONS), format_func=SECTIONS.get)
    with st.form("add_entry", clear_on_submit=True):
        text = st.text_area("New entry", height=150, placeholder=hints[section])
        if st.form_submit_button("➕ Add to profile") and text.strip():
            store.add(section, text)
            st.rerun()

    st.subheader("Saved entries")
    for key, label in SECTIONS.items():
        entries = store.list(key)
        with st.expander(f"{label} ({len(entries)} entries, {store.count(key)} searchable chunks)"):
            if not entries:
                st.caption("Nothing yet.")
            for e in entries:
                c1, c2 = st.columns([10, 1])
                c1.text(e["text"])
                if c2.button("🗑", key=f"del_{e['id']}"):
                    store.delete(e["id"])
                    st.rerun()

# ---------------- generate tab ----------------
with tab_generate:
    jd = st.text_area("Job description", height=260, placeholder="Paste the full job posting here…")
    if st.button("✨ Generate tailored resume", type="primary"):
        if not api_key:
            st.error("Enter your Groq API key in the sidebar first.")
        elif not jd.strip():
            st.error("Paste a job description.")
        elif not store.list("contact") and not store.list("experience"):
            st.error("Add some profile data first (at least contact info and experience).")
        else:
            chunks = chunk_text(jd)
            hits = {
                "experience": store.retrieve("experience", chunks, k_exp, min_sim, min_keep=3),
                "projects": store.retrieve("projects", chunks, k_proj, min_sim),
                "skills": store.retrieve("skills", chunks, k_skill, min_sim, min_keep=5, literal_text=jd),
            }
            context = {
                "contact": store.all_texts("contact"),
                "education": store.all_texts("education"),
                "skills": [format_skills(hits["skills"])] if hits["skills"] else [],
                "experience": format_hits(hits["experience"]),
                "projects": format_hits(hits["projects"]),
            }
            st.session_state["hits"] = hits
            st.session_state["totals"] = {k: store.count(k) for k in hits}
            with st.spinner(f"Generating with {model}…"):
                try:
                    st.session_state["resume"] = generate_resume(api_key, model, jd, context)
                    st.session_state["context"] = context
                except Exception as e:
                    st.session_state.pop("resume", None)
                    st.error(f"Generation failed: {e}")

    resume = st.session_state.get("resume")
    if resume:
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Your tailored resume")
            md = to_markdown(resume)
            st.markdown(md)
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Download .docx", to_docx(resume), "resume.docx",
                               "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            d2.download_button("⬇️ Download .md", md, "resume.md", "text/markdown")
        with right:
            st.subheader("Keyword coverage")
            st.markdown("**✅ Matched**")
            st.write(", ".join(resume.keywords_matched) or "-")
            st.markdown("**⚠️ In the job post but not in your profile**")
            st.write(", ".join(resume.keywords_missing) or "-")
            st.caption("Add real experience for missing keywords to your profile; the app will not invent them.")
            with st.expander("Profile data sent to the model (retrieved for this job)"):
                hits, totals = st.session_state.get("hits", {}), st.session_state.get("totals", {})
                for sec in ("experience", "projects", "skills"):
                    st.markdown(f"**{SECTIONS[sec]}**: sent {len(hits.get(sec, []))} of {totals.get(sec, 0)} chunks")
                    for h in hits.get(sec, []):
                        label = f"{h['header']}: " if h["header"] else ""
                        st.text(f"[{h['similarity']:.2f}{' exact' if h['via'] == 'exact' else ''}] {label}{h['text']}")
                st.caption("Contact info and education are always included.")
