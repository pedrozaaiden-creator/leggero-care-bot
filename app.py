import os
import io
import csv
import json
import re
import math
import time
import uuid
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
SUPPORT_PHONE = "877-708-5439"
DATA_FILE = "manual_embeddings.json"
MANUALS_DIR = "manuals"
LOG_FILE = "chat_logs.csv"
TICKET_FILE = "support_tickets.csv"

QUICK_SPECS = {
    "Reach 12": {
        "Capacity": "80 lbs (36 kg)",
        "Seat Width": "12\" (30 cm)",
        "Seat Depth": "7.5–12.5\" (19–32 cm)",
        "Chair Weight": "27 lbs (12 kg)",
        "Folded Size": "31\" × 21.5\" × 18\"",
    },
    "Reach 14": {
        "Capacity": "110 lbs (50 kg)",
        "Seat Width": "14\" (36 cm)",
        "Seat Depth": "10–14.5\" (25–37 cm)",
        "Chair Weight": "29 lbs (13 kg)",
        "Folded Size": "31\" × 23.5\" × 18\"",
    },
    "Reach 16": {
        "Capacity": "150 lbs (68 kg)",
        "Seat Width": "16\" (41 cm)",
        "Seat Depth": "12.5–18\" (32–46 cm)",
        "Chair Weight": "31 lbs (14 kg)",
        "Folded Size": "33\" × 25.5\" × 18\"",
    },
    "Trak 12": {
        "Capacity": "80 lbs (36 kg)",
        "Seat Width": "6–12\" (15–30 cm)",
        "Seat Depth": "8.5–15\" (22–38 cm)",
        "Chair Weight": "36 lbs base / 47 lbs w/ acc.",
        "Folded Size": "39\" × 21\" × 22.5\"",
    },
    "Trak 14": {
        "Capacity": "80 lbs (36 kg)",
        "Seat Width": "8–14\" (20–36 cm)",
        "Seat Depth": "8.5–15\" (22–38 cm)",
        "Chair Weight": "37 lbs base / 50 lbs w/ acc.",
        "Folded Size": "35\" × 17\" × 24.5\"",
    },
}

BASE_MODEL_GROUPS = {
    "Enzo": ["Enzo User Manual.pdf"],
    "LT": ["LT User Manual.pdf"],
    "Reach 12": ["Reach User Manual.pdf", "Leggero_Reach_Brochure_COMPRESSED.pdf"],
    "Reach 14": ["Reach User Manual.pdf", "Leggero_Reach_Brochure_COMPRESSED.pdf"],
    "Reach 16": ["Reach User Manual.pdf", "Leggero_Reach_Brochure_COMPRESSED.pdf"],
    "Reach (All Sizes)": ["Reach User Manual.pdf", "Leggero_Reach_Brochure_COMPRESSED.pdf"],
    "Trak 12": ["Trak User Manual.pdf", "Leggero_Trak_Brochure_COMPRESSED.pdf"],
    "Trak 14": ["Trak User Manual.pdf", "Leggero_Trak_Brochure_COMPRESSED.pdf"],
    "Trak (All Sizes)": ["Trak User Manual.pdf", "Leggero_Trak_Brochure_COMPRESSED.pdf"],
}

STARTER_QUESTIONS = [
    "How do I clean the upholstery and frame?",
    "How do I fold and unfold the wheelchair?",
    "How do I check or adjust the wheel locks/brakes?",
    "What is the weight capacity and warranty info?",
]

st.set_page_config(page_title="Leggero Care & Maintenance Assistant", page_icon="🦽", layout="centered")

@st.cache_resource
def get_client():
    return genai.Client()

@st.cache_data
def load_pages():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def get_model_groups(pages):
    groups = {k: list(v) for k, v in BASE_MODEL_GROUPS.items()}
    known_files = {src for files in groups.values() for src in files}
    
    extra_sources = sorted(set(p["source"] for p in pages if p["source"] not in known_files))
    for src in extra_sources:
        clean_label = src.replace(".pdf", "").replace(".PDF", "").replace("_", " ")
        groups[clean_label] = [src]
        
    groups["All Models"] = None
    return groups

def ingest_uploaded_pdf(uploaded_file, existing_pages):
    filename = uploaded_file.name
    file_bytes = uploaded_file.getvalue()

    os.makedirs(MANUALS_DIR, exist_ok=True)
    with open(os.path.join(MANUALS_DIR, filename), "wb") as f:
        f.write(file_bytes)

    reader = PdfReader(io.BytesIO(file_bytes))
    new_pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            new_pages.append({
                "source": filename,
                "page": page_num,
                "content": text.strip()
            })

    if not new_pages:
        return 0

    client = get_client()
    batch_size = 20
    for i in range(0, len(new_pages), batch_size):
        batch = new_pages[i:i + batch_size]
        texts = [f"Source: {p['source']} | Page {p['page']}\n{p['content']}" for p in batch]
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
        )
        for page_obj, emb in zip(batch, result.embeddings):
            page_obj["embedding"] = emb.values
        time.sleep(0.3)

    updated_pages = [p for p in existing_pages if p["source"] != filename] + new_pages
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(updated_pages, f)

    st.cache_data.clear()
    return len(new_pages)

def log_interaction(log_id, model_name, question, reply, matches):
    file_exists = os.path.exists(LOG_FILE)
    triggered_fallback = SUPPORT_PHONE in reply
    status = "FALLBACK_TO_SUPPORT" if triggered_fallback else "ANSWERED"
    top_source = f"{matches[0]['source']} (p.{matches[0]['page']})" if matches else "None"

    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["ID", "Timestamp", "Model", "Question", "Status", "Feedback", "Top_Source", "Bot_Reply"])
        writer.writerow([
            log_id,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            model_name,
            question,
            status,
            "None",
            top_source,
            reply.replace("\n", " ")
        ])

def update_feedback_in_csv(log_id, rating):
    if not os.path.exists(LOG_FILE):
        return
    with open(LOG_FILE, mode="r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return

    header = rows[0]
    if "ID" not in header or "Feedback" not in header:
        return
    id_idx = header.index("ID")
    fb_idx = header.index("Feedback")

    for row in rows[1:]:
        if len(row) > max(id_idx, fb_idx) and row[id_idx] == log_id:
            row[fb_idx] = rating

    with open(LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def describe_image_for_search(image_bytes, mime_type, user_question, model_name):
    client = get_client()
    vision_prompt = f"""You are a pediatric wheelchair technician assistant examining a parent's photo of their {model_name} wheelchair.
Parent's note/question: "{user_question}"

Identify the specific wheelchair component, hardware, strap, wheel, brake, folding mechanism, or issue visible in the photo using standard wheelchair manual terminology (3 to 12 words). Output ONLY those descriptive search keywords so we can look up the exact section in the user manual."""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                vision_prompt
            ],
            config=types.GenerateContentConfig(temperature=0.0)
        )
        return response.text.strip()
    except Exception:
        return user_question

def build_search_query(question, chat_history):
    past_user_msgs = [m["content"] for m in chat_history if m["role"] == "user"]
    if past_user_msgs:
        return f"{past_user_msgs[-1]} {question}"
    return question

def find_relevant_pages(search_query, pages, allowed_sources=None, top_k=10):
    if allowed_sources:
        filtered_pages = [p for p in pages if p["source"] in allowed_sources]
    else:
        filtered_pages = pages

    client = get_client()
    q_result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=search_query,
    )
    q_vec = q_result.embeddings[0].values

    scored = []
    for p in filtered_pages:
        score = cosine_similarity(q_vec, p["embedding"])
        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_matches = []
    for score, page in scored[:top_k]:
        if score > 0.45:
            top_matches.append({
                "source": page["source"],
                "page": page["page"],
                "content": page["content"],
                "score": round(score * 100, 1)
            })
    return top_matches

def parse_response_and_followups(raw_text):
    if "---FOLLOWUPS---" not in raw_text:
        return raw_text.strip(), []
    answer_part, followups_part = raw_text.split("---FOLLOWUPS---", 1)
    suggestions = []
    for line in followups_part.strip().splitlines():
        cleaned = line.strip().lstrip("-*1234567890. ").strip()
        if cleaned:
            suggestions.append(cleaned)
    return answer_part.strip(), suggestions[:2]

def ask_bot(question, pages, model_name, allowed_sources, chat_history, image_data=None):
    if image_data:
        img_bytes, img_mime = image_data
        visual_terms = describe_image_for_search(img_bytes, img_mime, question, model_name)
        search_query = f"{visual_terms} {question}"
    else:
        search_query = build_search_query(question, chat_history)
    matches = find_relevant_pages(search_query, pages, allowed_sources)
    
    if not matches:
        fallback = f"I couldn't find information about that for the **{model_name}**. Please call customer support at **{SUPPORT_PHONE}** for help."
        return fallback, [], []

    context = "\n\n".join(
        f"--- Source: {m['source']} | Page {m['page']} ---\n{m['content']}"
        for m in matches
    )

    recent_history = chat_history[-6:]
    history_text = ""
    if recent_history:
        formatted_turns = []
        for msg in recent_history:
            speaker = "Parent" if msg["role"] == "user" else "Assistant"
            formatted_turns.append(f"{speaker}: {msg['content']}")
        history_text = "Recent Conversation History:\n" + "\n".join(formatted_turns) + "\n\n"

    system_prompt = f"""You are a helpful multilingual wheelchair maintenance and care assistant for parents.
STRICT RULES:
1. ALWAYS write your response in English unless the Parent's Latest Question is clearly written in a non-English language (such as Spanish). Ignore the language of the Manual Excerpts when choosing your response language.
2. Answer ONLY using the facts explicitly written in the English Manual Excerpts provided below, translating the facts accurately into the parent's language. If the selected model specifies a size (such as Reach 12, Reach 14, Reach 16, Trak 12, or Trak 14), report ONLY the specifications and instructions for that exact size column and ignore other sizes. Do NOT guess, assume, or use outside knowledge.
3. Use the Recent Conversation History only to understand what follow-up words like "it", "that", or "the latch" refer to. Never treat past chat messages as a factual source—every fact must come from the Manual Excerpts.
4. Always keep the exact English PDF filename and page number(s) in brackets for every fact you provide (e.g., [Reach User Manual.pdf, Page 12]).
5. If the answer is NOT clearly contained in the excerpts below, do NOT try to answer. Reply ONLY with a natural translation in the parent's language of: "I don't see that covered for the {model_name}. Please contact customer support at {SUPPORT_PHONE} for assistance."
6. Whenever the Manual Excerpts state an explicit safety warning, caution, or hazard (such as weight limits, wheel lock requirements, or salt-water damage), put that warning on its own line starting with "⚠️ WARNING: " (followed by the exact manual fact and citation).
7. ONLY when you successfully answer the question from the manual (never on a fallback), add a line containing exactly ---FOLLOWUPS--- at the very end, followed by 2 short natural follow-up questions (one per line, in the parent's language) that ARE directly answered in the Manual Excerpts above.
"""

    prompt = f"{history_text}Manual Excerpts:\n{context}\n\nParent's Latest Question: {question}"

    client = get_client()
    for attempt in range(2):
        try:
            if image_data:
                img_bytes, img_mime = image_data
                model_contents = [types.Part.from_bytes(data=img_bytes, mime_type=img_mime), prompt]
            else:
                model_contents = prompt
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=model_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                )
            )
            clean_reply, followups = parse_response_and_followups(response.text)
            if SUPPORT_PHONE in clean_reply:
                return clean_reply, [], []
            return clean_reply, matches, followups
        except Exception:
            if attempt == 0:
                time.sleep(1.5)

    fallback_err = f"Our AI assistant is experiencing high traffic right now. Please try your question again in a moment, or call customer support at **{SUPPORT_PHONE}** for immediate help."
    return fallback_err, [], []

def clean_speech_text(text):
    clean = re.sub(r"\[[^\]]+\.pdf[^\]]*\]", "", text, flags=re.IGNORECASE)
    clean = re.sub(r"[*#_`>]", "", clean)
    clean = clean.replace("•", ". ").replace("\n", ". ")
    return re.sub(r"\s+", " ", clean).strip()

def render_read_aloud(text, log_id="speech", compact=False):
    safe_js_text = json.dumps(clean_speech_text(text))

    if compact:
        html_code = f"""
        <div style="margin: 2px 0 0 0; font-family: sans-serif;">
            <button title="Read this step aloud" onclick="speakChunk_{log_id}()" style="background:#1F242D; color:#F0F6FC; border:1px solid #30363D; border-radius:6px; padding:2px 7px; font-size:12px; cursor:pointer;">
                🔊
            </button>
        </div>
        <script>
        function getBestVoice_{log_id}() {{
            const voices = window.speechSynthesis.getVoices();
            const preferred = ["Microsoft Aria Online (Natural)", "Microsoft Jenny Online (Natural)", "Microsoft Guy Online (Natural)", "Google US English", "Microsoft Zira"];
            for (const name of preferred) {{
                const match = voices.find(v => v.name.includes(name));
                if (match) return match;
            }}
            return voices.find(v => v.lang.startsWith("en") && v.name.includes("Natural")) || voices.find(v => v.lang.startsWith("en")) || null;
        }}
        function speakChunk_{log_id}() {{
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance({safe_js_text});
            const v = getBestVoice_{log_id}();
            if (v) utter.voice = v;
            utter.rate = 0.96;
            utter.pitch = 1.02;
            window.speechSynthesis.speak(utter);
        }}
        </script>
        """
        components.html(html_code, height=30)
    else:
        html_code = f"""
        <div style="margin: 4px 0 6px 0; font-family: sans-serif;">
            <button onclick="speakAll_{log_id}()" style="background:#1F242D; color:#F0F6FC; border:1px solid #30363D; border-radius:6px; padding:4px 10px; font-size:12px; cursor:pointer; margin-right:6px;">
                🔊 Read All
            </button>
            <button onclick="window.speechSynthesis.cancel()" style="background:#1F242D; color:#9BA3AF; border:1px solid #30363D; border-radius:6px; padding:4px 10px; font-size:12px; cursor:pointer;">
                ⏹️ Stop
            </button>
        </div>
        <script>
        function getBestVoiceAll_{log_id}() {{
            const voices = window.speechSynthesis.getVoices();
            const preferred = ["Microsoft Aria Online (Natural)", "Microsoft Jenny Online (Natural)", "Microsoft Guy Online (Natural)", "Google US English", "Microsoft Zira"];
            for (const name of preferred) {{
                const match = voices.find(v => v.name.includes(name));
                if (match) return match;
            }}
            return voices.find(v => v.lang.startsWith("en") && v.name.includes("Natural")) || voices.find(v => v.lang.startsWith("en")) || null;
        }}
        function speakAll_{log_id}() {{
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance({safe_js_text});
            const v = getBestVoiceAll_{log_id}();
            if (v) utter.voice = v;
            utter.rate = 0.96;
            utter.pitch = 1.02;
            window.speechSynthesis.speak(utter);
        }}
        </script>
        """
        components.html(html_code, height=38)

def render_bot_message_with_audio(text, log_id):
    lines = text.splitlines()
    line_idx = 0
    for line in lines:
        stripped = line.strip()
        if stripped:
            c_text, c_btn = st.columns([11, 1])
            clean_check = stripped.lstrip("*-• ").strip()
            if clean_check.startswith("⚠️ WARNING:") or clean_check.startswith("WARNING:"):
                c_text.warning(clean_check)
            else:
                c_text.markdown(line)
            with c_btn:
                render_read_aloud(stripped, f"{log_id}_l{line_idx}", compact=True)
            line_idx += 1
    render_read_aloud(text, f"{log_id}_all", compact=False)

def render_sources(sources):
    if not sources:
        return
    st.caption("Sources used (click a page to read full excerpt):")
    for src in sources[:3]:
        label = f"📄 {src['source']} — Page {src['page']} (Match: {src['score']}%)"
        with st.expander(label):
            st.text(src["content"])

def render_feedback_buttons(msg):
    log_id = msg.get("log_id")
    if not log_id:
        return
    current_fb = msg.get("feedback")
    if current_fb:
        icon = "👍" if current_fb == "Helpful" else "👎"
        st.caption(f"{icon} Thanks for your feedback ({current_fb})!")
        return

    col1, col2, _ = st.columns([1.3, 1.6, 5])
    if col1.button("👍 Helpful", key=f"up_{log_id}"):
        msg["feedback"] = "Helpful"
        update_feedback_in_csv(log_id, "Helpful")
        st.rerun()
    if col2.button("👎 Not helpful", key=f"down_{log_id}"):
        msg["feedback"] = "Not Helpful"
        update_feedback_in_csv(log_id, "Not Helpful")
        st.rerun()

def save_support_ticket(ticket_id, model_name, question, parent_name, contact_info, notes):
    file_exists = os.path.exists(TICKET_FILE)
    with open(TICKET_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Ticket_ID", "Timestamp", "Model", "Parent_Name", "Contact", "Original_Question", "Extra_Notes"])
        writer.writerow([
            ticket_id,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            model_name,
            parent_name.strip(),
            contact_info.strip(),
            question,
            notes.strip().replace("\n", " ")
        ])

def render_callback_form(msg, selected_model):
    needs_help = (SUPPORT_PHONE in msg.get("content", "")) or (msg.get("feedback") == "Not Helpful")
    if not needs_help:
        return

    log_id = msg.get("log_id", "ticket")
    if msg.get("ticket_submitted"):
        st.success(f"Callback request submitted! A Leggero specialist will reach out to **{msg['ticket_contact']}** soon.")
        return

    with st.expander("📞 Request a Callback from Leggero Support", expanded=True):
        with st.form(key=f"cb_form_{log_id}"):
            st.caption("Prefer not to wait on hold? Leave your info and our team will call or email you back.")
            c1, c2 = st.columns(2)
            parent_name = c1.text_input("Your Name", placeholder="e.g., Sarah Miller")
            contact_info = c2.text_input("Phone or Email", placeholder="e.g., (512) 555-0142")
            notes = st.text_area("Additional details (optional)", value=f"Question about {selected_model}: {msg.get('user_question', '')}", height=70)
            submitted = st.form_submit_button("Send Callback Request", use_container_width=True)

            if submitted:
                if not parent_name.strip() or not contact_info.strip():
                    st.error("Please enter both your name and a phone number or email.")
                else:
                    save_support_ticket(log_id, selected_model, msg.get("user_question", ""), parent_name, contact_info, notes)
                    msg["ticket_submitted"] = True
                    msg["ticket_contact"] = contact_info.strip()
                    st.rerun()

def build_care_summary(messages, model_name):
    lines = [
        f"# LEGGERO {model_name.upper()} — CARE & MAINTENANCE SUMMARY",
        f"Generated on: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
        f"Leggero Customer Support: {SUPPORT_PHONE}",
        "=" * 60,
        ""
    ]
    q_num = 1
    for msg in messages:
        if msg["role"] == "user":
            clean_q = msg["content"].replace("📸 *[Photo attached]* ", "[Photo Attached] ")
            lines.append(f"### {q_num}. Question: {clean_q}")
            q_num += 1
        elif msg["role"] == "assistant":
            lines.append(msg["content"])
            lines.append("\n" + "-" * 40 + "\n")
    return "\n".join(lines)

SAFETY_CHECKLISTS = {
    "Before Every Use (Daily)": [
        ("Wheel Locks / Brakes", "Engage both wheel locks and verify the rear wheels do not roll or slip."),
        ("Folding Latch & Frame", "Confirm the frame is completely unfolded and all locking latches are fully clicked into place."),
        ("Harness & Positioning Straps", "Inspect pelvic belt, chest harness, and buckles for fraying, tears, or loose stitching."),
        ("Tires & Casters", "Check front casters and rear wheels for debris, hair buildup, flat spots, or wobbling."),
    ],
    "Weekly Maintenance": [
        ("Upholstery & Seat Pan", "Wipe down frame tubing and check fabric/cushions for dampness, tears, or loose Velcro."),
        ("Quick-Release Axles", "Press axle release buttons and confirm rear wheels lock securely back onto the frame."),
        ("Footrest & Tilt Mechanism", "Verify footplate bolts are tight and tilt/recline adjustments lock smoothly without slipping."),
    ],
    "Monthly Inspection": [
        ("Fasteners, Bolts & Nuts", "Check all frame bolts, caster forks, and push-handle hardware for tightness."),
        ("Frame & Welds", "Inspect aluminum tubing and moving joints for any cracks, bends, or unusual squeaks."),
    ]
}

def render_safety_checklist(model_name):
    st.subheader(f"Routine Safety Inspection — {model_name}")
    st.caption("Check off each item as you inspect your chair. Need help adjusting a part? Click the button next to any step.")

    total_items = sum(len(items) for items in SAFETY_CHECKLISTS.values())
    checked_count = 0

    # First pass to count checked boxes for the top progress bar
    for section, items in SAFETY_CHECKLISTS.items():
        for idx, (title, _) in enumerate(items):
            key = f"chk_{model_name}_{section}_{idx}"
            if st.session_state.get(key, False):
                checked_count += 1

    st.progress(checked_count / total_items, text=f"Inspection Progress: {checked_count} of {total_items} checks complete")

    if checked_count == total_items:
        st.success("All safety checks passed! Your wheelchair is ready for use.")

    for section, items in SAFETY_CHECKLISTS.items():
        st.markdown(f"#### {section}")
        for idx, (title, desc) in enumerate(items):
            key = f"chk_{model_name}_{section}_{idx}"
            c1, c2 = st.columns([4.5, 1.5])
            c1.checkbox(f"**{title}:** {desc}", key=key)
            if c2.button("How to check/fix", key=f"fix_{model_name}_{section}_{idx}", use_container_width=True):
                st.session_state["checklist_auto_question"] = f"How do I inspect, clean, or adjust the {title.lower()} on my {model_name}?"
                st.rerun()

    if st.button("Reset Checklist", use_container_width=False):
        for section, items in SAFETY_CHECKLISTS.items():
            for idx, _ in enumerate(items):
                key = f"chk_{model_name}_{section}_{idx}"
                st.session_state[key] = False
        st.rerun()

def render_admin_panel():
    if not os.path.exists(LOG_FILE):
        return
    with open(LOG_FILE, mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    total = len(rows)
    answered = sum(1 for r in rows if r.get("Status") == "ANSWERED")
    fallbacks = [r for r in rows if r.get("Status") == "FALLBACK_TO_SUPPORT"]
    unhelpful = [r for r in rows if r.get("Feedback") == "Not Helpful"]
    answer_rate = round((answered / total) * 100)

    with st.expander("📊 Admin Insights & Manual Gaps"):
        col1, col2 = st.columns(2)
        col1.metric("Questions", total)
        col2.metric("Answered", f"{answer_rate}%")

        if unhelpful:
            st.caption("**Flagged 'Not Helpful' by Parents:**")
            for item in reversed(unhelpful[-5:]):
                st.markdown(f"- 👎 *[{item.get('Model', 'N/A')}]* {item.get('Question', '')}")

        if fallbacks:
            st.caption("**Recent Unanswered Questions:**")
            for item in reversed(fallbacks[-5:]):
                st.markdown(f"- *[{item.get('Model', 'N/A')}]* {item.get('Question', '')}")
        elif not unhelpful:
            st.caption("No unanswered or unhelpful questions logged yet.")

# --- UI Layout ---
pages = load_pages()
model_groups = get_model_groups(pages)

with st.sidebar:
    st.header("Wheelchair Model")
    selected_model = st.selectbox("Choose your chair:", list(model_groups.keys()))
    if selected_model in QUICK_SPECS:
        with st.expander(f"📋 {selected_model} Quick Specs", expanded=True):
            for spec_label, spec_val in QUICK_SPECS[selected_model].items():
                st.markdown(f"**{spec_label}:** {spec_val}")
    st.caption(f"Multilingual AI search + memory active across {len(pages)} pages.")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.get("messages"):
        summary_text = build_care_summary(st.session_state.messages, selected_model)
        safe_model = selected_model.replace(" ", "_").replace("(", "").replace(")", "")
        st.download_button(
            label="📄 Download Care Summary",
            data=summary_text.encode("utf-8"),
            file_name=f"Leggero_{safe_model}_Care_Summary.txt",
            mime="text/plain",
            use_container_width=True
        )
    st.divider()
    with st.expander("📸 Photo Troubleshooting"):
        st.caption("Upload a photo of a part on your chair to find its manual instructions.")
        photo_file = st.file_uploader("Choose a photo (JPG/PNG)", type=["jpg", "jpeg", "png"], key="chair_photo")
        if photo_file:
            st.image(photo_file, caption="Attached photo ready", use_container_width=True)
    st.divider()
    st.info(f"**Need live help?**\nCall Support: **{SUPPORT_PHONE}**")

    staff_pw = os.getenv("STAFF_PASSWORD", "leggero2026")
    if "staff_authenticated" not in st.session_state:
        st.session_state.staff_authenticated = False

    is_admin_url = st.query_params.get("admin") == "true"
    if not st.session_state.staff_authenticated:
        if is_admin_url:
            with st.expander("🔒 Leggero Staff Login", expanded=True):
                entered_pw = st.text_input("Staff Password", type="password", key="staff_pw_input")
                if st.button("Unlock Staff Tools", use_container_width=True):
                    if entered_pw == staff_pw:
                        st.session_state.staff_authenticated = True
                        st.rerun()
                    else:
                        st.error("Incorrect password.")
    else:
        st.success("Staff Mode Unlocked")
        with st.expander("➕ Add / Update PDF Manual"):
            uploaded_pdf = st.file_uploader("Upload a public PDF manual", type=["pdf"])
            if uploaded_pdf and st.button("Index PDF Now", use_container_width=True):
                with st.spinner(f"Extracting and embedding {uploaded_pdf.name}..."):
                    added_count = ingest_uploaded_pdf(uploaded_pdf, pages)
                    if added_count > 0:
                        st.success(f"Added {added_count} pages from {uploaded_pdf.name}!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("Could not extract readable text from that PDF.")

        if os.path.exists(TICKET_FILE):
            with open(TICKET_FILE, mode="r", encoding="utf-8") as tf:
                tickets = list(csv.DictReader(tf))
            if tickets:
                with st.expander(f"📞 Callback Requests ({len(tickets)})", expanded=True):
                    for t in reversed(tickets[-5:]):
                        st.markdown(f"**{t['Parent_Name']}** ({t['Contact']}) — *{t['Model']}*\n> {t['Original_Question']}")
            with open(TICKET_FILE, "rb") as tf:
                st.download_button(
                    label="📞 Download Callback Tickets (CSV)",
                    data=tf,
                    file_name="leggero_support_tickets.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "rb") as f:
                st.download_button(
                    label="📊 Download Question Logs (CSV)",
                    data=f,
                    file_name="leggero_care_bot_logs.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        render_admin_panel()
        if st.button("Lock Staff Mode", use_container_width=True):
            st.session_state.staff_authenticated = False
            st.rerun()

st.markdown("""
<div style="background: linear-gradient(90deg, #161B22 0%, #1F242D 100%); padding: 18px 22px; border-radius: 10px; border-left: 5px solid #E1251B; margin-bottom: 14px;">
    <h2 style="margin: 0; color: #FFFFFF; font-size: 1.5rem;">LEGGERO <span style="color: #E1251B;">|</span> Parent Care & Maintenance Assistant</h2>
    <p style="margin: 4px 0 0 0; color: #9BA3AF; font-size: 0.9rem;">24/7 Official Manual Lookup • Grounded Answers with Page Citations</p>
</div>
""", unsafe_allow_html=True)
st.caption(f"Active Chair Model: **{selected_model}**")

if "messages" not in st.session_state:
    st.session_state.messages = []

tab_chat, tab_checklist = st.tabs(["💬 Ask Assistant", "✅ Routine Safety Checklist"])

with tab_checklist:
    render_safety_checklist(selected_model)

with tab_chat:
    selected_quick_q = st.session_state.pop("checklist_auto_question", None)
    if not st.session_state.messages and not selected_quick_q:
        st.markdown("**Quick Questions — Click one to test:**")
        cols = st.columns(2)
        for idx, q_text in enumerate(STARTER_QUESTIONS):
            if cols[idx % 2].button(q_text, use_container_width=True):
                selected_quick_q = q_text

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_bot_message_with_audio(msg["content"], msg.get("log_id", f"hist_{idx}"))
            else:
                st.markdown(msg["content"])
                if msg.get("sources"):
                    render_sources(msg["sources"])
                render_feedback_buttons(msg)
                render_callback_form(msg, selected_model)
                if idx == len(st.session_state.messages) - 1 and msg.get("followups"):
                    st.caption("Suggested follow-ups:")
                    f_cols = st.columns(len(msg["followups"]))
                    for f_idx, f_text in enumerate(msg["followups"]):
                        if f_cols[f_idx].button(f"💡 {f_text}", key=f"fu_{msg['log_id']}_{f_idx}", use_container_width=True):
                            selected_quick_q = f_text

typed_prompt = st.chat_input(f"Ask a maintenance or care question about the {selected_model}...")
prompt = selected_quick_q or typed_prompt

if prompt:
    prior_history = list(st.session_state.messages)
    active_photo = None
    if "chair_photo" in st.session_state and st.session_state.chair_photo is not None:
        pf = st.session_state.chair_photo
        active_photo = (pf.getvalue(), pf.type)

    display_prompt = f"📸 *[Photo attached]* {prompt}" if active_photo else prompt
    st.session_state.messages.append({"role": "user", "content": display_prompt})

    with tab_chat:
        with st.chat_message("user"):
            if active_photo:
                st.image(active_photo[0], width=220)
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing photo & searching manual..." if active_photo else "Searching manual..."):
                reply, matched_sources, followups = ask_bot(prompt, pages, selected_model, model_groups[selected_model], prior_history, image_data=active_photo)
                log_id = str(uuid.uuid4())[:8]
                log_interaction(log_id, selected_model, prompt, reply, matched_sources)
                render_bot_message_with_audio(reply, log_id)
                render_sources(matched_sources)
                new_msg = {
                    "role": "assistant",
                    "content": reply,
                    "sources": matched_sources,
                    "followups": followups,
                    "log_id": log_id,
                    "feedback": None,
                    "user_question": prompt,
                }
                render_feedback_buttons(new_msg)
                render_callback_form(new_msg, selected_model)
    st.session_state.messages.append(new_msg)
    st.rerun()





