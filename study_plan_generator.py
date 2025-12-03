import streamlit as st
from langchain_openai import ChatOpenAI
import httpx
from datetime import date
from typing import List, Tuple
import json
import PyPDF2
import docx

# ----------------------------
# Streamlit Page Configuration
# ----------------------------
st.set_page_config(page_title="ChatBot | Study Plan Generator", page_icon="💬")
st.title("💬 Study Plan Generator Chatbot")
st.caption("Powered by GPT-4o (via LangChain & TCS GenAI Lab)")

# ----------------------------
# Sidebar Inputs
# ----------------------------
sidebar = st.sidebar
sidebar.header("Personalized Study Plan")

goal = sidebar.text_input("Goal or Exam (e.g., 'Crack Data Structures exam', 'Learn Python')", "")
subjects_text = sidebar.text_area(
    "Subjects/Topics (one per line; optionally add weight like 'Math:2')",
    "",
    height=120,
)
start_dt = sidebar.date_input("Start date", value=date.today())
target_dt = sidebar.date_input("Target date", value=date.today())
study_days = sidebar.multiselect(
    "Preferred study days",
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    default=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"],
)
weekly_hours = sidebar.number_input(
    "Weekly available study hours",
    min_value=1,
    max_value=168,
    value=10,
    step=1,
)
plan_type = sidebar.selectbox(
    "Choose your plan type",
    ["Overall Plan", "Day-wise Plan", "Topic-wise Plan", "Custom/Mixed Plan"],
    index=0,
)

# ----------------------------
# Grounding Data Uploads
# ----------------------------
sidebar.subheader("Grounding Data Uploads")
st.caption("Upload your syllabus and resources (JSON, TXT, PDF, or DOCX).")
syllabus_file = sidebar.file_uploader("📘 Subject Syllabus (Required)", type=["json", "txt", "pdf", "docx"])
resources_file = sidebar.file_uploader("📚 Study Resources Metadata (Required)", type=["json", "txt", "pdf", "docx"])

def safe_decode(text: str) -> str:
    return text.encode("utf-8", "ignore").decode("utf-8", "ignore")

def read_uploaded_file(uploaded_file):
    if uploaded_file is None:
        return None
    file_type = uploaded_file.name.split(".")[-1].lower()
    try:
        if file_type == "json":
            return json.load(uploaded_file)
        elif file_type == "txt":
            return safe_decode(uploaded_file.read().decode("utf-8", errors="ignore"))
        elif file_type == "pdf":
            reader = PyPDF2.PdfReader(uploaded_file)
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            return safe_decode(text)
        elif file_type == "docx":
            doc = docx.Document(uploaded_file)
            text = "\n".join([p.text for p in doc.paragraphs])
            return safe_decode(text)
    except Exception as e:
        st.warning(f"Could not read {uploaded_file.name}: {e}")
        return None

syllabus_data = read_uploaded_file(syllabus_file)
resources_data = read_uploaded_file(resources_file)

generate_btn = sidebar.button("Generate Study Plan")

# ----------------------------
# Helper Functions
# ----------------------------
def _parse_subjects(raw: str) -> List[Tuple[str, float]]:
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    items: List[Tuple[str, float]] = []
    for l in lines:
        if ":" in l:
            name, w = l.split(":", 1)
            try:
                weight = float(w.strip())
            except ValueError:
                weight = 1.0
            items.append((name.strip(), max(weight, 0.1)))
        else:
            items.append((l, 1.0))
    return items

# ✅ Calculate study hours for each subject based on weight
def calculate_subject_hours(subjects: List[Tuple[str, float]], total_hours: float):
    if not subjects:
        return []
    total_weight = sum(w for _, w in subjects)
    allocation = [(name, round((w / total_weight) * total_hours, 2)) for name, w in subjects]
    return allocation

# ----------------------------
# Initialize LLM
# ----------------------------
client = httpx.Client(verify=False)
llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-gpt-35-turbo",
    api_key="sk-jwNiEzcdTDDjVXtA7YkEfw",
    http_client=client
)

# ----------------------------
# Generate Study Plan
# ----------------------------
if generate_btn:
    if not syllabus_file or not resources_file:
        st.error("⚠️ Please upload both **Subject Syllabus** and **Study Resources Metadata** before generating the plan.")
    elif not goal.strip():
        st.warning("⚠️ Please enter your goal before generating a study plan.")
    else:
        subjects = _parse_subjects(subjects_text)
        subject_hours = calculate_subject_hours(subjects, weekly_hours)
        subjects_with_hours_str = "\n".join(
            [f"- {n}: {h} hrs/week (weight {w})" for (n, w), (_, h) in zip(subjects, subject_hours)]
        ) if subjects else "- (not provided)"
        study_days_str = ", ".join(study_days) if study_days else "(not provided)"
        syllabus_str = json.dumps(syllabus_data, indent=2, ensure_ascii=False) if isinstance(syllabus_data, dict) else str(syllabus_data)
        resources_str = json.dumps(resources_data, indent=2, ensure_ascii=False) if isinstance(resources_data, dict) else str(resources_data)

        duration_days = (target_dt - start_dt).days

        # --- Handle Invalid Dates ---
        if duration_days < 0:
            st.error("⚠️ Target date cannot be earlier than start date.")
        elif duration_days == 0:
            st.info("📅 You selected the same start and end date — generating a **one-day intensive plan**.")
            plan_prompt = f"""
You are an expert academic coach. Generate a **strictly one-day, subject-wise and topic-wise hourly study plan**.

Inputs:
- Goal: {goal}
- Date: {start_dt}
- Total available study hours: {weekly_hours}
- Preferred study days: {study_days_str}
- Subjects with weights and allocated hours:
{subjects_with_hours_str}

Grounding Data (MANDATORY):
- Syllabus: {syllabus_str}
- Resources: {resources_str}

⚠️ Strict Rules:
1. Use ONLY the uploaded syllabus and resources — no external data.
2. Extract **topics from the syllabus** under each subject and include them in a "📘 Topic-wise Schedule" section.
3. Include a **Reference Links / Resource Mapping** section — use provided resources only.
4. Do NOT invent topics not present in these documents.
5. Create an hour-by-hour plan showing which **subject and topic** is studied in each time slot.
6. Mention how many hours are allocated per subject and per topic.
7. Include:
   - Executive Summary
   - Subject-wise Time Allocation Table
   - 📘 Topic-wise Schedule (from syllabus)
   - Hour-by-Hour Schedule (Morning, Afternoon, Evening, Night)
   - 🔗 Reference Links / Resource Mapping
   - Quick Revision Tips
8. Respond only with educational content in Markdown.
"""
        else:
            plan_prompt = f"""
You are an expert educational strategist. Generate a **{plan_type.lower()} study plan** ONLY using the provided syllabus and resources.

Inputs:
- Goal: {goal}
- Duration: {start_dt} to {target_dt}
- Weekly available hours: {weekly_hours}
- Preferred study days: {study_days_str}
- Subjects with weights and allocated hours:
{subjects_with_hours_str}

Grounding Data (MANDATORY):
- Syllabus: {syllabus_str}
- Resources: {resources_str}

⚠️ Strict Rules:
1. Use ONLY uploaded syllabus and resources — no outside material.
2. Extract **topics from the syllabus** under each subject and create a dedicated "📘 Topic-wise Schedule".
3. For each topic, suggest how many hours or sessions should be spent.
4. Provide a **subject-wise hourly schedule** within each day or week.
5. Mention total hours per subject and distribute them across available days.
6. Include:
   - Executive Summary
   - Subject-wise Time Allocation Table
   - 📘 Topic-wise Schedule (from syllabus)
   - Hour-by-Hour Study Schedule (mapped by subject & topic)
   - 🔗 Reference Links / Resource Mapping (with URLs or source names from uploaded resources)
   - Milestones & Revision Strategy
7. Keep total hours consistent with {weekly_hours} weekly hours.
8. Do not generate anything non-educational.
9. Output must be clean, formatted Markdown.
"""

        # 🧠 Generate the plan using LLM
        with st.spinner("Generating your full study plan..."):
            try:
                response = llm.invoke(plan_prompt)
                plan_output = safe_decode(response.content if hasattr(response, "content") else str(response))
            except Exception as e:
                plan_output = f"⚠️ Error generating plan: {e}"

        # ----------------------------
        # 🆕 Display Plan Output Sections
        # ----------------------------
        st.subheader("Your Full Personalized Study Plan")

        # Split and display in collapsible sections
        with st.expander("📄 View Full Study Plan", expanded=True):
            st.markdown(plan_output)

        # Optional direct download
        st.download_button("Download Plan (Markdown)", plan_output, file_name="study_plan.md")

# ----------------------------
# Chat Interaction
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask to refine your study plan or provide details...")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                assistant_instructions = (
                    "You are a study planning assistant restricted to the uploaded syllabus and resources. "
                    "Always generate or refine subject-wise, topic-wise, and hour-by-hour schedules. "
                    "Include a '📘 Topic-wise Schedule' and '🔗 Reference Links / Resource Mapping' section. "
                    "Clearly show which subjects and topics are studied in each time slot. "
                    "Do not create any content outside the uploaded syllabus or resources. "
                    "If the question is unrelated to education, respond with: "
                    "'⚠️ This query is not related to education or study planning and cannot be processed.'"
                )
                response = llm.invoke(f"{assistant_instructions}\n\nUser: {prompt}\nAssistant:")
                output = safe_decode(response.content if hasattr(response, "content") else str(response))
            except Exception as e:
                output = f"⚠️ Error: {e}"

        st.markdown(output)
    st.session_state.messages.append({"role": "assistant", "content": output})
