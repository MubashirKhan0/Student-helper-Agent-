import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field


st.set_page_config(
    page_title="Student Helper AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
<style>
:root { --red:#ef2634; --red-dark:#b70f1b; --black:#090a0d; --panel:#111318; --panel-2:#181a20; --line:#292c34; --white:#fff; --muted:#b8bbc5; }
html, body, [data-testid="stAppViewContainer"], .stApp { background:var(--black)!important; color:var(--white)!important; font-family:Inter,"Segoe UI",Arial,sans-serif; }
.block-container { max-width:1120px; padding-top:1.2rem; padding-bottom:3.5rem; }
#MainMenu, header, footer { visibility:hidden; }
.brand { text-align:center; font-size:clamp(34px,5vw,58px); line-height:1; font-weight:950; letter-spacing:-2px; margin:10px 0 6px; color:var(--white); }
.brand span { color:var(--red); }
.accent { width:72px; height:4px; background:var(--red); border-radius:99px; margin:12px auto 8px; box-shadow:0 0 18px rgba(239,38,52,.65); }
.subtitle { text-align:center; color:var(--muted); margin-bottom:18px; }
.section-title { font-size:25px; font-weight:850; margin:20px 0 4px; color:var(--white); }
.section-subtitle { color:var(--muted); margin-bottom:16px; }
[data-testid="stRadio"] { background:var(--panel)!important; border:1px solid var(--line); border-radius:14px; padding:7px 12px; width:fit-content; margin:0 auto 8px; }
[data-testid="stRadio"] label, [data-testid="stRadio"] label span { color:var(--white)!important; }
.stButton>button, [data-testid="stFormSubmitButton"] button { background:var(--red)!important; color:var(--white)!important; border:1px solid var(--red)!important; border-radius:10px!important; font-weight:800!important; min-height:46px; }
.stButton>button:hover, [data-testid="stFormSubmitButton"] button:hover { background:var(--red-dark)!important; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"]>div { background:var(--panel-2)!important; color:var(--white)!important; border-color:var(--line)!important; }
label, [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"], .stMarkdown, .stMarkdown p, .stMarkdown li,
[data-testid="stMarkdownContainer"] { color:var(--white)!important; }
[data-testid="stChatMessage"] { background:var(--panel)!important; border:1px solid var(--line); border-radius:14px; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * { color:var(--white)!important; }
[data-testid="stChatInput"] textarea { background:var(--panel-2)!important; color:var(--white)!important; border-color:var(--line)!important; }
div[data-testid="stExpander"] { background:var(--panel); border:1px solid var(--line); border-radius:12px; margin-bottom:8px; }
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p { color:var(--white)!important; }
.metric-card { background:var(--panel); border:1px solid var(--line); border-top:3px solid var(--red); border-radius:14px; padding:18px; min-height:112px; }
.metric-label { color:var(--red); font-size:11px; font-weight:850; letter-spacing:1.2px; margin-bottom:8px; }
.metric-value { color:var(--white); font-size:28px; font-weight:850; overflow-wrap:anywhere; }
.feature-card { background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:22px; min-height:175px; }
.feature-card h3 { color:var(--white); margin:10px 0 8px; }
.feature-card p { color:var(--muted); }
.feature-icon { color:var(--red); font-size:30px; }
.stAlert { background:var(--panel)!important; color:var(--white)!important; border:1px solid var(--line); }
hr { border-color:var(--line); }
</style>
""",
    unsafe_allow_html=True,
)


class StudyTopic(BaseModel):
    title: str = Field(description="Name of the study topic")
    concepts: list[str] = Field(description="Important concepts to learn")
    practical_task: str = Field(description="A practical exercise for this topic")
    hours: float = Field(description="Hours required for this topic")


class DailySession(BaseModel):
    day: int = Field(description="Study day number")
    topic: str = Field(description="Topic to study")
    activities: list[str] = Field(description="Activities for this study session")
    hours: float = Field(description="Hours for this session")


class StudyPlan(BaseModel):
    subject: str
    goal: str
    learner_level: str
    duration_days: int
    topics: list[StudyTopic]
    daily_schedule: list[DailySession]
    total_hours: float
    assumptions: list[str]
    tip: str


SCHEDULE = {"python": "Monday & Wednesday, 7-9 PM", "langchain": "Saturday, 3-6 PM"}
GLOSSARY = {
    "agent": "An LLM that uses tools in a loop",
    "tool": "A function the model can call",
    "llm": "A Large Language Model",
    "langchain": "A framework for building LLM applications",
}


@tool
def course_schedule(course: str) -> str:
    """Get the class timing for a course, e.g. python."""
    return SCHEDULE.get(course.lower(), "Course not found")


@tool
def define_term(term: str) -> str:
    """Explain an AI term in one simple line."""
    return GLOSSARY.get(term.lower(), "Term not found in glossary")


@tool
def study_hours(topics: int, hours_per_topic: float) -> str:
    """Calculate total study hours for a number of topics."""
    total = topics * hours_per_topic
    return f"You need {total:g} hours to complete {topics} topics."


def message_text(message) -> str:
    text = getattr(message, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content or "")


@st.cache_resource
def initialize_ai():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["GOOGLE_API_KEY"]
        except Exception:
            api_key = None
    if not api_key:
        raise RuntimeError("Google API key nahi mila. .env ya Streamlit secrets mein GOOGLE_API_KEY set karein.")

    model = ChatGoogleGenerativeAI(
        model=os.getenv("STUDENT_HELPER_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=api_key,
    )
    system_prompt = """You are a friendly Student Helper Agent.
Help students with course schedules, AI/programming definitions, study hour calculations, and general learning questions.
Use tools when relevant, never invent schedules, and explain concepts simply."""
    agent = create_agent(
        model=model,
        tools=[course_schedule, define_term, study_hours],
        system_prompt=system_prompt,
        checkpointer=InMemorySaver(),
    )
    return agent, model.with_structured_output(StudyPlan)


try:
    agent, structured_planner = initialize_ai()
    ai_ready = True
    ai_error = ""
except Exception as exc:
    ai_ready = False
    ai_error = str(exc)


if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "study_plan" not in st.session_state:
    st.session_state.study_plan = None


st.markdown('<div class="accent"></div><div class="brand">STUDENT AI <span>LEARNER</span></div><div class="subtitle">Your Personal AI Learning Assistant</div>', unsafe_allow_html=True)

page = st.radio("SELECT YOUR ASSISTANT", ["DASHBOARD", "AI AGENT", "STUDY PLAN GENERATOR"], horizontal=True)
st.divider()


if page == "DASHBOARD":
    st.markdown('<div class="section-title">Your Learning Workspace</div><div class="section-subtitle">Choose a tool to start learning smarter.</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cards = [
        (c1, "🤖", "AI Agent Chat", "Ask questions and get instant, beginner-friendly answers."),
        (c2, "📅", "Smart Study Planner", "Generate topics, practical tasks, and a daily roadmap."),
        (c3, "🧠", "Learning Assistant", "Explore programming and AI concepts."),
    ]
    for column, icon, title, description in cards:
        with column:
            st.markdown(f'<div class="feature-card"><div class="feature-icon">{icon}</div><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)


elif page == "AI AGENT":
    st.markdown('<div class="section-title">AI Agent Chat</div><div class="section-subtitle">Your personal assistant for learning, programming and AI.</div>', unsafe_allow_html=True)
    if not ai_ready:
        st.error(f"AI initialize nahi hua: {ai_error}")
    else:
        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        user_input = st.chat_input("Ask me anything about your studies...")
        if user_input:
            st.session_state.chat_messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = agent.invoke(
                            {"messages": [{"role": "user", "content": user_input}]},
                            config={"configurable": {"thread_id": st.session_state.thread_id}},
                        )
                        answer = message_text(response["messages"][-1]) or "I couldn't generate a text response. Please try again."
                        st.markdown(answer)
                        st.session_state.chat_messages.append({"role": "assistant", "content": answer})
                    except Exception as exc:
                        st.error(f"Something went wrong: {exc}")
        if st.button("Clear Chat"):
            st.session_state.chat_messages = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()


elif page == "STUDY PLAN GENERATOR":
    st.markdown('<div class="section-title">Smart Study Planner</div><div class="section-subtitle">Tell us your learning goal and create a personalized roadmap.</div>', unsafe_allow_html=True)
    if not ai_ready:
        st.error(f"AI initialize nahi hua: {ai_error}")
    else:
        with st.form("study_planner_form"):
            subject = st.text_input("What do you want to learn?", placeholder="Example: LangChain, Python, LangGraph")
            goal = st.text_area("What is your learning goal?", placeholder="Example: I want to build AI agents using Python.")
            c1, c2 = st.columns(2)
            with c1:
                level = st.selectbox("Your current level", ["Beginner", "Intermediate", "Advanced"])
                daily_hours = st.number_input("Study hours per day", 0.5, 12.0, 2.0, 0.5)
            with c2:
                duration = st.number_input("Duration (days)", 1, 180, 14)
                requirements = st.text_area("Additional requirements", placeholder="Example: Include practical coding exercises.")
            submitted = st.form_submit_button("Generate My Study Plan", use_container_width=True)

        if submitted:
            if not subject.strip() or not goal.strip():
                st.warning("Please enter your subject and learning goal.")
            else:
                available_hours = daily_hours * duration
                prompt = f"""Create a realistic study plan.
Subject: {subject}
Goal: {goal}
Learner level: {level}
Duration: {duration} days
Daily available study time: {daily_hours} hours
Total available study time: {available_hours} hours
Additional requirements: {requirements}
Include concepts and a practical task for every topic. Create sessions for all {duration} days without exceeding {daily_hours} hours per day.
The total_hours field must equal topic hours and daily session hours must add up to total_hours."""
                with st.spinner("Creating your personalized study plan..."):
                    try:
                        result = structured_planner.invoke(prompt)
                        if isinstance(result, dict):
                            result = StudyPlan.model_validate(result)
                        st.session_state.study_plan = result
                    except Exception as exc:
                        st.error(f"Could not generate study plan: {exc}")

        if st.session_state.study_plan:
            plan = st.session_state.study_plan
            st.markdown("---")
            st.markdown("## Your Personalized Study Plan")
            a, b, c = st.columns(3)
            for column, label, value in (
                (a, "SUBJECT", plan.subject),
                (b, "DURATION", f"{plan.duration_days} Days"),
                (c, "TOTAL HOURS", f"{plan.total_hours:g} Hrs"),
            ):
                with column:
                    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
            st.markdown("### Learning Goal")
            st.write(plan.goal)
            st.markdown("### Topics to Learn")
            for index, topic in enumerate(plan.topics, 1):
                with st.expander(f"{index}. {topic.title} — {topic.hours} hours"):
                    st.markdown("**Important Concepts**")
                    for concept in topic.concepts:
                        st.write(f"• {concept}")
                    st.markdown("**Practical Task**")
                    st.write(topic.practical_task)
            st.markdown("### Daily Study Schedule")
            for session in plan.daily_schedule:
                with st.expander(f"Day {session.day} — {session.topic} ({session.hours} hours)"):
                    for activity in session.activities:
                        st.write(f"• {activity}")
            st.markdown("### Your Learning Tip")
            st.info(plan.tip)
            if plan.assumptions:
                st.markdown("### Assumptions")
                for assumption in plan.assumptions:
                    st.write(f"• {assumption}")
