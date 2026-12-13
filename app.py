
import os
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Construction Guide",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.stButton>button {
    background-color: #1769aa;
    color: white;
    border-radius: 8px;
    font-weight: bold;
    width: 100%;
}
div[data-testid="stMetric"] {
    background-color: #eef5ff;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. GROQ API CONFIGURATION
# ==========================================

def get_api_key():
    """Get API key from Streamlit secrets or environment."""

    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


def get_groq_client():
    api_key = get_api_key()

    if not api_key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY "
            "to your .env file or Streamlit secrets."
        )

    return Groq(api_key=api_key)


MODEL_NAME = "llama-3.3-70b-versatile"


# ==========================================
# 3. AI RESPONSE FUNCTION
# ==========================================

def ask_groq(prompt, context="", temperature=0.5):
    """
    Send a prompt to Groq.
    Includes basic error handling and retry support.
    """

    client = get_groq_client()

    messages = [
        {
            "role": "system",
            "content": """
You are an expert construction educator, civil engineering
instructor, and practical construction guide.

Your responsibilities:
1. Explain construction concepts step by step.
2. Use simple and understandable language.
3. Include practical site examples.
4. Explain tools and materials.
5. Include relevant safety precautions.
6. Never invent engineering specifications.
7. Clearly identify information that needs verification
   against local building codes and professional advice.

Use clear headings, numbered steps, bullet points,
tables when useful, and practical examples.
"""
        }
    ]

    if context:
        messages.append({
            "role": "user",
            "content": f"Previous workflow context:\n{context}"
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    last_error = None

    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=temperature,
                max_tokens=6000
            )

            result = response.choices[0].message.content

            if not result or not result.strip():
                raise ValueError("The AI returned an empty response.")

            return result

        except Exception as error:
            last_error = error

    raise RuntimeError(
        f"Groq API failed after retry: {last_error}"
    )


# ==========================================
# 4. WORKFLOW STAGE 1: PLANNING
# ==========================================

def planning_stage(topic, level, language, duration, goals):

    prompt = f"""
Create a personalized construction learning plan.

USER INFORMATION:
Construction topic: {topic}
Experience level: {level}
Preferred language: {language}
Learning duration: {duration}
Learning goals: {goals}

TASK:
Prepare a detailed learning roadmap containing:

1. Learning objectives.
2. Required prior knowledge.
3. Topics in learning order.
4. Weekly or session-wise schedule.
5. Required construction tools and materials.
6. Practical site activities.
7. Safety learning objectives.
8. Expected learning outcomes.

Make the plan suitable for the user's experience level.

Clearly distinguish general educational guidance from
engineering decisions that require professional approval.
"""

    return ask_groq(prompt, temperature=0.4)


# ==========================================
# 5. WORKFLOW STAGE 2: CONTENT GENERATION
# ==========================================

def content_generation_stage(topic, level, language, plan):

    prompt = f"""
Generate a complete step-by-step construction study guide.

TOPIC: {topic}
LEVEL: {level}
LANGUAGE: {language}

LEARNING PLAN:
{plan}

REQUIREMENTS:

1. Introduction to the construction topic.
2. Important construction terminology.
3. Materials and their applications.
4. Tools and equipment.
5. Step-by-step construction process.
6. Practical site examples.
7. Common construction mistakes.
8. Quality control and inspection.
9. Health and safety precautions.
10. Summary of important concepts.

Explain every stage in detail.

Use simple language for beginners when appropriate.
Include examples relevant to real construction sites.

Do not provide unverified structural dimensions,
reinforcement designs, or load-bearing specifications.
Mention where a qualified engineer must be consulted.
"""

    return ask_groq(
        prompt,
        context=f"Personalized learning plan:\n{plan}",
        temperature=0.5
    )


# ==========================================
# 6. WORKFLOW STAGE 3: ASSESSMENT
# ==========================================

def assessment_stage(topic, plan, content):

    prompt = f"""
Create an assessment for a construction learning course.

TOPIC: {topic}

LEARNING PLAN:
{plan}

GENERATED STUDY CONTENT:
{content}

Create:

1. Ten multiple-choice questions.
2. Five short-answer questions.
3. Three practical construction site questions.
4. One real-world problem-solving exercise.
5. Complete answer key.
6. Explanation of correct answers.
7. A scoring rubric.

Questions must be based on the supplied learning content.

Make questions appropriate for the learner's level.
Include safety-related questions where relevant.
"""

    return ask_groq(
        prompt,
        context=f"Topic: {topic}\nLearning plan: {plan}\nStudy content: {content}",
        temperature=0.4
    )


# ==========================================
# 7. WORKFLOW STAGE 4: QUALITY REVIEW
# ==========================================

def review_stage(topic, plan, content, assessment):

    prompt = f"""
You are the quality assurance reviewer for a construction
education application.

Review the following generated study pack.

TOPIC: {topic}

PLANNING:
{plan}

CONTENT:
{content}

ASSESSMENT:
{assessment}

CHECK:

1. Does the content follow the learning plan?
2. Are explanations understandable?
3. Are important learning topics missing?
4. Are there contradictions?
5. Are assessment questions relevant?
6. Are practical examples useful?
7. Are safety precautions adequate?
8. Are technical claims appropriately qualified?

OUTPUT:

A. Overall quality score out of 100.
B. Strengths of the study pack.
C. Identified weaknesses.
D. Missing information.
E. Recommended corrections.
F. Technical and safety concerns requiring verification.

Do not approve unsafe or unsupported engineering advice.
"""

    context = (
        f"PLAN:\n{plan}\n\n"
        f"CONTENT:\n{content}\n\n"
        f"ASSESSMENT:\n{assessment}"
    )

    return ask_groq(
        prompt,
        context=context,
        temperature=0.2
    )


# ==========================================
# 8. WORKFLOW STAGE 5: REFINEMENT
# ==========================================

def refinement_stage(topic, plan, content, assessment, review):

    prompt = f"""
Produce the final improved construction study pack.

TOPIC: {topic}

ORIGINAL LEARNING PLAN:
{plan}

ORIGINAL CONTENT:
{content}

ASSESSMENT:
{assessment}

QUALITY REVIEW:
{review}

YOUR TASK:

Use the quality review to improve the study material.

Produce a polished final study pack containing:

1. Course introduction.
2. Learning objectives.
3. Complete step-by-step lessons.
4. Construction materials and tools.
5. Practical site procedures.
6. Quality control checklist.
7. Health and safety checklist.
8. Common mistakes and solutions.
9. Assessment questions.
10. Answer key.
11. Practical exercises.
12. Final learning summary.

Correct identified weaknesses and missing topics.

Maintain consistency with the original learning plan.

Do not invent engineering specifications or present
general educational content as approved construction design.

Clearly identify any work requiring a qualified engineer
or verification against applicable local building codes.
"""

    context = (
        f"PLAN:\n{plan}\n\n"
        f"CONTENT:\n{content}\n\n"
        f"ASSESSMENT:\n{assessment}\n\n"
        f"REVIEW:\n{review}"
    )

    return ask_groq(
        prompt,
        context=context,
        temperature=0.3
    )


# ==========================================
# 9. SESSION STATE
# ==========================================

if "study_pack" not in st.session_state:
    st.session_state.study_pack = {}

if "workflow_error" not in st.session_state:
    st.session_state.workflow_error = None


# ==========================================
# 10. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🏗️ Construction AI")

    st.write("Your personal construction learning assistant.")

    st.divider()

    st.subheader("AI Workflow")

    stages = [
        "01. Planning",
        "02. Content Generation",
        "03. Assessment",
        "04. Quality Review",
        "05. Refinement"
    ]

    for stage in stages:
        st.write("🔹 " + stage)

    st.divider()

    st.info(
        "Powered by Groq API and Streamlit."
    )

    if st.button("🗑️ Clear Study Pack"):
        st.session_state.study_pack = {}
        st.session_state.workflow_error = None
        st.rerun()


# ==========================================
# 11. MAIN APPLICATION INTERFACE
# ==========================================

st.title("🏗️ AI Construction Guide & Learning Assistant")

st.markdown("""
Learn construction concepts through personalized,
step-by-step lessons, practical activities and AI-generated
assessments.
""")

st.divider()

left, right = st.columns([2, 1])

with left:

    st.subheader("Create Your Learning Program")

    topic = st.text_input(
        "Construction Topic",
        placeholder="e.g. Building Construction, Brick Masonry, Foundation"
    )

    level = st.selectbox(
        "Your Experience Level",
        [
            "Beginner",
            "Intermediate",
            "Advanced",
            "Professional"
        ]
    )

    language = st.selectbox(
        "Preferred Language",
        [
            "English",
            "Urdu",
            "Roman Urdu",
            "Arabic",
            "Hindi"
        ]
    )

    duration = st.selectbox(
        "Learning Duration",
        [
            "1 Week",
            "2 Weeks",
            "1 Month",
            "3 Months",
            "6 Months"
        ]
    )

    goals = st.text_area(
        "What do you want to learn?",
        placeholder=(
            "Example: I want to learn building construction "
            "from foundation to roof, including materials, "
            "tools and practical site procedures."
        ),
        height=120
    )

with right:

    st.subheader("Your Course")

    st.metric("AI Workflow Stages", "5")

    st.metric("Learning Approach", "Personalized")

    st.metric("AI Provider", "Groq")

    st.info(
        "The AI creates your study plan, lessons, "
        "assessment and improved final study pack."
    )


# ==========================================
# 12. RUN COMPLETE AI WORKFLOW
# ==========================================

st.divider()

if st.button("🚀 Generate My Construction Study Pack"):

    if not topic.strip():
        st.error("Please enter a construction topic.")

    elif not goals.strip():
        st.error("Please describe your learning goals.")

    elif not get_api_key():
        st.error(
            "Groq API key missing. Configure GROQ_API_KEY first."
        )

    else:

        st.session_state.study_pack = {}
        st.session_state.workflow_error = None

        progress = st.progress(0)
        status = st.empty()

        try:

            # STAGE 1: PLANNING
            status.info("Stage 1/5: Preparing learning plan...")

            plan = planning_stage(
                topic, level, language, duration, goals
            )

            st.session_state.study_pack["plan"] = plan
            progress.progress(20)

            # STAGE 2: CONTENT GENERATION
            status.info("Stage 2/5: Generating study content...")

            content = content_generation_stage(
                topic, level, language, plan
            )

            st.session_state.study_pack["content"] = content
            progress.progress(40)

            # STAGE 3: ASSESSMENT
            status.info("Stage 3/5: Creating assessment...")

            assessment = assessment_stage(
                topic, plan, content
            )

            st.session_state.study_pack["assessment"] = assessment
            progress.progress(60)

            # STAGE 4: QUALITY REVIEW
            status.info("Stage 4/5: Reviewing study pack...")

            review = review_stage(
                topic, plan, content, assessment
            )

            st.session_state.study_pack["review"] = review
            progress.progress(80)

            # STAGE 5: REFINEMENT
            status.info("Stage 5/5: Refining final study pack...")

            final_pack = refinement_stage(
                topic, plan, content, assessment, review
            )

            st.session_state.study_pack["final"] = final_pack
            progress.progress(100)

            status.success(
                "Your personalized construction study pack is ready!"
            )

            st.balloons()

        except Exception as error:

            st.session_state.workflow_error = str(error)

            status.error(
                "Workflow stopped because an error occurred."
            )

            st.error(f"Error details: {error}")

            st.warning(
                "Already completed stages have been preserved. "
                "Fix the problem and generate the study pack again."
            )


# ==========================================
# 13. DISPLAY GENERATED STUDY PACK
# ==========================================

if st.session_state.study_pack:

    data = st.session_state.study_pack

    st.divider()

    st.header("📚 Your AI-Generated Study Pack")

    tabs = st.tabs([
        "📋 Learning Plan",
        "📖 Study Content",
        "📝 Assessment",
        "🔍 Quality Review",
        "🎓 Final Study Pack"
    ])

    tab_data = [
        ("plan", "Learning Plan"),
        ("content", "Study Content"),
        ("assessment", "Assessment"),
        ("review", "Quality Review"),
        ("final", "Final Study Pack")
    ]

    for tab, (key, heading) in zip(tabs, tab_data):

        with tab:

            if key in data:

                st.subheader(heading)

                st.markdown(data[key])

                st.download_button(
                    label=f"⬇️ Download {heading}",
                    data=data[key],
                    file_name=f"{key}.md",
                    mime="text/markdown",
                    key=f"download_{key}"
                )

            else:

                st.info(
                    "This stage has not been completed yet."
                )

    # Download complete study pack
    if "final" in data:

        complete_pack = f"""
# AI CONSTRUCTION STUDY PACK

## TOPIC
{topic if 'topic' in locals() else 'Construction'}

# 1. LEARNING PLAN

{data.get('plan', '')}

# 2. STUDY CONTENT

{data.get('content', '')}

# 3. ASSESSMENT

{data.get('assessment', '')}

# 4. QUALITY REVIEW

{data.get('review', '')}

# 5. FINAL REFINED STUDY PACK

{data.get('final', '')}
"""

        st.divider()

        st.download_button(
            label="📥 Download Complete Study Pack",
            data=complete_pack,
            file_name="construction_study_pack.md",
            mime="text/markdown",
            type="primary"
        )


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI Construction Guide | Powered by Groq + Streamlit | "
    "Educational purposes only. Actual construction work "
    "must follow approved drawings, applicable building codes "
    "and qualified professional supervision."
)
