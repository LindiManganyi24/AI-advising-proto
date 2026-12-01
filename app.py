
import csv
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.document_reader import load_handbooks
from src.search_engine import HandbookSearch
from src.answer_generator import AnswerGenerator


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Academic Advisor",
    page_icon="🎓",
    layout="wide"
)


# --------------------------------------------------
# LOAD SEARCH ENGINE AND AI MODEL
# --------------------------------------------------

@st.cache_resource
def load_search_engine():

    documents = load_handbooks()

    return HandbookSearch(documents)


@st.cache_resource
def load_answer_generator():

    return AnswerGenerator()


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🎓 AI Academic Advisor")

st.markdown("### Constructor University")

st.write(
    "Your digital guide to academic programmes, "
    "module requirements and university support services."
)

st.divider()


# --------------------------------------------------
# INITIALISE CHATBOT
# --------------------------------------------------

try:

    with st.spinner("Loading university information..."):

        search_engine = load_search_engine()
        answer_generator = load_answer_generator()

except Exception as e:

    st.error(f"Could not initialise the chatbot: {e}")

    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Advisor Settings")

st.sidebar.success("Knowledge base connected")

all_files = sorted({
    d["source"]
    for d in search_engine.documents
})

st.sidebar.metric(
    "University sources",
    len(all_files)
)

st.sidebar.metric(
    "Pages and website chunks",
    len(search_engine.documents)
)

st.sidebar.divider()

with st.sidebar.expander("Document selection"):

    allowed = st.multiselect(
        "Documents to use",
        all_files,
        default=all_files
    )

    st.caption(
        "For evaluation purposes, you can select "
        "which documents the assistant may use."
    )

st.sidebar.divider()

evaluation_mode = st.sidebar.checkbox(
    "Enable evaluation logging",
    value=False
)

st.sidebar.caption(
    "Enable only when testing with non-sensitive "
    "sample questions. Questions and answers will "
    "be saved locally."
)

if st.sidebar.button("Refresh knowledge base"):

    st.cache_resource.clear()

    st.rerun()

st.sidebar.divider()

st.sidebar.caption(
    "AI Academic Advising Prototype"
)

st.sidebar.caption(
    "Powered by TF-IDF retrieval and Gemini AI"
)


# --------------------------------------------------
# EVALUATION LOGGING
# --------------------------------------------------

LOG_FILE = (
    Path(__file__).resolve().parent
    / "logs"
    / "test_log_v2.csv"
)


def log_interaction(row):
    """Save evaluation questions and responses locally."""

    LOG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    is_new = (
        not LOG_FILE.exists()
        or LOG_FILE.stat().st_size == 0
    )

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(row.keys())
        )

        if is_new:
            writer.writeheader()

        writer.writerow(row)


# --------------------------------------------------
# STUDENT INFORMATION
# --------------------------------------------------

st.subheader("Student information")

student_type = st.radio(
    "Are you a current or prospective student?",
    options=["current", "prospective"],
    format_func=lambda value: (
        "Current student"
        if value == "current"
        else "Prospective student"
    ),
    horizontal=True
)

programme_names = {
    "DSSB": "Data Science for Society and Business (DSSB)",
    "DE": "Data Engineering (DE)"
}

programme = None
cohort = None


# --------------------------------------------------
# CURRENT STUDENT MODE
# --------------------------------------------------

if student_type == "current":

    col1, col2 = st.columns(2)

    with col1:

        programme = st.selectbox(
            "Which programme are you studying?",
            options=["DSSB", "DE"],
            format_func=lambda value: programme_names[value]
        )

    with col2:

        cohort = st.selectbox(
            "When did you start your programme?",
            options=["2025", "2026"],
            format_func=lambda year: f"Fall {year}"
        )

    st.info(
        f"Academic advising for "
        f"{programme_names[programme]} "
        f"| Fall {cohort} cohort"
    )

    placeholder = (
        "Example: What are my mandatory modules, "
        "or which electives suit my career goals?"
    )

    with st.expander("Example academic questions"):

        st.markdown(
            """
            - How many ECTS credits do I need to graduate?
            - What are my mandatory modules?
            - Which elective modules can I take?
            - What are the prerequisites for Machine Learning?
            - What are the requirements for my internship?
            - How is my master's thesis assessed?
            - Can I get an extension on my tuition payment?
            """
        )


# --------------------------------------------------
# PROSPECTIVE STUDENT MODE
# --------------------------------------------------

else:

    st.info(
        "Explore master's programmes, admissions "
        "information and study opportunities."
    )

    placeholder = (
        "Example: Which degree programme would you "
        "recommend for someone with a psychology "
        "background interested in data science?"
    )

    with st.expander("Example prospective student questions"):

        st.markdown(
            """
            - What is the difference between DSSB and Data Engineering?
            - Which programme is more focused on programming?
            - Which degree suits someone with a psychology background?
            - What are the admission requirements?
            - What financial support options are available?
            - Which programme aligns with my career goals?
            """
        )


# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

st.divider()

st.subheader("Ask your question")

question = st.text_area(
    "What would you like to know?",
    placeholder=placeholder,
    height=120
)

st.caption(
    "Please do not enter student identification numbers, "
    "grades, medical information, banking details or "
    "other confidential personal information. "
    "Your question and retrieved university information "
    "are processed using the Gemini API."
)


# --------------------------------------------------
# SEARCH AND GENERATE ANSWER
# --------------------------------------------------

if st.button(
    "Ask AI Advisor",
    type="primary"
):

    if not question.strip():

        st.warning("Please enter a question first.")

    elif not allowed:

        st.warning(
            "Please select at least one document "
            "in the sidebar."
        )

    else:

        with st.spinner(
            "Searching university information "
            "and preparing your answer..."
        ):

            try:

                start_time = time.perf_counter()

                # Retrieve relevant university sources.

                results = search_engine.search(
                    question=question,
                    cohort=cohort,
                    programme=programme,
                    student_type=student_type,
                    top_k=10,
                    allowed_sources=allowed
                )

                # Generate an answer or referral.
                # The generator also handles empty results.

                reply = answer_generator.generate_answer(
                    question=question,
                    results=results,
                    programme=programme,
                    cohort=cohort,
                    student_type=student_type
                )

                response_time = round(
                    time.perf_counter() - start_time,
                    2
                )


                # ----------------------------------
                # DISPLAY ANSWER
                # ----------------------------------

                st.divider()

                st.subheader("Your answer")

                if reply["decision"] == "ANSWER":

                    st.success(
                        "Answer generated from university sources"
                    )

                else:

                    st.warning(
                        "Human advisor assistance recommended"
                    )

                st.markdown(reply["answer"])


                # ----------------------------------
                # DISPLAY CITATIONS
                # ----------------------------------

                st.markdown("### Sources cited")

                if reply["sources"] != "NONE":

                    st.markdown(reply["sources"])

                else:

                    st.caption(
                        "No sufficient source citations available."
                    )


                # ----------------------------------
                # DISPLAY ADVISOR SUMMARY
                # ----------------------------------

                if reply["decision"] == "REFER":

                    st.markdown(
                        "### Human advisor assistance"
                    )

                    st.write(
                        "Please contact the appropriate "
                        "university advisor or support office "
                        "for further assistance."
                    )

                    if reply["advisor_summary"] != "NONE":

                        st.caption(
                            "You may copy this summary "
                            "when contacting an advisor."
                        )

                        st.code(
                            reply["advisor_summary"],
                            language=None
                        )

                    st.caption(
                        "This prototype does not automatically "
                        "send your question to a university advisor."
                    )


                # ----------------------------------
                # RESPONSE INFORMATION
                # ----------------------------------

                st.divider()

                metric1, metric2 = st.columns(2)

                with metric1:

                    st.metric(
                        "Response time",
                        f"{response_time} seconds"
                    )

                with metric2:

                    st.metric(
                        "Retrieved text units",
                        len(results)
                    )


                # ----------------------------------
                # RETRIEVED SOURCE TRANSPARENCY
                # ----------------------------------

                with st.expander("View retrieved sources"):

                    if not results:

                        st.write(
                            "No sufficiently relevant "
                            "information was retrieved."
                        )

                    for result in results:

                        location_type = result.get(
                            "location_type",
                            "PDF page"
                        )

                        st.markdown(
                            f"**{result['source']}** "
                            f"| {location_type} "
                            f"{result['page']}"
                        )

                        st.caption(
                            f"Retrieval relevance: "
                            f"{result['similarity']}"
                        )

                        st.caption(
                            f"Source category: "
                            f"{result.get('source_type', 'GENERAL')}"
                        )

                        st.text(result["text"])

                        st.divider()


                # ----------------------------------
                # EVALUATION LOGGING
                # ----------------------------------

                if evaluation_mode:

                    try:

                        log_interaction({

                            "time": datetime.now().isoformat(
                                timespec="seconds"
                            ),

                            "student_type": student_type,

                            "programme": (
                                programme or "Not applicable"
                            ),

                            "cohort": (
                                cohort or "Not applicable"
                            ),

                            "question_type": (
                                results[0].get(
                                    "question_type",
                                    "UNKNOWN"
                                )
                                if results
                                else "UNKNOWN"
                            ),

                            "documents": " | ".join(allowed),

                            "question": question,

                            "decision": reply["decision"],

                            "answer": reply["answer"],

                            "sources_cited": reply["sources"],

                            "advisor_summary": reply[
                                "advisor_summary"
                            ],

                            "pages_retrieved": " | ".join(
                                f"{r['source']} "
                                f"{r.get('location_type', 'PDF page')} "
                                f"{r['page']}"
                                for r in results
                            ),

                            "retrieved_count": len(results),

                            "response_time_seconds": response_time

                        })

                        st.caption(
                            "Evaluation interaction saved locally."
                        )

                    except Exception:

                        st.warning(
                            "The answer was generated, but "
                            "the evaluation log could not be saved."
                        )


            except Exception as e:

                st.error(
                    f"Something went wrong while "
                    f"generating your answer: {e}"
                )

                st.info(
                    "Please try again. If the problem "
                    "continues, contact the appropriate "
                    "university support office."
                )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI Academic Advisor | Constructor University "
    "| Student Support Prototype"
)

st.caption(
    "This prototype provides informational guidance "
    "based on available university documents. "
    "AI-generated responses may contain errors and "
    "do not replace official university decisions "
    "or professional academic advising."
)
