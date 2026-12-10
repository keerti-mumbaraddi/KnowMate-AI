
import os
import re
import json
import uuid
import sqlite3
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "knowmate_memory.db"

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
GENERATION_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

st.set_page_config(
    page_title="KnowMate AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 KnowMate AI")
st.caption("Your AI-powered study companion")


# =========================================================
# 2. GEMINI CLIENT
# =========================================================

@st.cache_resource
def get_gemini_client():
    if not API_KEY:
        return None

    return genai.Client(api_key=API_KEY)


client = get_gemini_client()


def ask_gemini(prompt):
    """Send a prompt to Gemini and return its text response."""

    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY was not found. Check your .env file."
        )

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    answer = getattr(response, "text", None)

    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()


# =========================================================
# 3. SQLITE DATABASE
# =========================================================

def get_db_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_db_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        """)

        existing = connection.execute(
            "SELECT id FROM sessions LIMIT 1"
        ).fetchone()

        if not existing:
            connection.execute(
                """
                INSERT INTO sessions (id, title, created_at)
                VALUES (?, ?, ?)
                """,
                (
                    "default",
                    "Previous Chat",
                    datetime.now().isoformat(timespec="seconds")
                )
            )


initialize_database()


# =========================================================
# 4. CHAT SESSION FUNCTIONS
# =========================================================

def create_session(title="New Chat"):
    session_id = str(uuid.uuid4())

    with get_db_connection() as connection:
        connection.execute(
            """
            INSERT INTO sessions (id, title, created_at)
            VALUES (?, ?, ?)
            """,
            (
                session_id,
                title,
                datetime.now().isoformat(timespec="seconds")
            )
        )

    return session_id


def get_all_sessions():
    with get_db_connection() as connection:
        return connection.execute(
            """
            SELECT
                sessions.id,
                sessions.title,
                sessions.created_at,
                COUNT(messages.id) AS message_count
            FROM sessions
            LEFT JOIN messages
                ON sessions.id = messages.session_id
            GROUP BY sessions.id
            ORDER BY sessions.created_at DESC
            """
        ).fetchall()


def get_session_messages(session_id):
    with get_db_connection() as connection:
        rows = connection.execute(
            """
            SELECT role, content
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,)
        ).fetchall()

    return [
        {"role": row["role"], "content": row["content"]}
        for row in rows
    ]


def save_message(session_id, role, content):
    with get_db_connection() as connection:
        connection.execute(
            """
            INSERT INTO messages
                (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                datetime.now().isoformat(timespec="seconds")
            )
        )


def update_session_title(session_id, title):
    with get_db_connection() as connection:
        connection.execute(
            """
            UPDATE sessions
            SET title = ?
            WHERE id = ?
            """,
            (title, session_id)
        )


def clear_session(session_id):
    with get_db_connection() as connection:
        connection.execute(
            "DELETE FROM messages WHERE session_id = ?",
            (session_id,)
        )

        connection.execute(
            "UPDATE sessions SET title = ? WHERE id = ?",
            ("New Chat", session_id)
        )


def delete_session(session_id):
    with get_db_connection() as connection:
        connection.execute(
            "DELETE FROM messages WHERE session_id = ?",
            (session_id,)
        )

        connection.execute(
            "DELETE FROM sessions WHERE id = ?",
            (session_id,)
        )


def get_cross_chat_memory(current_session_id, limit=20):
    """Get recent messages from other conversations."""

    with get_db_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                sessions.title,
                messages.role,
                messages.content
            FROM messages
            JOIN sessions
                ON messages.session_id = sessions.id
            WHERE messages.session_id != ?
            ORDER BY messages.id DESC
            LIMIT ?
            """,
            (current_session_id, limit)
        ).fetchall()

    rows = list(reversed(rows))

    if not rows:
        return "No previous conversations are available."

    memory_lines = []

    for row in rows:
        memory_lines.append(
            f"Conversation: {row['title']}\n"
            f"{row['role']}: {row['content']}"
        )

    return "\n\n".join(memory_lines)


# =========================================================
# 5. LOAD PDF AND TXT STUDY MATERIALS
# =========================================================

def load_documents():
    documents = []

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for file_path in DATA_DIR.iterdir():

        if not file_path.is_file():
            continue

        try:
            if file_path.suffix.lower() == ".txt":

                text = file_path.read_text(
                    encoding="utf-8",
                    errors="ignore"
                )

                if text.strip():
                    documents.append({
                        "source": file_path.name,
                        "text": text
                    })

            elif file_path.suffix.lower() == ".pdf":

                reader = PdfReader(str(file_path))
                pages = []

                for page in reader.pages:
                    page_text = page.extract_text() or ""

                    if page_text.strip():
                        pages.append(page_text)

                pdf_text = "\n".join(pages)

                if pdf_text.strip():
                    documents.append({
                        "source": file_path.name,
                        "text": pdf_text
                    })

        except Exception as error:
            st.warning(
                f"Could not read {file_path.name}: {error}"
            )

    return documents


# =========================================================
# 6. SPLIT DOCUMENTS INTO CHUNKS
# =========================================================

def split_into_chunks(documents, chunk_size=700, overlap=100):
    chunks = []

    for document in documents:
        text = document["text"]

        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "source": document["source"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


# =========================================================
# 7. PREPARE TF-IDF KNOWLEDGE BASE
# =========================================================

@st.cache_resource
def prepare_knowledge_base():
    documents = load_documents()
    chunks = split_into_chunks(documents)

    if not chunks:
        return chunks, None, None

    texts = [chunk["text"] for chunk in chunks]

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(texts)

        return chunks, vectorizer, matrix

    except ValueError:
        return chunks, None, None


chunks, vectorizer, knowledge_matrix = prepare_knowledge_base()


# =========================================================
# 8. RETRIEVE RELEVANT STUDY MATERIAL
# =========================================================

def retrieve_context(question, top_k=4):
    if not chunks or vectorizer is None:
        return [], []

    try:
        question_vector = vectorizer.transform([question])

        scores = cosine_similarity(
            question_vector,
            knowledge_matrix
        ).flatten()

        best_indices = scores.argsort()[::-1][:top_k]

        selected_chunks = []
        sources = []

        for index in best_indices:
            if scores[index] < 0.05:
                continue

            selected_chunks.append(chunks[index])

            source = chunks[index]["source"]

            if source not in sources:
                sources.append(source)

        return selected_chunks, sources

    except Exception:
        return [], []


# =========================================================
# 9. ANSWER STUDY QUESTIONS
# =========================================================

def ask_question(question, session_id):
    relevant_chunks, sources = retrieve_context(question)

    if relevant_chunks:
        study_context = "\n\n".join(
            [
                f"Source: {chunk['source']}\n{chunk['text']}"
                for chunk in relevant_chunks
            ]
        )
    else:
        study_context = (
            "No directly relevant information was found "
            "in the uploaded study materials."
        )

    history = get_session_messages(session_id)

    history_text = "\n".join(
        [
            f"{message['role']}: {message['content']}"
            for message in history[-12:]
        ]
    )

    previous_memory = get_cross_chat_memory(session_id)

    prompt = f"""
You are KnowMate AI, a friendly study assistant.

Answer the student's question clearly and simply.

Rules:
1. Use the study material when it contains the answer.
2. Do not invent facts and claim they came from the notes.
3. If the notes do not contain the answer, say so clearly.
4. Explain difficult ideas in beginner-friendly language.
5. Use examples when useful.
6. Use previous conversation context only when relevant.

CURRENT STUDY MATERIAL:
{study_context}

CURRENT CONVERSATION:
{history_text}

MEMORY FROM OTHER CONVERSATIONS:
{previous_memory}

STUDENT QUESTION:
{question}

Give a clear and helpful answer.
"""

    answer = ask_gemini(prompt)

    return answer, sources


# =========================================================
# 10. GENERATE INTERACTIVE MCQ QUIZ
# =========================================================

def generate_quiz(topic, number_of_questions=5):
    relevant_chunks, sources = retrieve_context(
        topic,
        top_k=8
    )

    if relevant_chunks:
        study_context = "\n\n".join(
            [
                chunk["text"]
                for chunk in relevant_chunks
            ]
        )
    else:
        study_context = (
            "No matching study material was found. "
            "Create a general beginner-friendly quiz about the topic."
        )

    prompt = f"""
You are an educational quiz generator.

Create exactly {number_of_questions} multiple-choice questions
about this topic: {topic}

Use this study material as the main reference:
{study_context}

Return ONLY valid JSON.
Do not use Markdown code fences.
Do not add any introduction or text outside the JSON.

Use this exact structure:

{{
  "questions": [
    {{
      "question": "Question text",
      "options": {{
        "A": "First option",
        "B": "Second option",
        "C": "Third option",
        "D": "Fourth option"
      }},
      "answer": "B",
      "explanation": "A short explanation of the correct answer."
    }}
  ]
}}

Important:
- Every question must have exactly four options: A, B, C, D.
- The answer must be exactly one letter: A, B, C, or D.
- Explanations must be clear and educational.
- Make sure the correct answer matches its option.
"""

    response_text = ask_gemini(prompt)

    # Remove optional Markdown code fences.
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response_text.strip(),
        flags=re.IGNORECASE
    )

    # Extract JSON if Gemini adds text around it.
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1:
            raise ValueError(
                "Gemini did not return valid quiz JSON. Please try again."
            )

        cleaned = cleaned[start:end + 1]

    try:
        quiz_data = json.loads(cleaned)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Could not read the quiz response: {error}"
        )

    questions = quiz_data.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError("The quiz contains no questions.")

    valid_questions = []

    for item in questions:
        if not isinstance(item, dict):
            continue

        question = item.get("question")
        options = item.get("options")
        answer = str(item.get("answer", "")).strip().upper()
        explanation = item.get("explanation", "")

        if not question or not isinstance(options, dict):
            continue

        if not all(
            key in options and str(options[key]).strip()
            for key in ["A", "B", "C", "D"]
        ):
            continue

        if answer not in ["A", "B", "C", "D"]:
            continue

        valid_questions.append({
            "question": str(question).strip(),
            "options": {
                key: str(options[key]).strip()
                for key in ["A", "B", "C", "D"]
            },
            "answer": answer,
            "explanation": str(explanation).strip()
        })

    if not valid_questions:
        raise ValueError(
            "Gemini returned quiz questions in an unexpected format."
        )

    return {
        "questions": valid_questions,
        "sources": sources
    }


# =========================================================
# 11. INITIALIZE STREAMLIT SESSION STATE
# =========================================================

if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = "default"

if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None

if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}

if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

if "quiz_error" not in st.session_state:
    st.session_state.quiz_error = None


# =========================================================
# 12. SIDEBAR - CHAT MANAGEMENT
# =========================================================

with st.sidebar:
    st.header("💬 Your Conversations")

    if st.button("➕ New Chat", use_container_width=True):
        new_id = create_session()

        st.session_state.active_session_id = new_id
        st.rerun()

    sessions = get_all_sessions()

    for session in sessions:
        session_id = session["id"]
        title = session["title"]

        if session_id == st.session_state.active_session_id:
            label = f"🟢 {title}"
        else:
            label = f"💬 {title}"

        if st.button(
            label,
            key=f"open_{session_id}",
            use_container_width=True
        ):
            st.session_state.active_session_id = session_id
            st.rerun()

    st.divider()

    st.subheader("Manage Current Chat")

    if st.button("🧹 Clear Current Chat", use_container_width=True):
        clear_session(st.session_state.active_session_id)
        st.rerun()

    if st.button("🗑️ Delete Current Chat", use_container_width=True):

        current_id = st.session_state.active_session_id

        delete_session(current_id)

        remaining = get_all_sessions()

        if remaining:
            st.session_state.active_session_id = remaining[0]["id"]
        else:
            st.session_state.active_session_id = create_session()

        st.rerun()

    st.divider()

    st.caption(f"📄 Study chunks loaded: {len(chunks)}")
    st.caption("KnowMate AI — Learn one step at a time 💙")


# =========================================================
# 13. MAIN TABS
# =========================================================

study_tab, quiz_tab = st.tabs([
    "💬 Study Chat",
    "📝 MCQ Quiz"
])


# =========================================================
# 14. STUDY CHAT TAB
# =========================================================

with study_tab:

    current_session_id = st.session_state.active_session_id
    current_messages = get_session_messages(current_session_id)

    for message in current_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    question = st.chat_input(
        "Ask anything from your study materials..."
    )

    if question:

        save_message(
            current_session_id,
            "user",
            question
        )

        # Give a new conversation its first question as its title.
        session_rows = get_all_sessions()

        current_session = next(
            (
                item for item in session_rows
                if item["id"] == current_session_id
            ),
            None
        )

        if current_session and current_session["title"] == "New Chat":
            title = question.strip()[:40]

            if len(question.strip()) > 40:
                title += "..."

            update_session_title(
                current_session_id,
                title
            )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("KnowMate AI is thinking..."):

                try:
                    answer, sources = ask_question(
                        question,
                        current_session_id
                    )

                    st.markdown(answer)

                    if sources:
                        with st.expander("📚 View Sources"):
                            for source in sources:
                                st.write(f"- {source}")

                    save_message(
                        current_session_id,
                        "assistant",
                        answer
                    )

                except Exception as error:
                    st.error(
                        f"Sorry, I could not generate an answer: {error}"
                    )

        st.rerun()


# =========================================================
# 15. INTERACTIVE MCQ QUIZ TAB
# =========================================================

with quiz_tab:

    st.subheader("📝 Test Your Knowledge")

    st.write(
        "Generate a quiz, select your answers, and check your score."
    )

    with st.form("generate_quiz_form"):

        quiz_topic = st.text_input(
            "Enter a topic",
            placeholder="Example: Python, Artificial Intelligence, Data Structures"
        )

        number_of_questions = st.slider(
            "Number of questions",
            min_value=3,
            max_value=10,
            value=5
        )

        generate_button = st.form_submit_button(
            "🚀 Generate Quiz",
            use_container_width=True
        )

    if generate_button:

        if not quiz_topic.strip():
            st.warning("Please enter a topic first.")

        else:
            with st.spinner("Preparing your interactive quiz..."):

                try:
                    new_quiz = generate_quiz(
                        quiz_topic.strip(),
                        number_of_questions
                    )

                    st.session_state.quiz_data = new_quiz
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_error = None

                except Exception as error:
                    st.session_state.quiz_data = None
                    st.session_state.quiz_error = str(error)

    if st.session_state.quiz_error:
        st.error(st.session_state.quiz_error)

    quiz_data = st.session_state.quiz_data

    if quiz_data:

        questions = quiz_data["questions"]

        st.divider()
        st.subheader("🎯 Your Quiz")

        st.write(f"**Total questions:** {len(questions)}")

        # ---------------------------------------------
        # DISPLAY INTERACTIVE QUESTIONS
        # ---------------------------------------------

        if not st.session_state.quiz_submitted:

            with st.form("interactive_quiz_form"):

                selected_answers = {}

                for index, item in enumerate(questions):

                    st.markdown(
                        f"### Q{index + 1}: {item['question']}"
                    )

                    selected = st.radio(
                        "Choose your answer:",
                        options=["A", "B", "C", "D"],
                        format_func=lambda key, opts=item["options"]: (
                            f"{key}. {opts[key]}"
                        ),
                        index=None,
                        key=f"quiz_answer_{index}"
                    )

                    selected_answers[index] = selected

                    st.divider()

                submit_quiz = st.form_submit_button(
                    "✅ Submit Quiz",
                    use_container_width=True
                )

            if submit_quiz:

                unanswered = [
                    index + 1
                    for index, answer in selected_answers.items()
                    if answer is None
                ]

                if unanswered:
                    st.warning(
                        "Please answer all questions before submitting. "
                        f"Unanswered: {', '.join(map(str, unanswered))}"
                    )

                else:
                    st.session_state.quiz_answers = selected_answers
                    st.session_state.quiz_submitted = True
                    st.rerun()

        # ---------------------------------------------
        # SHOW QUIZ RESULTS
        # ---------------------------------------------

        if st.session_state.quiz_submitted:

            answers = st.session_state.quiz_answers

            score = 0

            for index, item in enumerate(questions):

                if answers.get(index) == item["answer"]:
                    score += 1

            total = len(questions)
            percentage = (score / total) * 100

            st.divider()
            st.subheader("🏆 Your Quiz Results")

            col1, col2, col3 = st.columns(3)

            col1.metric("Score", f"{score}/{total}")
            col2.metric("Percentage", f"{percentage:.1f}%")

            if percentage >= 80:
                result_message = "Excellent work! 🎉"
            elif percentage >= 50:
                result_message = "Good effort! Keep practising. 👍"
            else:
                result_message = "Keep learning. You can improve! 💪"

            col3.metric("Result", result_message)

            st.progress(percentage / 100)

            st.markdown("### 📖 Answer Review")

            for index, item in enumerate(questions):

                user_answer = answers.get(index)
                correct_answer = item["answer"]

                st.markdown(
                    f"**Q{index + 1}: {item['question']}**"
                )

                st.write(
                    f"Your answer: {user_answer}. "
                    f"{item['options'][user_answer]}"
                )

                st.write(
                    f"Correct answer: {correct_answer}. "
                    f"{item['options'][correct_answer]}"
                )

                if user_answer == correct_answer:
                    st.success("Correct answer! ✅")
                else:
                    st.error("Incorrect answer. ❌")

                if item["explanation"]:
                    st.info(
                        f"Explanation: {item['explanation']}"
                    )

                st.divider()

            if quiz_data.get("sources"):
                with st.expander("📚 Quiz Sources"):
                    for source in quiz_data["sources"]:
                        st.write(f"- {source}")

            if st.button(
                "🔄 Try Another Quiz",
                use_container_width=True
            ):
                st.session_state.quiz_data = None
                st.session_state.quiz_answers = {}
                st.session_state.quiz_submitted = False
                st.session_state.quiz_error = None
                st.rerun()


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.markdown(
    "<div style='text-align:center; color:gray;'>"
    "Made with 💙 using Gemini AI | KnowMate AI"
    "</div>",
    unsafe_allow_html=True
)
