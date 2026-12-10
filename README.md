# 📚 KnowMate AI

**KnowMate AI** is an AI-powered study chatbot built using Google Gemini, Retrieval-Augmented Generation (RAG), and Streamlit.

It helps students understand study materials, ask questions, and practise through interactive multiple-choice quizzes.

## 📸 Application Screenshots

### 💬 Study Chat
![KnowMate AI Study Chat](knowmate-chat.webp)

### 📝 MCQ Quiz
![KnowMate AI MCQ Quiz](<knowmate-quiz (1).webp>)


## ✨ Features

- 🤖 AI-powered question answering using Gemini
- 📄 Reads PDF and TXT study materials
- 🔍 RAG-based information retrieval using TF-IDF
- 📚 Displays sources used for answers
- 💬 Multiple chat sessions
- 🧠 Conversation memory using SQLite
- 📝 Interactive MCQ quizzes
- 🏆 Automatic quiz scoring and explanations

## 🛠️ Technologies Used

- Python
- Streamlit
- Google Gemini API
- Scikit-learn
- TF-IDF
- SQLite
- PyPDF

## ⚙️ Installation

1. Clone this repository:

   ```bash
   git clone https://github.com/keerti-mumbaraddi/KnowMate-AI.git
   ```

2. Open the project folder:

   ```bash
   cd KnowMate-AI
   ```

3. Install the required packages:

   ```bash
   pip install streamlit python-dotenv google-genai pypdf scikit-learn
   ```

4. Create a `.env` file in the project folder and add your Gemini API key:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

5. Run the application:

   ```bash
   streamlit run app.py
   ```

## 📁 Study Materials

Place your PDF and TXT study materials inside the `data` folder.

## 👩‍💻 Developer

**Keerti**

## 💙 Project

KnowMate AI — Learn one step at a time.

---

*Built with Python, Gemini AI, and Streamlit.*
