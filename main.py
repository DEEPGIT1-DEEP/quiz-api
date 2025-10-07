import os
import re
import json
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq

# ==========================
# ⚙️ SETUP
# ==========================
load_dotenv()  # Load .env variables
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("❌ GROQ_API_KEY not found in .env file!")

client = Groq(api_key=api_key)
app = FastAPI(title="AI Quiz Generator with History")

HISTORY_FILE = Path("quiz_history.json")
active_quizzes = {}


# ==========================
# 🧩 HELPER FUNCTIONS
# ==========================

def extract_json_from_response(raw_text: str):
    """Extract valid JSON from Groq output."""
    match = re.search(r'```json\s*(\{.*?\})\s*```', raw_text, re.DOTALL)
    if not match:
        match = re.search(r'(\{.*\})', raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
    return None


def load_history():
    """Load saved quiz history."""
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return {}


def save_history(history):
    """Save quiz history to file."""
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)


def save_quiz_to_history(name, quiz_data):
    """Append quiz to user's saved history."""
    history = load_history()
    history.setdefault(name, []).append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "quiz": quiz_data
    })
    save_history(history)


# ==========================
# 📘 DATA MODELS
# ==========================
class QuizRequest(BaseModel):
    name: str
    interest: str


class SubmitRequest(BaseModel):
    name: str
    answers: dict


# ==========================
# 🚀 ROUTES
# ==========================

@app.get("/")
def home():
    return {"message": "Welcome to the AI Quiz Generator API! Use /quiz to start a quiz."}


@app.post("/quiz")
async def create_quiz(request: QuizRequest):
    """Generate a quiz for the given user and interest."""
    try:
        prompt = (
            f"Generate 5 multiple-choice quiz questions for a student interested in {request.interest}. "
            f"Each question should include: id, question, 4 options (A–D), and the correct answer (A/B/C/D). "
            f"Return ONLY valid JSON strictly in this format: "
            f"{{'questions':[{{'id':1,'question':'...','options':{{'A':'...','B':'...','C':'...','D':'...'}},'answer':'A'}}]}}"
        )

        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a quiz generator."},
                {"role": "user", "content": prompt}
            ]
        )

        raw_response = completion.choices[0].message.content
        data = extract_json_from_response(raw_response)

        if not data or "questions" not in data:
            return {"error": "Groq response was not valid JSON", "raw": raw_response}

        # Save in memory
        active_quizzes[request.name] = data
        # Save in history file
        save_quiz_to_history(request.name, data)

        return {"message": f"Quiz created for {request.name}", "quiz": data}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/submit")
async def submit_quiz(submit: SubmitRequest):
    """Check submitted answers and return score."""
    if submit.name not in active_quizzes:
        return {"error": f"No active quiz found for '{submit.name}'. Please start one using /quiz first."}

    quiz_data = active_quizzes[submit.name]
    questions = quiz_data["questions"]

    correct = 0
    total = len(questions)
    feedback = []

    for q in questions:
        qid = str(q["id"])
        user_answer = submit.answers.get(qid, "").upper()
        correct_answer = q["answer"].upper()

        if user_answer == correct_answer:
            correct += 1
            feedback.append({"question": q["question"], "status": "✅ Correct"})
        else:
            feedback.append({
                "question": q["question"],
                "status": f"❌ Wrong (Correct: {correct_answer})"
            })

    score = f"{correct}/{total}"
    return {"name": submit.name, "score": score, "feedback": feedback}


@app.get("/history/{name}")
def get_history(name: str):
    """Get all saved quizzes for a user."""
    history = load_history()
    if name not in history:
        return {"message": f"No quiz history found for {name}"}
    return {"name": name, "history": history[name]}


@app.delete("/history/{name}")
def delete_history(name: str):
    """Delete user's entire quiz history."""
    history = load_history()
    if name in history:
        del history[name]
        save_history(history)
        return {"message": f"Deleted quiz history for {name}"}
    return {"message": f"No history found for {name}"}


