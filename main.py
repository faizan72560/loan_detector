from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from openai import OpenAI
import os
from dotenv import load_dotenv
import json
from db_utils import get_db_connection, init_db
from pypdf import PdfReader
import io

# Load environment variables
load_dotenv()

# Initialize DB (Creating table if not exists)
# Note: Ensure MySQL is running and credentials in .env are correct
try:
    init_db()
except Exception as e:
    print(f"Database Warning: Could not initialize DB. {e}")

app = FastAPI(
    title="Loan Prediction API (Groq/Llama3)",
    description="API to predict loan approval using free LLMs via Groq.",
    version="2.1.0"
)

# Initialize Groq Client (uses OpenAI SDK)
api_key = os.getenv("GROQ_API_KEY")
client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

class LoanApplication(BaseModel):
    income: float
    credit_score: int
    loan_amount: float

def extract_text_from_pdf(file_summary: bytes) -> str:
    """Extracts text from a PDF file."""
    try:
        reader = PdfReader(io.BytesIO(file_summary))
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        return f"Error extracting text: {str(e)}"

@app.get("/")
def home():
    return {
        "message": "Welcome to the AI-Powered Loan Prediction API (Free Tier)",
        "docs": "/docs"
    }

@app.post("/analyze_statement")
async def analyze_statement(file: UploadFile = File(...)):
    """
    Analyzes a Bank Statement PDF.
    Extracts income, spending patterns, and flags risks.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    
    contents = await file.read()
    pdf_text = extract_text_from_pdf(contents)

    # Truncate text if too long (Groq limit approx 8k tokens)
    if len(pdf_text) > 15000:
        pdf_text = pdf_text[:15000] + "...(truncated)"

    system_prompt = """
    You are a Credit Risk Analyst for a bank.
    Your job is to analyze the raw text of a Bank Statement.
    
    Identify:
    1. Estimated Monthly Income (look for 'Salary', 'Credit', 'Deposit').
    2. Recurring Payments (EMIs, Rent, Subscription).
    3. Red Flags (Gambling, 'Bounced', 'Overdraft', High Cash Withdrawals).
    4. Calculate a 'Risk Score' (0-100, where 100 is highly risky).
    
    Return JSON format:
    {
        "estimated_income": float,
        "recurring_expenses": float,
        "red_flags": ["list of strings"],
        "risk_score": int,
        "summary": "Short analysis of their financial health"
    }
    """
    
    user_prompt = f"Analyze this bank statement text:\n\n{pdf_text}"
    
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        
        content = response.choices[0].message.content
        return json.loads(content)

    except Exception as e:
        print(f"DEBUG ERROR: {e}")
        raise HTTPException(status_code=500, detail=f"AI Error: {str(e)}")

@app.post("/predict")
def predict_loan(application: LoanApplication):
    if not api_key or api_key == "your_groq_api_key_here":
        raise HTTPException(
            status_code=500, 
            detail="Groq API Key not configured. Please get a free key from console.groq.com and update your .env file."
        )

    # Context for the AI
    system_prompt = """
    You are a strictly logical financial AI assistant. 
    Your task is to evaluate a loan application based on the provided financial details.
    
    Rules for evaluation:
    1. High credit score (>700) and moderate loan amount relative to income is generally APPROVED.
    2. Low credit score (<600) is generally REJECTED.
    3. High loan amount relative to income is risky.
    
    You must return the output in valid JSON format with the following structure:
    {
        "prediction": "Approved" or "Rejected",
        "approval_probability": float (0.0 to 1.0),
        "reasoning": "Short explanation of the decision"
    }
    """

    user_prompt = f"""
    Evaluate this application:
    - Monthly Income: ${application.income}
    - Credit Score: {application.credit_score}
    - Requested Loan Amount: ${application.loan_amount}
    """

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile", # Supported Free model on Groq
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        
        content = response.choices[0].message.content
        result = json.loads(content)
        
        # Save to SQLite
        try:
            conn = get_db_connection()
            if conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO loan_applications (income, credit_score, loan_amount, prediction, probability)
                    VALUES (?, ?, ?, ?, ?)
                """, (application.income, application.credit_score, application.loan_amount, result.get("prediction"), result.get("approval_probability")))
                conn.commit()
                conn.close()
                print("DEBUG: Saved to SQLite")
        except Exception as db_err:
            print(f"DEBUG: Failed to save to SQLite: {db_err}")

        return {
            "prediction": result.get("prediction"),
            "approval_probability": result.get("approval_probability"),
            "reasoning": result.get("reasoning"),
            "input_data": application.dict()
        }

    except Exception as e:
        print(f"DEBUG ERROR: {e}") # Print to console so we can see it
        raise HTTPException(status_code=500, detail=f"AI Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
