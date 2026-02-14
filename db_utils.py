import sqlite3
import os

def get_db_connection():
    try:
        # Check if running on Vercel (read-only file system)
        db_path = 'loan.db'
        if os.environ.get("VERCEL"):
            db_path = '/tmp/loan.db'
            
        connection = sqlite3.connect(db_path)
        return connection
    except Exception as e:
        print(f"Error connecting to SQLite: {e}")
        return None

def init_db():
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        # Create a table for loan applications
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS loan_applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                income REAL,
                credit_score INTEGER,
                loan_amount REAL,
                prediction TEXT,
                probability REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()
        print("Database initialized successfully (SQLite).")
