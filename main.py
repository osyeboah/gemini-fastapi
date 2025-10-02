from fastapi import FastAPI, HTTPException
from google import genai
from pydantic import BaseModel
from typing import Optional
import os
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI()

# Create Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class PromptRequest(BaseModel):
    name: Optional[str] = None
    job_title: Optional[str] = None
    company_name: Optional[str] = None
    prompt: Optional[str] = None


def call_gemini_with_retry(user_prompt: str, retries=3, delay=2):
    """
    Call Gemini API with exponential backoff retries.
    retries: max attempts
    delay: initial delay in seconds (doubles each attempt)
    """
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model="models/gemini-2.5-flash",  # ✅ supported model
                contents=user_prompt
            )
            return response.text
        except Exception as e:
            if attempt < retries - 1:
                sleep_time = delay * (2 ** attempt)
                print(f"Attempt {attempt+1} failed: {e}. Retrying in {sleep_time}s...")
                time.sleep(sleep_time)
            else:
                raise


@app.post("/generate-resume")
async def process_prompt(data: PromptRequest):
    if data.prompt:
        user_prompt = data.prompt
    elif data.name and data.job_title and data.company_name:
        user_prompt = (
            f"Write a professional resume (max 200 words) for {data.name}, "
            f"who works as a {data.job_title} at {data.company_name}. "
            "Highlight key skills and achievements."
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="Either 'prompt' or all of 'name', 'job_title', and 'company_name' must be provided"
        )

    try:
        result = call_gemini_with_retry(user_prompt)
        return {"result": result}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Gemini API error after retries: {str(e)}")
