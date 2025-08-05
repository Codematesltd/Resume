import os
from dotenv import load_dotenv
from together import Together
from typing import Dict, List

class LLMAnalyzer:
    def explain_role_suggestion(self, resume_text: str, role: str) -> str:
        """Ask LLM to explain why the candidate is suitable for the given role, citing resume evidence."""
        try:
            response = self.client.chat.completions.create(
                model="mistralai/Mistral-7B-Instruct-v0.1",
                messages=[
                    {"role": "system", "content": "You are a professional resume analyzer. Always justify your suggestions with evidence from the resume."},
                    {"role": "user", "content": f"Given this resume, explain in 2-3 sentences why this candidate is suitable for the role of {role}. List specific skills, experiences, or keywords from the resume that support this suggestion.\n\nResume:\n{resume_text[:1500]}"}
                ],
                temperature=0.5,
                max_tokens=128
            )
            explanation = response.choices[0].message.content.strip()
            return explanation
        except Exception as e:
            print(f"LLM explanation error: {e}")
            return f"No explanation available: {str(e)}"
    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("TOGETHER_API_KEY")
        # Together reads API key from env; no args needed
        self.client = Together(api_key=self.api_key)

    def analyze_resume(self, resume_text: str) -> Dict:
        """Analyze resume text using Together AI"""
        try:
            response = self.client.chat.completions.create(
                model="mistralai/Mistral-7B-Instruct-v0.1",
                messages=[
                    {"role": "system", "content": "You are a professional resume analyzer."},
                    {"role": "user", "content": f"Analyze this resume and extract key skills and suitable roles:\n\n{resume_text[:2000]}"}
                ],
                temperature=0.5,
                max_tokens=512
            )
            analysis = response.choices[0].message.content
            return {"analysis": analysis}
        except Exception as e:
            print(f"LLM Analysis error: {e}")
            return {"error": str(e)}

    def get_role_confidence(self, resume_text: str, role: str) -> float:
        """Get confidence score for a specific role using Together AI"""
        try:
            response = self.client.chat.completions.create(
                model="mistralai/Mistral-7B-Instruct-v0.1",
                messages=[
                    {"role": "system", "content": "You are a professional resume analyzer."},
                    {"role": "user", "content": f"Rate this candidate's suitability for {role} role (0-100):\n\n{resume_text[:500]}"}
                ],
                temperature=0.3,
                max_tokens=100
            )
            score_text = response.choices[0].message.content.strip()
            score = float(''.join(filter(str.isdigit, score_text)))
            return min(max(score, 0), 100)
        except Exception as e:
            print(f"Confidence scoring error: {e}")
            return 50.0
