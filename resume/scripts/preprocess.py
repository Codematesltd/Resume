# preprocess.py
import re
import spacy

nlp = spacy.load("en_core_web_sm")

skill_set = set(["python", "java", "machine learning", "react", "css", "aws", "flask", "sql", "html"])

def clean_text(text):
    """Basic text cleaning: remove special chars and lower text."""
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()

def extract_entities(text):
    """Use spaCy NER to extract named entities."""
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]

def extract_skills(text):
    """Extract known skills from resume text."""
    words = set(text.lower().split())
    return list(skill_set.intersection(words))
