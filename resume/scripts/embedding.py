# embedding.py
from sentence_transformers import SentenceTransformer

# Load BERT model
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_bert_embeddings(text_list):
    """
    Encode a list of resume texts into dense BERT embeddings.
    """
    return model.encode(text_list)

# Example:
# embeddings = get_bert_embeddings(["This is a sample resume.", "Another resume text."])
