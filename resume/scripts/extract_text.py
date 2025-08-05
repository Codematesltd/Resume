# extract_text.py
try:
    import pdfplumber
except ImportError:
    print("pdfplumber is not installed. Please install it using:")
    print("pip install pdfplumber")
    exit(1)

def extract_text_from_pdf(file_path):
    """
    Extract all text from a PDF file using pdfplumber.
    """
    try:
        with pdfplumber.open(file_path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as e:
        print(f"Error processing PDF {file_path}: {str(e)}")
        return None

# Example usage:
# text = extract_text_from_pdf("data/resumes/resume1.pdf")
        if USE_PYMUPDF:
            doc = fitz.open(file_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text
        else:
            with pdfplumber.open(file_path) as pdf:
                return "\n".join(page.extract_text() for page in pdf.pages)
    except Exception as e:
        print(f"Error processing PDF {file_path}: {str(e)}")
        return None

# Example usage:
# text = extract_text_from_pdf("data/resumes/resume1.pdf")
