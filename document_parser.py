import docx
import PyPDF2
import io

def extract_text(file):
    """
    Accepts Flask FileStorage and returns the extracted text.
    Works for .txt, .docx, .pdf.
    """
    filename = (file.filename or "").lower()

    # read raw bytes
    data = file.read()
    if not data:
        return ""

    try:
        if filename.endswith(".txt"):
            # decode best-effort
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                return data.decode("latin-1", errors="ignore")

        elif filename.endswith(".docx"):
            # python-docx accepts a file-like object
            return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)

        elif filename.endswith(".pdf"):
            # PyPDF2 wants a file-like object
            text = ""
            reader = PyPDF2.PdfReader(io.BytesIO(data))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text

    except Exception:
        # best-effort fallback: try to decode raw bytes
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return ""

    # unknown type
    return ""