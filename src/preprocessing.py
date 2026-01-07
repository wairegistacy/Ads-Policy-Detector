import re

def normalize(text: str) -> str:
    """
    Basic text normalization for policy / ads text.
    Keeps it intentionally simple and interpretable.
    """
    if text is None:
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove emails
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove non-alphanumeric (keep spaces)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Collapse whitespace
    text = " ".join(text.split())

    return text
