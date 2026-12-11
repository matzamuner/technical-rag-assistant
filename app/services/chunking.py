import re


def chunk_text(text: str, chunk_size: int = 1000) -> list[str]:
    """Split text into chunks while preserving sentence boundaries when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    text = text.strip()

    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            words = sentence.split()
            current_chunk = ""

            for word in words:
                if len(word) > chunk_size:
                    if current_chunk:
                        chunks.append(current_chunk)
                        current_chunk = ""

                    # Handle an individual word longer than the limit.
                    for i in range(0, len(word), chunk_size):
                        chunks.append(word[i : i + chunk_size])

                elif not current_chunk:
                    current_chunk = word

                elif len(current_chunk) + len(word) + 1 <= chunk_size:
                    current_chunk += " " + word

                else:
                    chunks.append(current_chunk)
                    current_chunk = word

            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

        elif not current_chunk:
            current_chunk = sentence

        elif len(current_chunk) + len(sentence) + 1 <= chunk_size:
            current_chunk += " " + sentence

        else:
            chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
