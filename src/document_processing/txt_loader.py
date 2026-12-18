
from pathlib import Path
import re

from langchain_core.documents import Document


def load_knowledge_base(file_path: str) -> list[Document]:

    path = Path(file_path)

    # 1. Validate file
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".txt":
        raise ValueError("Only TXT files are supported.")

    raw_text = path.read_text(encoding="utf-8-sig")

    if not raw_text.strip():
        raise ValueError("Knowledge base is empty.")

    # 2. Identify individual chunks
    pattern = re.compile(
        r"^=== CHUNK (.*?) ===\s*\n(.*?)(?=^=== CHUNK .*? ===|\Z)",
        re.MULTILINE | re.DOTALL
    )

    matches = pattern.findall(raw_text)

    if not matches:
        raise ValueError("No valid knowledge chunks found.")

    documents = []
    processed_ids = set()

    # 3. Process each chunk
    for chunk_id, chunk_text in matches:

        chunk_id = chunk_id.strip()

        if chunk_id in processed_ids:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")

        processed_ids.add(chunk_id)

        lines = chunk_text.strip().splitlines()

        metadata = {}
        content_start = 0

        # 4. Extract metadata
        for index, line in enumerate(lines):

            if not line.strip():
                content_start = index + 1
                break

            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip().lower()] = value.strip()

        required_fields = ["title", "category", "source"]

        for field in required_fields:
            if not metadata.get(field):
                raise ValueError(
                    f"Missing {field} in chunk {chunk_id}"
                )

        # 5. Extract actual content
        content = "\n".join(
            lines[content_start:]
        ).strip()

        if not content:
            raise ValueError(f"Empty content in chunk {chunk_id}")

        # Include title in the text that will later be embedded
        page_content = f"{metadata['title']}\n\n{content}"

        # 6. Create LangChain Document
        document = Document(
            page_content=page_content,
            metadata={
                "chunk_id": chunk_id,
                "title": metadata["title"],
                "category": metadata["category"],
                "source": metadata["source"],
                "source_file": path.name,
                "file_type": "txt"
            }
        )

        documents.append(document)

    return documents
