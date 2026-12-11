from pathlib import Path
from docx import Document


# Location of the Word document collection
DATASET_PATH = Path(__file__).parent / "IR_test_set_24"


def load_documents():

    documents = []

    # Find all Word documents in the dataset folder
    docx_files = sorted(DATASET_PATH.glob("*.docx"))

    # Read each Word document
    for file_path in docx_files:

        try:
            word_document = Document(file_path)

            # Extract text from paragraphs
            paragraphs = [
                paragraph.text
                for paragraph in word_document.paragraphs
                if paragraph.text.strip()
            ]

            # Extract text from tables
            tables = []

            for table in word_document.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            tables.append(cell.text)

            # Combine extracted text
            text = "\n".join(paragraphs + tables)

            # Store document information
            documents.append({
                "id": file_path.name,
                "title": file_path.stem,
                "content": text
            })

        except Exception as error:
            print(f"Error reading {file_path.name}: {error}")

    return documents
