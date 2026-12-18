from pathlib import Path
from src.document_processing.txt_loader import load_knowledge_base


def load_txt_directory(folder_path:str)-> list:

    folder=Path(folder_path)

    # 1. Check whether the folder exists
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    # 2. Find all TXT files
    text_file=sorted(folder.glob("*.txt"))

    if not text_file:
        raise FileNotFoundError("No TXT files found in the folder.")
    
    
    # 3. Load each TXT file
    
    all_documents=[]

    for i in text_file:
        document=load_knowledge_base(str(i))
        all_documents.extend(document)
        print(f"Loaded: {i.name}")

    return all_documents
     