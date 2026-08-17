from pathlib import Path
from fastapi import UploadFile
from uuid import uuid4

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


async def save_file(file: UploadFile, contents: bytes | None = None) -> str:
   
    extension = Path(file.filename or "upload").suffix.lower() or ".pdf"
    filename = f"{uuid4()}{extension}"
    file_path = UPLOAD_DIR / filename

    if contents is None:
        contents = await file.read()

    with open(file_path, "wb") as f:
        f.write(contents)

    return str(file_path)
