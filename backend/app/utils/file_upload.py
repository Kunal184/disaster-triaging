import io
import uuid
import warnings
from pathlib import Path
from fastapi import UploadFile, HTTPException, status
from PIL import Image, UnidentifiedImageError
from app.core.config import settings


HTTP_413 = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)
MAX_IMAGE_PIXELS = 25_000_000

_IMAGE_EXTENSION_SPECS: dict[str, tuple[str, set[str]]] = {
    ".jpg": ("JPEG", {"image/jpeg", "image/jpg"}),
    ".jpeg": ("JPEG", {"image/jpeg", "image/jpg"}),
    ".png": ("PNG", {"image/png"}),
    ".webp": ("WEBP", {"image/webp"}),
}
_ALLOWED_IMAGE_MIMES: set[str] = {
    mime for _, mimes in _IMAGE_EXTENSION_SPECS.values() for mime in mimes
}


async def validate_uploaded_image(file: UploadFile) -> tuple[str, bytes]:
    """
    Validate an uploaded image's extension, MIME type, byte size, and decoded content.
    Returns (normalized_extension, raw_bytes).
    """
    if not file:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file uploaded",
        )

    ext = Path(file.filename).suffix.lower() if file.filename else ""
    if ext not in settings.ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(settings.ALLOWED_IMAGE_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed}",
        )

    mime = (file.content_type or "").split(";", 1)[0].strip().lower()
    if mime:
        if mime not in _ALLOWED_IMAGE_MIMES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file must be a supported image (JPEG, PNG, or WEBP)",
            )
        expected_mimes = _IMAGE_EXTENSION_SPECS.get(ext, (None, set()))[1]
        if expected_mimes and mime not in expected_mimes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Image MIME type '{mime}' does not match file extension '{ext}'",
            )

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    await file.seek(0)
    try:
        contents = await file.read(max_bytes + 1)
    finally:
        await file.seek(0)

    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=HTTP_413,
            detail=f"File size exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB",
        )
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty",
        )

    expected_format = _IMAGE_EXTENSION_SPECS.get(ext, (None, set()))[0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as img:
                detected_format = (img.format or "").upper()
                if img.width <= 0 or img.height <= 0 or img.width * img.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Image dimensions exceed maximum allowed limit of {MAX_IMAGE_PIXELS} pixels",
                    )
                if detected_format not in {"JPEG", "PNG", "WEBP"} or (
                    expected_format and detected_format != expected_format
                ):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Uploaded image content does not match expected format for '{ext}'",
                    )
                img.verify()
            with Image.open(io.BytesIO(contents)) as img:
                if img.width <= 0 or img.height <= 0 or img.width * img.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Image dimensions exceed maximum allowed limit of {MAX_IMAGE_PIXELS} pixels",
                    )
                img.load()
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid or readable image",
        ) from exc

    return ext, contents


async def save_uploaded_image(file: UploadFile) -> str:
    """
    Validate and save uploaded image file.
    Returns relative URL path for accessing the saved file.
    """
    ext, contents = await validate_uploaded_image(file)

    unique_filename = f"{uuid.uuid4().hex}{ext}"
    file_path = settings.UPLOAD_DIR / unique_filename

    with open(file_path, "wb") as f:
        f.write(contents)

    return f"/uploads/{unique_filename}"


ALLOWED_ATTACHMENT_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".pdf", ".doc", ".docx", ".txt", ".xls", ".xlsx"
}


async def save_uploaded_file(file: UploadFile) -> dict:
    """
    Validate and save uploaded attachment file.
    Returns metadata dict: file_name, file_path, content_type, file_size.
    """
    if not file:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file uploaded",
        )

    # Validate file extension
    ext = Path(file.filename).suffix.lower() if file.filename else ""
    if ext not in ALLOWED_ATTACHMENT_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'.",
        )

    # Read content & check size
    contents = await file.read()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=HTTP_413,
            detail=f"File size exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB",
        )

    # Generate unique filename
    unique_filename = f"{uuid.uuid4().hex}{ext}"
    file_path = settings.UPLOAD_DIR / unique_filename

    # Save to disk
    with open(file_path, "wb") as f:
        f.write(contents)

    # Reset file seek position
    await file.seek(0)

    return {
        "file_name": file.filename or "unknown",
        "file_path": f"/uploads/{unique_filename}",
        "content_type": file.content_type or "application/octet-stream",
        "file_size": len(contents),
    }
