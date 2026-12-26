import io
import pytest
from PIL import Image


def create_dummy_image_bytes(image_format="JPEG", color="blue"):
    img = Image.new("RGB", (224, 224), color=color)
    buf = io.BytesIO()
    img.save(buf, format=image_format)
    buf.seek(0)
    return buf


def test_predict_text_english(client):
    response = client.post(
        "/predict",
        data={"text_report": "Massive flood waters rising rapidly. Four people trapped on roof!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "priority_score" in data
    assert "priority_level" in data
    assert data["language_detected"] == "English"
    assert "class_probabilities" in data
    # All 6 classes must be present
    for cls in ["Flood", "Earthquake", "Urban Fire", "Wild Fire", "Landslide", "Drought"]:
        assert cls in data["class_probabilities"]


def test_predict_text_hindi(client):
    response = client.post(
        "/predict",
        data={"text_report": "बाढ़ का पानी बहुत बढ़ गया है, तुरंत मदद भेजो!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["language_detected"] == "Hindi"


def test_predict_text_hinglish(client):
    response = client.post(
        "/predict",
        data={"text_report": "Bohot paani aa gaya hai ghar me, emergency rescue team bhejo jaldi!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["language_detected"] == "Hinglish"


def test_predict_image_only(client):
    img_bytes = create_dummy_image_bytes()
    response = client.post(
        "/predict",
        files={"image": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "disaster_type" in data
    assert data["disaster_type"] in ["Flood", "Earthquake", "Urban Fire", "Wild Fire", "Landslide", "Drought"]
    assert "confidence" in data
    assert len(data["class_probabilities"]) == 6


def test_predict_multimodal(client):
    img_bytes = create_dummy_image_bytes()
    response = client.post(
        "/predict",
        data={"text_report": "Building caught urban fire, people stranded on top floors!"},
        files={"image": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "disaster_type" in data
    assert "priority_score" in data
    assert "priority_level" in data
    assert "confidence" in data
    assert data["language_detected"] == "English"
    assert len(data["class_probabilities"]) == 6


def test_life_safety_hinglish_variants_override(client):
    variants = [
        "fire haar jagah h aur ma faas gya hu",
        "baadh me building me fas gaya hoon",
        "ghar me pani ghusa aur bachche phas gye",
        "chhat par log atke hai madad bhejo",
        "flooding occurred and we are stranded upstairs"
    ]
    for text in variants:
        response = client.post("/predict", data={"text_report": text})
        assert response.status_code == 200
        data = response.json()
        assert data["priority_level"] == "Critical"
        assert data["priority_score"] == 95.0


def test_safe_condition_negation_non_override(client):
    response = client.post(
        "/predict",
        data={"text_report": "fire control me hai, koi ghayal nahi hai sab safe hain yahan"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["priority_level"] != "Critical"


@pytest.mark.parametrize(
    ("filename", "image_format", "mime_type"),
    [
        ("sample.jpg", "JPEG", "image/jpeg"),
        ("sample.JPG", "JPEG", "IMAGE/JPEG"),
        ("sample.jpeg", "JPEG", "image/jpeg"),
        ("sample.png", "PNG", "image/png"),
        ("sample.webp", "WEBP", "image/webp"),
    ],
)
def test_predict_accepts_valid_image_formats_without_persisting_upload(
    client, tmp_path, monkeypatch, filename, image_format, mime_type
):
    from app.core.config import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    img_bytes = create_dummy_image_bytes(image_format=image_format)
    response = client.post(
        "/predict",
        files={"image": (filename, img_bytes, mime_type)},
    )
    assert response.status_code == 200
    data = response.json()
    assert "disaster_type" in data
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "filename",
    ["malware.exe", "notes.txt", "anim.gif", "noextension"],
)
def test_predict_rejects_invalid_extensions_with_400(client, filename):
    img_bytes = create_dummy_image_bytes()
    response = client.post(
        "/predict",
        files={"image": (filename, img_bytes, "image/jpeg")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


@pytest.mark.parametrize(
    ("filename", "image_format", "mime_type"),
    [
        ("report.jpg", "JPEG", "text/plain"),
        ("report.jpg", "JPEG", "application/pdf"),
        ("report.jpg", "JPEG", "image/svg+xml"),
        ("report.jpg", "PNG", "image/png"),
        ("report.png", "JPEG", "image/jpeg"),
    ],
)
def test_predict_rejects_mismatched_mime_types_with_400(
    client, filename, image_format, mime_type
):
    img_bytes = create_dummy_image_bytes(image_format=image_format)
    response = client.post(
        "/predict",
        files={"image": (filename, img_bytes, mime_type)},
    )
    assert response.status_code == 400


def test_predict_rejects_corrupt_and_spoofed_image_content_with_400(client):
    valid_jpeg = create_dummy_image_bytes("JPEG").getvalue()
    valid_png = create_dummy_image_bytes("PNG").getvalue()
    cases = [
        ("corrupt.jpg", b"not an image payload", "image/jpeg"),
        ("truncated.jpg", valid_jpeg[: len(valid_jpeg) // 2], "image/jpeg"),
        ("empty.jpg", b"", "image/jpeg"),
        ("spoofed.jpg", valid_png, "image/jpeg"),
    ]
    for filename, payload, mime_type in cases:
        response = client.post(
            "/predict",
            files={"image": (filename, io.BytesIO(payload), mime_type)},
        )
        assert response.status_code == 400, (filename, response.status_code, response.text)


def test_predict_rejects_oversized_image_with_413(client):
    from app.core.config import settings

    oversized = b"0" * (settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 1)
    response = client.post(
        "/predict",
        files={"image": ("oversized.jpg", io.BytesIO(oversized), "image/jpeg")},
    )
    assert response.status_code == 413
    assert "exceeds maximum allowed size" in response.json()["detail"]


def test_incidents_rejects_corrupt_image_content_with_400(client, tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    response = client.post(
        "/incidents",
        data={"description": "Corrupt upload probe", "latitude": "28.61", "longitude": "77.20"},
        files={"image": ("corrupt.jpg", io.BytesIO(b"bad image bytes"), "image/jpeg")},
    )
    assert response.status_code == 400
    assert list(tmp_path.iterdir()) == []


def _make_solid_png_bytes(width: int, height: int) -> bytes:
    import struct
    import zlib

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    comp = zlib.compressobj(level=9)
    row = b"\x00" + b"\x00" * width
    parts = [comp.compress(row) for _ in range(height)]
    parts.append(comp.flush())
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", b"".join(parts)) + chunk(b"IEND", b"")


def test_predict_rejects_decompression_bomb_png_with_400(client):
    # 100 MP grayscale PNG compresses to ~97 KB, below Pillow's default 2x error threshold (179 MP).
    bomb = _make_solid_png_bytes(10000, 10000)
    response = client.post(
        "/predict",
        files={"image": ("bomb.png", io.BytesIO(bomb), "image/png")},
    )
    assert response.status_code == 400
    assert "dimensions exceed" in response.json()["detail"] or "not a valid" in response.json()["detail"]


def test_predict_rejects_disguised_gif_and_bmp_before_load(client, monkeypatch):
    payloads = [(fmt, create_dummy_image_bytes(image_format=fmt)) for fmt in ("GIF", "BMP")]
    load_calls = 0
    orig_load = Image.Image.load

    def spy_load(self):
        nonlocal load_calls
        load_calls += 1
        return orig_load(self)

    monkeypatch.setattr(Image.Image, "load", spy_load)
    for fmt, buf in payloads:
        response = client.post(
            "/predict",
            files={"image": ("disguised.jpg", buf, "image/jpeg")},
        )
        assert response.status_code == 400, (fmt, response.status_code, response.text)
    assert load_calls == 0


def test_predict_rejects_corrupt_image_even_with_valid_text(client):
    response = client.post(
        "/predict",
        data={"text_report": "Flood water rising quickly near bridge"},
        files={"image": ("corrupt.jpg", io.BytesIO(b"corrupt"), "image/jpeg")},
    )
    assert response.status_code == 400


def test_validate_uploaded_image_bounds_read_and_resets_pointer():
    import asyncio
    from fastapi import HTTPException
    from starlette.datastructures import Headers, UploadFile
    from app.core.config import settings
    from app.utils.file_upload import validate_uploaded_image

    class SpyUploadFile(UploadFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.read_sizes = []

        async def read(self, size: int = -1) -> bytes:
            self.read_sizes.append(size)
            return await super().read(size)

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    valid_jpeg = create_dummy_image_bytes("JPEG").getvalue()
    valid_stream = io.BytesIO(valid_jpeg)
    valid_stream.seek(12)  # Simulate pre-advanced file pointer
    up_ok = SpyUploadFile(file=valid_stream, filename="ok.jpg", headers=Headers({"content-type": "image/jpeg"}))
    ext, data = asyncio.run(validate_uploaded_image(up_ok))
    assert ext == ".jpg" and data == valid_jpeg
    assert up_ok.read_sizes == [max_bytes + 1]
    assert valid_stream.tell() == 0

    bad_stream = io.BytesIO(b"not-an-image")
    bad_stream.seek(5)
    up_bad = SpyUploadFile(file=bad_stream, filename="bad.jpg", headers=Headers({"content-type": "image/jpeg"}))
    with pytest.raises(HTTPException) as bad_exc:
        asyncio.run(validate_uploaded_image(up_bad))
    assert bad_exc.value.status_code == 400
    assert up_bad.read_sizes == [max_bytes + 1]
    assert bad_stream.tell() == 0

    big_stream = io.BytesIO(b"0" * (max_bytes + 1))
    up_big = SpyUploadFile(file=big_stream, filename="big.jpg", headers=Headers({"content-type": "image/jpeg"}))
    with pytest.raises(HTTPException) as big_exc:
        asyncio.run(validate_uploaded_image(up_big))
    assert big_exc.value.status_code == 413
    assert up_big.read_sizes == [max_bytes + 1]
    assert big_stream.tell() == 0


def test_predict_cleans_temp_file_on_success_503_error_and_write_failure(client, monkeypatch):
    import os
    import tempfile
    from fastapi import HTTPException
    from app.main import app
    from app.services.ml_service import PredictionService, get_prediction_service

    created_paths = []
    real_ntf = tempfile.NamedTemporaryFile

    def track_ntf(*args, **kwargs):
        f = real_ntf(*args, **kwargs)
        created_paths.append(f.name)
        return f

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", track_ntf)

    # 1. Success path
    resp_ok = client.post(
        "/predict",
        files={"image": ("ok.jpg", create_dummy_image_bytes("JPEG"), "image/jpeg")},
    )
    assert resp_ok.status_code == 200
    assert len(created_paths) == 1 and not os.path.exists(created_paths[-1])

    # 2. HTTPException(503) model unavailable preserved & temp file cleaned
    class UnavailablePredictor:
        def predict(self, image_input=None, text_report=None):
            raise HTTPException(status_code=503, detail="Image model unavailable")

    prev = app.dependency_overrides.get(get_prediction_service)
    try:
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(UnavailablePredictor())
        resp_503 = client.post(
            "/predict",
            files={"image": ("ok.jpg", create_dummy_image_bytes("JPEG"), "image/jpeg")},
        )
        assert resp_503.status_code == 503
        assert resp_503.json()["detail"] == "Image model unavailable"
        assert len(created_paths) == 2 and not os.path.exists(created_paths[-1])

        # 3. Unexpected RuntimeError propagates as 500 & temp file cleaned
        class ExplodingPredictor:
            def predict(self, image_input=None, text_report=None):
                raise RuntimeError("boom")

        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(ExplodingPredictor())
        from fastapi.testclient import TestClient

        with TestClient(app, raise_server_exceptions=False) as err_client:
            resp_500 = err_client.post(
                "/predict",
                files={"image": ("ok.jpg", create_dummy_image_bytes("JPEG"), "image/jpeg")},
            )
            assert resp_500.status_code == 500
            assert len(created_paths) == 3 and not os.path.exists(created_paths[-1])
    finally:
        if prev is not None:
            app.dependency_overrides[get_prediction_service] = prev
        else:
            app.dependency_overrides.pop(get_prediction_service, None)

    # 4. Write failure (e.g., disk full) still unlinks the created temp file
    class FailingWriteFile:
        def __init__(self, f):
            self._f = f
            self.name = f.name

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._f.close()

        def write(self, data):
            raise OSError("disk full")

    def failing_ntf(*args, **kwargs):
        f = real_ntf(*args, **kwargs)
        created_paths.append(f.name)
        return FailingWriteFile(f)

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", failing_ntf)
    from fastapi.testclient import TestClient

    with TestClient(app, raise_server_exceptions=False) as err_client:
        resp_write = err_client.post(
            "/predict",
            files={"image": ("ok.jpg", create_dummy_image_bytes("JPEG"), "image/jpeg")},
        )
        assert resp_write.status_code == 500
        assert len(created_paths) == 4 and not os.path.exists(created_paths[-1])


def test_incidents_validates_image_upload_formats_and_errors(client, tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    base_data = {"description": "Upload validation probe", "latitude": "28.61", "longitude": "77.20"}

    # Valid PNG and WEBP succeed and persist files
    for fname, fmt, mime in [("ok.png", "PNG", "image/png"), ("ok.webp", "WEBP", "image/webp")]:
        res = client.post(
            "/incidents",
            data=base_data,
            files={"image": (fname, create_dummy_image_bytes(fmt), mime)},
        )
        assert res.status_code == 201, (fname, res.status_code, res.text)
    saved_count = len(list(tmp_path.iterdir()))
    assert saved_count == 2

    # Mismatched MIME -> 400, no extra file written
    res_mime = client.post(
        "/incidents",
        data=base_data,
        files={"image": ("bad.jpg", create_dummy_image_bytes("PNG"), "image/png")},
    )
    assert res_mime.status_code == 400
    assert len(list(tmp_path.iterdir())) == saved_count

    # Oversized -> 413, no extra file written
    oversized = b"0" * (settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 1)
    res_big = client.post(
        "/incidents",
        data=base_data,
        files={"image": ("big.jpg", io.BytesIO(oversized), "image/jpeg")},
    )
    assert res_big.status_code == 413
    assert len(list(tmp_path.iterdir())) == saved_count
