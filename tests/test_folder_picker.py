import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend import folder_picker
from backend.main import app


HEADERS = {"Origin": "http://localhost:3000", "X-Manga-UI": "1"}


def test_pick_folder_returns_selected_absolute_path(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_picker, "pick_folder", lambda: str(tmp_path))
    response = TestClient(app).post("/api/system/pick-folder", headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"path": str(tmp_path)}


def test_pick_folder_cancel_preserves_client_path(monkeypatch):
    monkeypatch.setattr(folder_picker, "pick_folder", lambda: None)
    response = TestClient(app).post("/api/system/pick-folder", headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"path": None}


def test_pick_folder_requires_local_ui_origin_and_header(monkeypatch):
    monkeypatch.setattr(folder_picker, "pick_folder", lambda: "should-not-run")
    client = TestClient(app)
    for headers in (
        {"Origin": "https://example.com", "X-Manga-UI": "1"},
        {"Origin": "http://localhost:3000"},
        {"X-Manga-UI": "1"},
    ):
        response = client.post("/api/system/pick-folder", headers=headers)
        assert response.status_code == 403


def test_pick_folder_busy_and_unavailable(monkeypatch):
    client = TestClient(app)
    for exception, status in (
        (folder_picker.FolderPickerBusy(), 409),
        (folder_picker.FolderPickerUnavailable("No desktop"), 503),
    ):
        def raise_error():
            raise exception

        monkeypatch.setattr(folder_picker, "pick_folder", raise_error)
        response = client.post("/api/system/pick-folder", headers=HEADERS)
        assert response.status_code == status


def test_picker_rejects_parallel_requests_and_releases_lock(monkeypatch):
    monkeypatch.setattr(folder_picker.platform, "system", lambda: "Windows")
    monkeypatch.setattr(folder_picker, "_open_native_dialog", lambda: None)
    assert folder_picker._dialog_lock.acquire(blocking=False)
    try:
        try:
            folder_picker.pick_folder()
        except folder_picker.FolderPickerBusy:
            pass
        else:
            raise AssertionError("parallel dialog was allowed")
    finally:
        folder_picker._dialog_lock.release()
    assert folder_picker.pick_folder() is None


def test_picker_rejects_non_windows(monkeypatch):
    monkeypatch.setattr(folder_picker.platform, "system", lambda: "Linux")
    try:
        folder_picker.pick_folder()
    except folder_picker.FolderPickerUnavailable:
        pass
    else:
        raise AssertionError("headless picker was allowed")



def test_native_dialog_returns_resolved_folder_and_destroys_root(monkeypatch, tmp_path):
    calls = []

    class FakeRoot:
        def withdraw(self):
            calls.append("withdraw")

        def attributes(self, *args):
            calls.append(args)

        def update(self):
            calls.append("update")

        def destroy(self):
            calls.append("destroy")

    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(
        Tk=FakeRoot,
        filedialog=SimpleNamespace(askdirectory=lambda **kwargs: str(tmp_path)),
    ))
    assert folder_picker._open_native_dialog() == str(tmp_path.resolve())
    assert calls == ["withdraw", ("-topmost", True), "update", "destroy"]


def test_native_dialog_cancel_destroys_root(monkeypatch):
    destroyed = []

    class FakeRoot:
        def withdraw(self):
            pass

        def attributes(self, *args):
            pass

        def update(self):
            pass

        def destroy(self):
            destroyed.append(True)

    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(
        Tk=FakeRoot,
        filedialog=SimpleNamespace(askdirectory=lambda **kwargs: ""),
    ))
    assert folder_picker._open_native_dialog() is None
    assert destroyed == [True]


def test_picker_passes_current_folder_as_initialdir(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_picker.platform, "system", lambda: "Windows")
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    seen = []
    monkeypatch.setattr(folder_picker, "_open_native_dialog", lambda initialdir: seen.append(initialdir) or str(chosen))

    assert folder_picker.pick_folder(str(tmp_path)) == str(chosen)
    assert seen == [str(tmp_path)]
    assert folder_picker._initial_folder(None) == str(chosen)


def test_picker_api_accepts_current_path_without_weakening_origin_guard(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(folder_picker, "pick_folder", lambda current_path=None: seen.append(current_path) or None)
    client = TestClient(app)
    result = client.post("/api/system/pick-folder", json={"current_path": str(tmp_path)}, headers=HEADERS)
    assert result.status_code == 200
    assert seen == [str(tmp_path)]
    blocked = client.post("/api/system/pick-folder", json={"current_path": str(tmp_path)}, headers={"Origin": "https://evil.example", "X-Manga-UI": "1"})
    assert blocked.status_code == 403
    assert seen == [str(tmp_path)]
