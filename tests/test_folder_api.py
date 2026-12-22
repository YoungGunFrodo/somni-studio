"""Somni's folder in the UI (api/routes/folder.py): listed, served read-only and inert, nothing outside it."""
from fastapi.testclient import TestClient

from somni_studio.api.app import create_app

from .fakes import FakeProvider, factory
from .helpers import HomeTestCase


class FolderApiTest(HomeTestCase):
    def setUp(self):
        super().setUp()
        FakeProvider.instances.clear()
        self.client = TestClient(create_app(self.settings, self.root / "studio.json", provider_factory=factory(),
                                            data_dir=self.root / "data"))
        self.client.__enter__()
        self.folder = self.home / "workspace"

    def tearDown(self):
        self.client.__exit__(None, None, None)
        super().tearDown()

    def test_lists_and_serves_what_it_made(self):
        self.assertEqual(self.client.get("/api/folder").json()["files"], [])
        (self.folder / "drawings").mkdir(parents=True)
        (self.folder / "drawings" / "sun.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
        (self.folder / "page.html").write_text("<script>fetch('/api/sleep',{method:'POST'})</script>")
        files = {f["path"] for f in self.client.get("/api/folder").json()["files"]}
        self.assertEqual(files, {"drawings/sun.svg", "page.html"})
        r = self.client.get("/api/folder/file", params={"path": "drawings/sun.svg"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("image/svg", r.headers["content-type"])
        page = self.client.get("/api/folder/file", params={"path": "page.html"})
        self.assertTrue(page.headers["content-security-policy"].startswith("sandbox"))

    def test_nothing_outside_its_folder(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.home / "secret.txt").write_text("no")
        for path in ("../secret.txt", "..\\secret.txt", str(self.home / "secret.txt"), "", "."):
            self.assertEqual(self.client.get("/api/folder/file", params={"path": path}).status_code, 404, path)
