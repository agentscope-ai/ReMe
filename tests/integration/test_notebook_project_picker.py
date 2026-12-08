"""Opt-in browser regression for the Studio project picker, without a ReMe service or model.

Run with REME_STUDIO_UI=1 pytest tests/integration/test_notebook_project_picker.py.
Requires Studio npm dependencies, Node and Playwright Chromium. Set REME_CHROMIUM_EXECUTABLE
to use an existing Chrome executable instead of Playwright's bundled Chromium.
"""

# pylint: disable=missing-function-docstring,redefined-outer-name

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("REME_STUDIO_UI") != "1", reason="Opt-in Studio browser check")
STUDIO = Path(__file__).resolve().parents[2] / "reme_studio"
HARNESS = """
import React, {useState} from 'react';
import {createRoot} from 'react-dom/client';
import ProjectField from '../workbench/src/notebook/project-field.tsx';
window.selections = [];
function Harness() {
  const [value, setValue] = useState('default');
  return <ProjectField value={value} projects={[]} loading={false} retry={() => {}}
    disabled={false} language="zh" kind="todo" onChange={value => {
      window.selections.push(value);
      setValue(value);
    }} />;
}
createRoot(document.getElementById('root')).render(<Harness />);
"""
SERVER = """
import {createServer} from 'vite';
const server = await createServer({configFile: false, root: process.cwd(),
  esbuild: {jsx: 'automatic'},
  server: {host: '127.0.0.1', port: 0, watch: null, hmr: false}});
await server.listen();
console.log(`READY http://127.0.0.1:${server.httpServer.address().port}/${process.argv[1]}/index.html`);
process.once('SIGTERM', async () => {await server.close(); process.exit(0);});
"""


@pytest.fixture(scope="module")
def picker_browser():
    playwright = pytest.importorskip("playwright.sync_api")
    with TemporaryDirectory(prefix=".notebook-ui-", dir=STUDIO) as directory:
        entry = Path(directory)
        (entry / "index.html").write_text(
            '<div id="root"></div><script type="module" src="./harness.tsx"></script>',
            encoding="utf-8",
        )
        (entry / "harness.tsx").write_text(HARNESS, encoding="utf-8")
        with subprocess.Popen(
            ["node", "--input-type=module", "-e", SERVER, entry.name],
            cwd=STUDIO,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process:
            try:
                url = next(
                    (line.removeprefix("READY ").strip() for line in process.stdout if line.startswith("READY ")),
                    None,
                )
                assert url is not None, "Studio test server exited before becoming ready"
                with playwright.sync_playwright() as runtime:
                    executable = os.environ.get("REME_CHROMIUM_EXECUTABLE")
                    browser = runtime.chromium.launch(**({"executable_path": executable} if executable else {}))
                    try:
                        yield browser, url
                    finally:
                        browser.close()
            finally:
                process.terminate()
                process.wait(timeout=10)


@pytest.mark.parametrize("key", ["Enter", "ArrowDown", "ArrowUp", "Escape"])
@pytest.mark.parametrize("composing", [{"isComposing": True}, {"isComposing": False, "keyCode": 229}])
def test_composition_keys_leave_the_picker_open_until_normal_confirmation(picker_browser, key, composing):
    browser, url = picker_browser
    page = browser.new_page()
    page.set_default_timeout(5000)
    try:
        page.goto(url)
        page.get_by_role("button", name="项目 · 默认").click()
        field = page.get_by_role("combobox")
        field.fill("xinxiangfa")
        prevented = field.evaluate(
            """(input, options) => {
              const event = new KeyboardEvent('keydown', {bubbles: true, cancelable: true, ...options});
              input.dispatchEvent(event);
              return event.defaultPrevented;
            }""",
            {"key": key, **composing},
        )
        assert not prevented
        assert page.get_by_role("dialog").is_visible()
        assert page.evaluate("window.selections") == []
        field.fill("新想法")
        field.press("Enter")
        page.get_by_role("button", name="项目 · 新想法").wait_for()
        assert page.evaluate("window.selections") == ["新想法"]
        assert page.get_by_role("dialog").count() == 0
    finally:
        page.close()
