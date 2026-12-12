"""Automated tests for Light/Dark Mode CSS tokens, initialization, switching, persistence, and dynamic rendering."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app


class TestThemeSystem(unittest.TestCase):
    """Covers HTML/CSS theme architecture, JS state persistence, and dynamic rendering preservation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_html_startup_script_and_accessible_topbar_toggle(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.text

        # Pre-paint script reads localStorage key and sets data-theme before stylesheets apply
        self.assertIn('localStorage.getItem("symbolic_dqa_theme")', html)
        self.assertIn('document.documentElement.setAttribute("data-theme", theme)', html)
        self.assertLess(
            html.find('setAttribute("data-theme"'),
            html.find('/static/styles.css?v=2.5'),
        )

        # Topbar toggle button present alongside device & ResNet-18 chips
        self.assertIn('id="themeToggleBtn"', html)
        self.assertIn('id="themeToggleIcon"', html)
        self.assertIn('id="themeToggleLabel"', html)
        self.assertIn('aria-label="Theme: Light Mode. Switch to Dark Mode"', html)
        self.assertIn('aria-pressed="false"', html)
        self.assertIn('id="topDeviceChip"', html)
        self.assertIn('id="topModelChip"', html)

    def test_css_defines_central_light_dark_tokens_and_avoids_hardcoded_component_surfaces(self) -> None:
        css_res = self.client.get("/static/styles.css?v=2.5")
        self.assertEqual(css_res.status_code, 200)
        css = css_res.text

        self.assertIn(":root {", css)
        self.assertIn(':root[data-theme="dark"] {', css)
        self.assertIn("--bg: #111827;", css)
        self.assertIn("--sidebar-bg: #0b1220;", css)
        self.assertIn("--surface: #1f2937;", css)
        self.assertIn("--surface-subtle: #273449;", css)
        self.assertIn("--ink: #f3f4f6;", css)
        self.assertIn("--graph-halo: #162032;", css)
        self.assertIn(":focus-visible", css)
        self.assertIn(".matrix-diag", css)

        # Ensure component rules outside :root definitions do not retain old hardcoded light backgrounds
        after_tokens = css.split("* { box-sizing: border-box; }", 1)[1]
        for legacy_hex in ("#f0eee9", "#e7e4dc", "#f4f2ec", "#faf9f5", "#fcfcfa", "#e5e2da", "#162c48"):
            self.assertNotIn(legacy_hex, after_tokens, f"Found un-tokenized legacy hex {legacy_hex} in component rules")

    def test_app_js_dynamic_renderers_use_css_variables_not_hardcoded_light_colors(self) -> None:
        js_res = self.client.get("/static/app.js?v=2.5")
        self.assertEqual(js_res.status_code, 200)
        js = js_res.text

        self.assertIn("var(--graph-arrow-default)", js)
        self.assertIn("var(--graph-arrow-inferred)", js)
        self.assertIn("var(--graph-edge-default)", js)
        self.assertIn("var(--graph-edge-inferred)", js)
        self.assertIn("var(--graph-node-hub)", js)
        self.assertIn("var(--graph-label-fg)", js)
        self.assertIn("var(--graph-halo)", js)
        self.assertIn("matrix-diag", js)
        self.assertNotIn("background:#eef3f8", js)

    def test_js_theme_initialization_switching_persistence_and_dynamic_render_preservation(self) -> None:
        js_path = (PROJECT_ROOT / "frontend" / "app.js").as_posix()
        harness = f"""
const fs = require("fs");
const vm = require("vm");

const src = fs.readFileSync({json.dumps(js_path)}, "utf8");
// Extract pure theme functions without executing full DOM event listeners at file bottom
const endMarker = src.indexOf("const appState =");
const themeSrc = src.slice(0, endMarker);

function createEnv(initialStore) {{
  const store = Object.assign({{}}, initialStore || {{}});
  const attrs = {{}};
  const btnAttrs = {{}};
  const iconEl = {{ innerHTML: "" }};
  const labelEl = {{ textContent: "" }};
  const listeners = {{}};
  const btnEl = {{
    dataset: {{}},
    setAttribute: (k, v) => {{ btnAttrs[k] = String(v); }},
    getAttribute: (k) => btnAttrs[k],
    addEventListener: (ev, fn) => {{ listeners[ev] = fn; }},
    click: () => listeners.click && listeners.click(),
  }};
  const ctx = {{
    localStorage: {{
      getItem: (k) => (Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null),
      setItem: (k, v) => {{ store[k] = String(v); }},
    }},
    document: {{
      documentElement: {{
        setAttribute: (k, v) => {{ attrs[k] = String(v); }},
        getAttribute: (k) => attrs[k] || null,
      }},
      getElementById: (id) => {{
        if (id === "themeToggleBtn") return btnEl;
        if (id === "themeToggleIcon") return iconEl;
        if (id === "themeToggleLabel") return labelEl;
        return null;
      }},
    }},
    PAGE_META: {{}},
  }};
  vm.createContext(ctx);
  vm.runInContext(themeSrc, ctx);
  return {{ ctx, store, attrs, btnAttrs, iconEl, labelEl, btnEl }};
}}

// 1. Default initialization -> Light Mode
const env1 = createEnv({{}});
env1.ctx.initTheme();
if (env1.attrs["data-theme"] !== "light") throw new Error("Expected default light");
if (env1.labelEl.textContent !== "Light") throw new Error("Expected Light label");
if (env1.btnAttrs["aria-pressed"] !== "false") throw new Error("Expected aria-pressed=false");

// 2. Toggle to Dark Mode -> updates root, button, SVG moon icon, localStorage
env1.btnEl.click();
if (env1.attrs["data-theme"] !== "dark") throw new Error("Expected dark after click");
if (env1.store["symbolic_dqa_theme"] !== "dark") throw new Error("Expected dark persisted");
if (env1.labelEl.textContent !== "Dark") throw new Error("Expected Dark label");
if (env1.btnAttrs["aria-pressed"] !== "true") throw new Error("Expected aria-pressed=true");
if (!env1.iconEl.innerHTML.includes("<path d=")) throw new Error("Expected moon SVG icon");

// 3. Simulated browser refresh preserves Dark Mode from localStorage
const env2 = createEnv(env1.store);
env2.ctx.initTheme();
if (env2.attrs["data-theme"] !== "dark") throw new Error("Expected dark persisted after reload");
if (env2.labelEl.textContent !== "Dark") throw new Error("Expected Dark label after reload");

// 4. Toggle back to Light Mode + simulated refresh preserves Light Mode
env2.btnEl.click();
if (env2.attrs["data-theme"] !== "light") throw new Error("Expected light after toggle back");
if (env2.store["symbolic_dqa_theme"] !== "light") throw new Error("Expected light persisted");
if (!env2.iconEl.innerHTML.includes("<circle cx=")) throw new Error("Expected sun SVG icon");

const env3 = createEnv(env2.store);
env3.ctx.initTheme();
if (env3.attrs["data-theme"] !== "light") throw new Error("Expected light after second reload");
console.log("THEME_JS_OK");
"""
        proc = subprocess.run(
            ["node", "-e", harness],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Node theme verification failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("THEME_JS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
