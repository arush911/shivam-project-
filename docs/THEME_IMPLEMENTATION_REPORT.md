# Theme System Implementation Report (Light Mode / Dark Mode)

**Base Checkpoint:** `phase-r4-final-evaluation` (`20326cdc6ee79ab0c5f4133381b40d806bd3e8e9`)  
**Target Tag:** `feature-application-theme-switcher`  
**Constraint Check:** Zero modifications to backend document processing, OCR, extraction, Knowledge Graph, QA, reasoning, or evaluation logic. Zero external CSS/JS libraries, NLP, RAG, or LLM APIs added.

---

## 1. Files Modified & Added

- `frontend/index.html`:
  - Added synchronous `<head>` inline bootstrap script reading `localStorage.getItem("symbolic_dqa_theme")` (`"dark"` vs default `"light"`) and applying `document.documentElement.setAttribute("data-theme", theme)` before stylesheet application to avoid unstyled Light-to-Dark flash on refresh.
  - Added accessible `#themeToggleBtn` (sun/moon inline SVG + visible `Light`/`Dark` label + dynamic `aria-label`, `aria-pressed`, and `title`) inside `.topbar-right` alongside `#topDeviceChip` and `#topModelChip`.
  - Updated asset cache-busters to `?v=2.5`.
- `frontend/styles.css`:
  - Centralized all Light Mode (`:root`) and Dark Mode (`:root[data-theme="dark"]`) design tokens including `color-scheme`, surfaces, tables, status tags/notices, focus rings, input/file-picker styling, and Knowledge Graph SVG variables.
  - Replaced legacy hardcoded component colors (`.sidebar`, `.nav-item:hover`, `.clean-table thead th`, `.clean-table tbody tr:hover`, `.tag-neutral`, `.svg-frame`, `.preview-frame`, `.region-thumb`, `.prob-bar-bg`, `.btn-primary`, `.seg-btn.active`) with CSS variables.
  - Added `.theme-toggle`, `.matrix-diag`, `:focus-visible` outlines, and `input[type="file"]::file-selector-button` rules.
- `frontend/app.js`:
  - Added `THEME_STORAGE_KEY = "symbolic_dqa_theme"`, `getSavedTheme()`, `getActiveTheme()`, `applyTheme(theme, persist)`, `toggleTheme()`, and `initTheme()`.
  - Converted hardcoded colors inside `loadGraph()`, `renderGraph()`, and `renderExperimentB()` (confusion matrix diagonal cells) to theme CSS custom properties (`var(--graph-*)`, `var(--err-fg)`, `var(--ink-muted)`, and `.matrix-diag`).
  - Styled `"Relevant passage (Tentative)"` in `statusTagHtml()` with `.tag-warn`.
- `tests/test_frontend_repair.py`: Updated cache-buster assertion to `?v=2.5`.
- `tests/test_theme_system.py`: Added 4 automated tests covering startup script & toggle markup, central CSS light/dark token coverage, theme-aware dynamic renderers, and Node VM tests of `initTheme`/`toggleTheme`/`localStorage` persistence across simulated reloads.

---

## 2. Central Theme Variables (`frontend/styles.css`)

| Token | Light Mode (`:root`) | Dark Mode (`:root[data-theme="dark"]`) | Purpose |
|---|---|---|---|
| `--bg` | `#f6f5f1` | `#111827` | Main application background |
| `--sidebar-bg` | `#f0eee9` | `#0b1220` | Left navigation sidebar |
| `--sidebar-hover` | `#e7e4dc` | `#172033` | Sidebar item hover state |
| `--topbar-bg` | `#ffffff` | `#111827` | Sticky header surface |
| `--surface` | `#ffffff` | `#1f2937` | Cards, panels, inputs, buttons |
| `--surface-subtle` | `#faf9f6` | `#273449` | Evidence cards, trace boxes, code boxes, chips |
| `--table-head-bg` | `#f4f2ec` | `#273449` | Sticky table headers & neutral tags |
| `--table-row-hover` | `#faf9f5` | `#243044` | Table row hover highlight |
| `--svg-bg` / `--preview-bg` | `#fcfcfa` / `#faf9f5` | `#162032` | Knowledge Graph frame & Visual preview canvas |
| `--thumb-bg` | `#ffffff` | `#f3f4f6` | Paper-toned backing for dark-ink region crops |
| `--bar-track` | `#e5e2da` | `#334155` | Confidence probability bar track |
| `--ink` / `--ink-secondary` / `--ink-muted` | `#1c1917` / `#57534e` / `#78716c` | `#f3f4f6` / `#cbd5e1` / `#9ca3af` | Primary, secondary, and muted typography |
| `--accent` / `--accent-btn` | `#1e3a5f` | `#60a5fa` / `#2563eb` | Accent highlights vs high-contrast primary buttons |
| `--accent-tint` | `#eef3f8` | `#1e3a5f` | Matrix diagonal & focus ring tint |
| `--border` / `--border-strong` | `#dcd9d0` / `#c4bfb4` | `#374151` / `#4b5563` | Structural & control borders |
| `--ok-bg` / `--ok-fg` / `--ok-bd` | `#f0fdf4` / `#166534` / `#bbf7d0` | `#0d3328` / `#6ee7b7` / `#047857` | Success badges & notices |
| `--warn-bg` / `--warn-fg` / `--warn-bd` | `#fffbeb` / `#92400e` / `#fde68a` | `#3b2608` / `#fcd34d` / `#b45309` | Warning & tentative badges |
| `--err-bg` / `--err-fg` / `--err-bd` | `#fef2f2` / `#991b1b` / `#fecaca` | `#3f151b` / `#fca5a5` / `#b91c1c` | Error & abstention indicators |
| `--inf-bg` / `--inf-fg` / `--inf-bd` | `#eff6ff` / `#1e40af` / `#bfdbfe` | `#172554` / `#93c5fd` / `#1d4ed8` | Inference & passage tags |
| `--graph-*` | `#1e3a5f`, `#292524`, `#78716c`, `#b45309`, `#fcfcfa` | `#60a5fa`, `#94a3b8`, `#fbbf24`, `#f3f4f6`, `#162032` | Instant SVG node/edge/label/halo recoloring |

---

## 3. Automated Test Results

Executed `python -m unittest discover -s tests -p "test_*.py" -v`:
- **Total Tests:** `133` (`129` prior regression tests + `4` new tests in `tests/test_theme_system.py`)
- **Result:** **Ran 133 tests in 83.663s — OK** (`0` failures, `0` errors, `0` skipped).
- **JavaScript Syntax:** `node -c frontend\app.js` passed (`exit code 0`).

---

## 4. Accessibility & Limitations

- **Accessibility:** `#themeToggleBtn` exposes an explicit `aria-label`, `title`, and `aria-pressed` state; keyboard focus is visible via `:focus-visible` rings; status badges/notices pair color with explicit text labels (`Directly supported`, `Abstained`, `PASS`, `FAIL`, `Conflict`).
- **Known Scope / Visual Choices:** Document crop thumbnails (`.region-thumb`) retain a neutral near-white paper backing (`#f3f4f6`) in Dark Mode so scanned dark-on-paper page crops remain legible rather than blending into dark cards. Full-page annotated image previews naturally render scanned page ink/paper as image pixels inside dark `.preview-frame` containers.
