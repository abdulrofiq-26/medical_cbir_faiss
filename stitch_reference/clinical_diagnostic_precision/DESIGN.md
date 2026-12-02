---
name: Clinical Diagnostic Precision
colors:
  surface: '#f8f9ff'
  surface-dim: '#cbdbf5'
  surface-bright: '#f8f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#eff4ff'
  surface-container: '#e5eeff'
  surface-container-high: '#dce9ff'
  surface-container-highest: '#d3e4fe'
  on-surface: '#0b1c30'
  on-surface-variant: '#3d4947'
  inverse-surface: '#213145'
  inverse-on-surface: '#eaf1ff'
  outline: '#6d7a77'
  outline-variant: '#bcc9c6'
  surface-tint: '#006a61'
  primary: '#00685f'
  on-primary: '#ffffff'
  primary-container: '#008378'
  on-primary-container: '#f4fffc'
  inverse-primary: '#6bd8cb'
  secondary: '#006c49'
  on-secondary: '#ffffff'
  secondary-container: '#6cf8bb'
  on-secondary-container: '#00714d'
  tertiary: '#ba0035'
  on-tertiary: '#ffffff'
  tertiary-container: '#e21e49'
  on-tertiary-container: '#fffbff'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#89f5e7'
  primary-fixed-dim: '#6bd8cb'
  on-primary-fixed: '#00201d'
  on-primary-fixed-variant: '#005049'
  secondary-fixed: '#6ffbbe'
  secondary-fixed-dim: '#4edea3'
  on-secondary-fixed: '#002113'
  on-secondary-fixed-variant: '#005236'
  tertiary-fixed: '#ffdada'
  tertiary-fixed-dim: '#ffb3b6'
  on-tertiary-fixed: '#40000c'
  on-tertiary-fixed-variant: '#920028'
  background: '#f8f9ff'
  on-background: '#0b1c30'
  surface-variant: '#d3e4fe'
typography:
  headline-xl:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.015em
  headline-md:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '600'
    lineHeight: 26px
    letterSpacing: -0.01em
  body-lg:
    fontFamily: Inter
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 24px
    letterSpacing: 0em
  body-md:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 20px
    letterSpacing: 0em
  body-sm:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '400'
    lineHeight: 16px
    letterSpacing: 0.01em
  label-lg:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.04em
  label-md:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0.02em
  mono-metric-lg:
    fontFamily: JetBrains Mono
    fontSize: 20px
    fontWeight: '500'
    lineHeight: 24px
    letterSpacing: -0.02em
  mono-metric-md:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0em
  mono-metric-sm:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '400'
    lineHeight: 14px
    letterSpacing: 0.02em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  margin: 1.5rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1.25rem
  space-xl: 2rem
---

## Brand & Style

This design system delivers an uncompromising, ultra-clean clinical aesthetic engineered specifically for high-throughput mammography and Content-Based Image Retrieval (CBIR). Stripping away visual noise, it prioritizes immediate scanability, zero cognitive friction, and ergonomic stability over prolonged diagnostic sessions.

The design language balances two critical working states:
- **Airy, Clinical Workspace:** An expansive, slate-tinted canvas with pure-white structural containers and whisper-weight 1px dividers to organize retrieval queries, metadata, and statistical distributions.
- **Deep Darkness for Radiographic Integrity:** Immersive, pitch-adjacent (#0B1120) viewing environments that isolate high-bit-depth mammograms, microcalcification heatmaps, and similarity vectors without glare or competing color temperatures.

Targeted at fellowship-trained breast imaging radiologists, clinical researchers, and oncology specialists, the interface feels authoritative, sterile, surgical, and quiet.

## Colors

The palette establishes an absolute clinical hierarchy where color is strictly semantic and never decorative.

### Surface System
- **Canvas Base:** `#F8FAFC` (Slate 50) provides an anti-glare, hygienic backdrop that prevents eye strain across multi-monitor clinical workstations.
- **Elevated Diagnostic Surfaces:** `#FFFFFF` pure white delivers crisp contrast for structured metadata, similarity metrics, and filter panels.
- **Radiology Viewer Housing:** `#0B1120` (Dark Slate / Near Pitch) isolates DICOM slices, CBIR ROI selections, and inverted grayscale renders, standardizing luminescent contrast for tissue density assessment.
- **Surface Borders:** `#E2E8F0` defines all panel divisions with 1px surgical borders.

### Accents & Categorical Triaging
- **Primary Teal (`#0D9488`):** Applied exclusively to active tools, query vectors, similarity index highlights, and active ROI selection reticles.
- **Normal / Healthy (`#10B981`):** Diagnostic classification for BI-RADS 1 & 2 categories, verified negative priors, and benign tissue patterns.
- **Indeterminate / Follow-up (`#F59E0B`):** BI-RADS 3 findings, short-interval follow-ups, and intermediate similarity score bands.
- **Suspicious / Malignant (`#E11D48`):** BI-RADS 4 & 5 findings, high-probability malignancy alerts, and primary biopsy-confirmed CBIR reference cases.
- **Technical Readouts (`#64748B`):** Neutralized mid-tone slate for filenames, coordinates, latency timestamps, and non-actionable image metadata.

## Typography

The typographic hierarchy enforces a strict bifurcated system:
1. **Inter for Human Language & Controls:** All navigation items, tool labels, patient profile tags, structural headlines, and dialog messages rely on Inter. It provides optical neutrality and legible micro-details at 11px and 12px.
2. **JetBrains Mono for Computational Metrics:** DICOM UID strings, slice depth coordinates (Z-stack positions), cosine similarity coefficients, Euclidean vector distances, retrieval latency, and pixel resolution arrays are rendered exclusively in JetBrains Mono. This eliminates glyph ambiguity (e.g., `0` vs `O`, `1` vs `l`) during rapid inspection.

### Rules of Usage
- **Case Formatting:** Use uppercase tracking (`letterSpacing: 0.04em`) for `label-lg` table headers and status tags.
- **Tabular Figures:** Always enable tabular numerals (`font-feature-settings: "tnum"`) across both fonts to guarantee vertical alignment of numeric data columns during real-time retrieval updates.

## Layout & Spacing

Designed primarily for standard 4K/5K diagnostic displays (e.g., Barco, EIZO medical monitors), this layout follows a fixed multi-pane workspace that ensures the mammogram viewports maintain their aspect ratio without shifting during content updates.

### Workspace Shell
- **Primary Anatomy:** A three-column workstation model:
  - **Left Utility Sidebar (320px fixed):** Query input, ROI crop parameters, deep feature extractor models, and similarity thresholds.
  - **Center Diagnostic Stage (Fluid):** Side-by-side comparative viewer split between Query Viewport (Left) and Retrieved Match (Right) encased in `#0B1120` backdrops.
  - **Right Triage Rail (380px fixed):** Ranked CBIR gallery with interactive cosine similarity ranking cards, BI-RADS outcome distribution histograms, and pathology confirmation cards.
- **Rhythm:** Spacing follows a 4px sub-grid with an 8px base rhythm. Dense layout gaps (`space-xs` and `space-sm`) are used within viewer toolbars and data matrices, while expansive exterior spacing (`space-lg` and `space-xl`) isolates discrete workflow regions.

## Elevation & Depth

This system intentionally rejects heavy diffuse dropshadows, neomorphism, and layered blur effects to prevent false optical artifacts that could mimic breast tissue microdensities or architectural distortions on screen.

### Depth Mechanisms
1. **Low-Contrast Structural Borders:** Depth is generated through hairline strokes (`1px solid #E2E8F0`). Containers feel slotted into a precision instrument chassis rather than floating.
2. **Surface Luminance Shifts:** Interactive states are conveyed through direct background adjustments (e.g., `#FFFFFF` shifting to `#F1F5F9` on hover) rather than elevation lifts.
3. **Contrast Cavities:** The `#0B1120` image viewing zone acts as an optical well, receding into the page to prioritize DICOM dynamic range, while control headers and readouts reside flush above it.
4. **Transient Flyouts & Modals:** Only system-level overlays (such as diagnostic confirmation modals or vector projection settings) utilize a shadow: a crisp, calibrated `0 4px 16px -2px rgba(15, 23, 42, 0.08)` paired with an explicit `1px solid #CBD5E1` containment border.

## Shapes

The interface utilizes a disciplined, restrained soft curvature (`roundedness: 1` / `0.25rem` base).

- **Base Components:** Buttons, inputs, filter chips, and image tags use `0.25rem` (4px). This maintains crisp clinical edges that align precisely with DICOM grid overlays and visual alignment crosshairs.
- **Card Containers & Dark Viewports:** Outer panels use `0.5rem` (`rounded-lg` / 8px) with internal children clipping precisely to prevent overlapping edges.
- **Diagnostic Badges:** Status indicators use `0.25rem` or full pill (`rounded-full`) solely when enclosing single-glyph status lights or single-character BI-RADS categorizations.

## Components

### 1. Radiology Viewports & DICOM Canvas Containers
- Encased in `#0B1120`. Must feature a top HUD bar displaying window level (WL/WW), zoom magnification (`x1.0`, `x2.5`), orientation indicators (L-CC, L-MLO, R-CC, R-MLO), and acquisition slice timestamp in `mono-metric-sm` (`#94A3B8`).
- Active ROI boxes are rendered with a 1.5px dashed border in `#0D9488` with corner handles measuring 6px × 6px.

### 2. Similarity Metric Cards (CBIR Gallery Items)
- **Container:** Pure `#FFFFFF` background, `1px solid #E2E8F0` border, `0.5rem` radius.
- **Selected State:** Border color upgrades to `#0D9488` (2px solid) with a subtle inner tint of `rgba(13, 148, 136, 0.03)`.
- **Top Row:** Thumbnail comparison with match rank `#01`, `#02`, etc., and primary similarity coefficient displayed via `mono-metric-md` in bold `#0D9488`.
- **Diagnostic Pill:** Displaying classification tags:
  - *Normal:* `#10B981` text, `rgba(16, 185, 129, 0.1)` fill, `1px solid rgba(16, 185, 129, 0.2)`.
  - *Benign:* `#0D9488` text, `rgba(13, 148, 136, 0.1)` fill, `1px solid rgba(13, 148, 136, 0.2)`.
  - *Suspicious / Malignant:* `#E11D48` text, `rgba(225, 29, 72, 0.1)` fill, `1px solid rgba(225, 29, 72, 0.2)`.

### 3. Action Buttons
- **Primary Action (Run CBIR Search, Confirm Findings):** Solid `#0D9488` background, `#FFFFFF` text, `0.25rem` border radius, font `Inter` 12px weight 600. Hover: `#0F766E`. Active: `#115E59`.
- **Secondary / Tool Toggle (Pan, Zoom, Invert, Measure):** Pure `#FFFFFF` surface, `1px solid #E2E8F0`, `#334155` text. Hover: `#F8FAFC` surface with `#0F172A` text. Active state indicated by `#0D9488` border and light teal background tint.

### 4. Input Fields & Precision Sliders
- **Search & Threshold Fields:** Background `#FFFFFF`, `1px solid #E2E8F0`, `space-sm` vertical padding, `space-md` horizontal padding. Text in `Inter` 13px. Focus ring: `1px solid #0D9488` with no outer glow.
- **Distance Metric Sliders (Cosine / Euclidean Thresholds):** Track height 4px in `#E2E8F0`, filled range in `#0D9488`, handle is an 8px × 16px vertical bar in `#0F766E` with sharp corners to allow accurate visual alignment against tick marks.

### 5. Data Tables & Pathology Logs
- Alternating row styling is avoided; rows are separated by `1px solid #F1F5F9`.
- Headers are set in uppercase `label-lg` with `#64748B` text color.
- Latency, vector lengths, patient study IDs, and pixel densities default strictly to `JetBrains Mono`.