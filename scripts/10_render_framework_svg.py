#!/usr/bin/env python3
"""
Visual-first, low-text Nature/Biology-grade vector schematic for MS-DiffNet
(framework.svg -> framework.html -> Chrome headless -> pure vector framework.pdf).
Balanced 2x2 editorial grid (980 x 560 px) designed to stay razor-sharp and
immediately legible at MDPI column width (~13.8 cm): >70% graphics, <30% crisp labels.
"""
import os, subprocess

OUT_DIR = os.environ.get("MSDIFFNET_OUT_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets"))
os.makedirs(OUT_DIR, exist_ok=True)


def fc_matrix_svg(x0, y0, cell=7.8, palette="teal"):
    """Crisp 5x5 symmetric functional connectivity heatmap."""
    mat = [
        [1.0, 0.72, 0.25, -0.35, 0.55],
        [0.72, 1.0, 0.60, -0.15, 0.30],
        [0.25, 0.60, 1.0, 0.45, -0.40],
        [-0.35, -0.15, 0.45, 1.0, 0.68],
        [0.55, 0.30, -0.40, 0.68, 1.0],
    ] if palette == "teal" else [
        [1.0, 0.56, 0.14, -0.42, 0.35],
        [0.56, 1.0, 0.48, -0.22, 0.18],
        [0.14, 0.48, 1.0, 0.64, -0.35],
        [-0.42, -0.22, 0.64, 1.0, 0.52],
        [0.35, 0.18, -0.35, 0.52, 1.0],
    ]

    def col(v):
        if palette == "teal":
            if v >= 0.85: return "#0F5C66"
            if v >= 0.55: return "#2B7A88"
            if v >= 0.20: return "#79B7C1"
            if v >= -0.20: return "#E3F0F2"
            return "#C68B61"
        else:
            if v >= 0.85: return "#8C4A22"
            if v >= 0.50: return "#C27A48"
            if v >= 0.15: return "#E6BC99"
            if v >= -0.20: return "#F5EDE6"
            return "#5989A6"

    parts = [f'<g transform="translate({x0},{y0})">']
    for r in range(5):
        for c in range(5):
            parts.append(
                f'<rect x="{c*cell:.1f}" y="{r*cell:.1f}" width="{cell-1.0:.1f}" '
                f'height="{cell-1.0:.1f}" rx="1.2" fill="{col(mat[r][c])}"/>'
            )
    sz = 5 * cell
    parts.append(
        f'<rect x="-1.6" y="-1.6" width="{sz+2.2:.1f}" height="{sz+2.2:.1f}" '
        f'rx="3" fill="none" stroke="#94A3B8" stroke-width="0.9"/>'
    )
    parts.append("</g>")
    return "\n".join(parts)


def hospital_icon_svg(x, y, label, ratio_mdd=0.5, accent="#2B7382"):
    """Clean editorial hospital glyph with HC/MDD prevalence bar."""
    w_mdd = 32.0 * ratio_mdd
    w_hc = 32.0 - w_mdd
    return f'''
    <g transform="translate({x},{y})">
      <rect x="0" y="7" width="32" height="25" rx="3.2" fill="#FFFFFF" stroke="{accent}" stroke-width="1.2"/>
      <rect x="9" y="0" width="14" height="8" rx="1.6" fill="#FFFFFF" stroke="{accent}" stroke-width="1.2"/>
      <line x1="16" y1="2.0" x2="16" y2="6.0" stroke="#C85A3F" stroke-width="1.5" stroke-linecap="round"/>
      <line x1="14" y1="4.0" x2="18" y2="4.0" stroke="#C85A3F" stroke-width="1.5" stroke-linecap="round"/>
      <rect x="4.5" y="12" width="5.2" height="4.8" rx="0.8" fill="#DCECEF"/>
      <rect x="13.4" y="12" width="5.2" height="4.8" rx="0.8" fill="#DCECEF"/>
      <rect x="22.3" y="12" width="5.2" height="4.8" rx="0.8" fill="#DCECEF"/>
      <rect x="12.5" y="21.5" width="7" height="10.5" rx="1.1" fill="#E2E8F0"/>
      <rect x="0" y="36" width="{w_hc:.1f}" height="5.0" rx="1.4" fill="#4A7A9C"/>
      <rect x="{w_hc:.1f}" y="36" width="{w_mdd:.1f}" height="5.0" rx="1.4" fill="#C85A3F"/>
      <text x="16" y="52.5" text-anchor="middle" class="lbl-sm" font-weight="700">{label}</text>
    </g>'''


def mini_brain_parcellation_svg(x, y):
    """Stylized clean vector brain silhouette with multi-atlas cortical parcels."""
    return f'''
    <g transform="translate({x},{y})">
      <!-- Subtle stacked atlas shadow cards behind brain -->
      <rect x="10" y="-6" width="66" height="58" rx="8" fill="#EBF4F5" stroke="#B6D6D9" stroke-width="0.9"/>
      <rect x="5" y="-3" width="66" height="58" rx="8" fill="#F3F8F9" stroke="#9FC5CC" stroke-width="0.9"/>
      <rect x="0" y="0" width="66" height="58" rx="8" fill="#FFFFFF" stroke="#2B7382" stroke-width="1.15"/>
      <!-- Brain lateral profile silhouette -->
      <path d="M 16 39 C 10 37 8 29 11 22 C 13 15 20 10 29 9 C 38 8 47 11 52 17 C 57 22 57 31 53 36 C 49 40 44 41 40 40 C 37 44 33 46 28 45 C 24 44 21 41 16 39 Z"
            fill="#E6F4F3" stroke="#0F5C66" stroke-width="1.35"/>
      <!-- Colored cortical parcellation regions inside brain -->
      <path d="M 12 24 C 15 16 22 11 30 10 L 31 24 Z" fill="#2B7382" fill-opacity="0.32" stroke="#0F5C66" stroke-width="0.7"/>
      <path d="M 30 10 C 39 10 47 13 51 20 L 38 26 L 31 24 Z" fill="#4A7A9C" fill-opacity="0.32" stroke="#0F5C66" stroke-width="0.7"/>
      <path d="M 12 24 L 31 24 L 28 38 C 19 38 11 33 12 24 Z" fill="#B86B35" fill-opacity="0.28" stroke="#0F5C66" stroke-width="0.7"/>
      <path d="M 31 24 L 38 26 L 51 20 C 55 26 54 34 48 38 L 38 39 L 28 38 Z" fill="#0F766E" fill-opacity="0.25" stroke="#0F5C66" stroke-width="0.7"/>
      <!-- Cerebellum curve -->
      <path d="M 38 39 C 43 39 48 41 46 46 C 43 49 36 48 34 44 Z" fill="#CBD5E1" stroke="#0F5C66" stroke-width="1.0"/>
    </g>'''


def dorsal_connectome_brain_svg(x, y):
    """Clean stylized dorsal glass-brain outline with glowing MDD-HC connectome edges."""
    return f'''
    <g transform="translate({x},{y})">
      <!-- Left & Right hemisphere dorsal outlines -->
      <path d="M 48 6 C 28 6 12 22 10 44 C 8 66 20 86 38 92 C 44 94 48 90 48 84 L 48 6 Z"
            fill="#F8FBFC" stroke="#475569" stroke-width="1.25"/>
      <path d="M 52 6 C 72 6 88 22 90 44 C 92 66 80 86 62 92 C 56 94 52 90 52 84 L 52 6 Z"
            fill="#F8FBFC" stroke="#475569" stroke-width="1.25"/>
      <!-- Subtle cortical sulci -->
      <path d="M 22 30 Q 33 34 42 28" fill="none" stroke="#CBD5E1" stroke-width="0.9"/>
      <path d="M 78 30 Q 67 34 58 28" fill="none" stroke="#CBD5E1" stroke-width="0.9"/>
      <path d="M 18 58 Q 32 54 42 62" fill="none" stroke="#CBD5E1" stroke-width="0.9"/>
      <path d="M 82 58 Q 68 54 58 62" fill="none" stroke="#CBD5E1" stroke-width="0.9"/>
      <!-- Hypo-connected edges in MDD (steel blue) -->
      <line x1="34" y1="24" x2="66" y2="26" stroke="#3D6B8E" stroke-width="2.1" stroke-linecap="round"/>
      <line x1="26" y1="36" x2="36" y2="70" stroke="#3D6B8E" stroke-width="2.1" stroke-linecap="round"/>
      <line x1="36" y1="70" x2="64" y2="70" stroke="#3D6B8E" stroke-width="1.9" stroke-linecap="round"/>
      <line x1="26" y1="36" x2="68" y2="52" stroke="#3D6B8E" stroke-width="1.6" stroke-linecap="round" opacity="0.8"/>
      <!-- Hyper-connected edges in MDD (warm sienna) -->
      <line x1="34" y1="24" x2="64" y2="70" stroke="#B86B35" stroke-width="2.0" stroke-linecap="round"/>
      <line x1="66" y1="26" x2="72" y2="62" stroke="#B86B35" stroke-width="1.8" stroke-linecap="round"/>
      <!-- ROI nodes -->
      <circle cx="34" cy="24" r="4.0" fill="#0F5C66" stroke="#FFFFFF" stroke-width="1.0"/>
      <circle cx="66" cy="26" r="4.0" fill="#2B7382" stroke="#FFFFFF" stroke-width="1.0"/>
      <circle cx="26" cy="36" r="3.6" fill="#C85A3F" stroke="#FFFFFF" stroke-width="1.0"/>
      <circle cx="68" cy="52" r="3.6" fill="#4A7A9C" stroke="#FFFFFF" stroke-width="1.0"/>
      <circle cx="36" cy="70" r="4.2" fill="#0F5C66" stroke="#FFFFFF" stroke-width="1.0"/>
      <circle cx="64" cy="70" r="4.0" fill="#0F5C66" stroke="#FFFFFF" stroke-width="1.0"/>
      <circle cx="72" cy="62" r="3.4" fill="#B86B35" stroke="#FFFFFF" stroke-width="1.0"/>
      <text x="16" y="13" class="lbl-xs" font-weight="700" fill="#64748B">L</text>
      <text x="84" y="13" text-anchor="end" class="lbl-xs" font-weight="700" fill="#64748B">R</text>
    </g>'''


hm_fz = fc_matrix_svg(152, 92, cell=7.8, palette="teal")
hm_le = fc_matrix_svg(152, 184, cell=7.8, palette="sienna")

h1 = hospital_icon_svg(518, 86, "S₁", 0.34, "#2B7382")
h2 = hospital_icon_svg(564, 86, "S₂", 0.68, "#4A7A9C")
hk = hospital_icon_svg(518, 166, "Sₖ", 0.52, "#0F766E")

brain_in = mini_brain_parcellation_svg(32, 126)
brain_out = dorsal_connectome_brain_svg(831, 391)

# 8 mini view bars for Panel (d)
view_bar_heights = [26, 30, 34, 36, 25, 29, 22, 27]
view_bar_cols = ["#2B7382", "#B86B35"] * 4
bars_svg = []
for i, (bh, bc) in enumerate(zip(view_bar_heights, view_bar_cols)):
    bx = 528 + i * 16.5
    by = 376 - bh
    bars_svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="11.5" height="{bh:.1f}" rx="2" fill="{bc}" opacity="0.88"/>')
bars_svg_str = "\n      ".join(bars_svg)

svg_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 562" width="980" height="562">
  <defs>
    <style>
      text {{
        font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
        fill: #1E293B;
      }}
      .panel-hdr  {{ font-size: 12.2px; font-weight: 700; fill: #0F4C5C; letter-spacing: -0.15px; }}
      .sub-hdr    {{ font-size: 10.4px; font-weight: 700; fill: #1E293B; }}
      .lbl-md     {{ font-size: 9.8px; font-weight: 600; fill: #334155; }}
      .lbl-sm     {{ font-size: 9.0px; font-weight: 500; fill: #475569; }}
      .lbl-xs     {{ font-size: 8.4px; font-weight: 500; fill: #64748B; }}
      .math       {{ font-family: "Times New Roman", Georgia, serif; font-style: italic; font-size: 11.2px; fill: #0F172A; }}
      .math-sm    {{ font-family: "Times New Roman", Georgia, serif; font-style: italic; font-size: 10.2px; fill: #0F172A; }}
      .pill-w     {{ font-size: 8.8px; font-weight: 700; fill: #FFFFFF; letter-spacing: 0.2px; }}
      .pill-t     {{ font-size: 8.8px; font-weight: 700; fill: #0F5C66; }}
      .pill-s     {{ font-size: 8.8px; font-weight: 700; fill: #8C4A22; }}
    </style>

    <filter id="softShadow" x="-2%" y="-2%" width="104%" height="106%">
      <feDropShadow dx="0" dy="1.3" stdDeviation="2.0" flood-color="#0F172A" flood-opacity="0.055"/>
    </filter>

    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.8 5 L 1 8.5 z" fill="#0F766E"/>
    </marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.8 5 L 1 8.5 z" fill="#64748B"/>
    </marker>
    <marker id="arrSienna" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.8 5 L 1 8.5 z" fill="#B86B35"/>
    </marker>
    <marker id="arrCrimson" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.8 5 L 1 8.5 z" fill="#C85A3F"/>
    </marker>

    <linearGradient id="hdrTeal" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#E5F3F4"/>
      <stop offset="100%" stop-color="#F6FAFB"/>
    </linearGradient>
    <linearGradient id="hdrWarm" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#FBF1E8"/>
      <stop offset="100%" stop-color="#FDF9F5"/>
    </linearGradient>
    <linearGradient id="hdrMint" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#E3F2F0"/>
      <stop offset="100%" stop-color="#F5FAF9"/>
    </linearGradient>
  </defs>

  <!-- Crisp White Canvas -->
  <rect x="0" y="0" width="980" height="562" fill="#FFFFFF"/>

  <!-- ========================================================================= -->
  <!-- PANEL (a): TOP-LEFT — MULTI-ATLAS DUAL-GEOMETRY INPUT (8 VIEWS)           -->
  <!-- ========================================================================= -->
  <g filter="url(#softShadow)">
    <rect x="14" y="14" width="466" height="248" rx="9" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="14" y="14" width="466" height="30" rx="9" fill="url(#hdrTeal)"/>
  <rect x="14" y="34" width="466" height="10" fill="url(#hdrTeal)"/>
  <line x1="14" y1="44" x2="480" y2="44" stroke="#D2E4E7" stroke-width="0.9"/>
  <text x="27" y="33.5" class="panel-hdr">(a) Multi-Atlas Dual-Geometry Input (8 Views)</text>

  <!-- Left: Stacked 4-Atlas Brain Icon -->
  {brain_in}
  <text x="65" y="203" text-anchor="middle" class="sub-hdr">4 Brain Atlases</text>
  <text x="65" y="218" text-anchor="middle" class="lbl-xs">AAL-116 · CC200</text>
  <text x="65" y="230" text-anchor="middle" class="lbl-xs">HO-112 · DOS-160</text>

  <!-- Split arrows from brain to two geometry matrices -->
  <path d="M 108 148 C 126 148 126 112 145 112" fill="none" stroke="#2B7382" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <path d="M 108 164 C 126 164 126 203 145 203" fill="none" stroke="#B86B35" stroke-width="1.6" marker-end="url(#arrSienna)"/>

  <!-- Middle: Two Geometry FC Matrices -->
  <rect x="145" y="57" width="124" height="86" rx="7" fill="#FFFFFF" stroke="#B6D6D9" stroke-width="0.95"/>
  <text x="207" y="72" text-anchor="middle" class="pill-t">Euclidean (4 views)</text>
  <text x="207" y="84" text-anchor="middle" class="math-sm">arctanh(R)</text>
  <g transform="translate(36, 0)">{hm_fz}</g>

  <rect x="145" y="151" width="124" height="96" rx="7" fill="#FFFFFF" stroke="#E2C7AE" stroke-width="0.95"/>
  <text x="207" y="166" text-anchor="middle" class="pill-s">SPD Manifold (4 views)</text>
  <text x="207" y="178" text-anchor="middle" class="math-sm">log(0.9R + 0.1I)</text>
  <!-- Mini curved manifold surface ribbon behind/under SPD matrix -->
  <path d="M 155 234 Q 207 224 259 234" fill="none" stroke="#DFC5AD" stroke-width="1.4" stroke-dasharray="3,2"/>
  <g transform="translate(36, 0)">{hm_le}</g>

  <!-- Converge arrows into Source-Only Dual SVD -->
  <path d="M 271 100 C 287 100 287 146 300 146" fill="none" stroke="#2B7382" stroke-width="1.5" marker-end="url(#arrTeal)"/>
  <path d="M 271 198 C 287 198 287 162 300 162" fill="none" stroke="#B86B35" stroke-width="1.5" marker-end="url(#arrSienna)"/>

  <!-- Right: Visual SVD Factorization Graphic (U * Sigma * V^T -> Z) -->
  <rect x="304" y="64" width="162" height="178" rx="7" fill="#FFFFFF" stroke="#2B7382" stroke-width="1.15"/>
  <rect x="304" y="64" width="162" height="22" rx="7" fill="#2B7382"/>
  <rect x="304" y="79" width="162" height="7" fill="#2B7382"/>
  <text x="385" y="78.5" text-anchor="middle" class="pill-w">SOURCE-ONLY DUAL SVD</text>

  <!-- Matrix factorization mini-blocks -->
  <g transform="translate(313, 98)">
    <!-- X_src rectangle -->
    <rect x="0" y="6" width="22" height="36" rx="2" fill="#E6F4F3" stroke="#2B7382" stroke-width="1"/>
    <text x="11" y="28" text-anchor="middle" class="math-sm">X̃</text>
    <text x="29" y="27" text-anchor="middle" class="lbl-md">≈</text>
    <!-- U -->
    <rect x="36" y="6" width="14" height="36" rx="2" fill="#2B7382" fill-opacity="0.22" stroke="#2B7382" stroke-width="0.9"/>
    <text x="43" y="28" text-anchor="middle" class="math-sm">U</text>
    <!-- Sigma -->
    <rect x="54" y="15" width="17" height="18" rx="2" fill="#FBF2EA" stroke="#B86B35" stroke-width="0.9"/>
    <line x1="56" y1="17" x2="69" y2="31" stroke="#B86B35" stroke-width="1.4"/>
    <text x="62.5" y="45" text-anchor="middle" class="lbl-xs">Σ</text>
    <!-- V^T -->
    <rect x="75" y="15" width="27" height="18" rx="2" fill="#4A7A9C" fill-opacity="0.22" stroke="#4A7A9C" stroke-width="0.9"/>
    <text x="88.5" y="27.5" text-anchor="middle" class="math-sm">V<tspan baseline-shift="super" font-size="7.5">T</tspan></text>
    <text x="125" y="27.5" text-anchor="middle" class="lbl-xs" fill="#0F5C66" font-weight="700">d=1024</text>
  </g>

  <!-- Stacked 8 equal-energy view slices graphic -->
  <g transform="translate(324, 155)">
    <rect x="0" y="0" width="122" height="9" rx="2" fill="#2B7382" opacity="0.90"/>
    <rect x="0" y="12" width="122" height="9" rx="2" fill="#B86B35" opacity="0.82"/>
    <rect x="0" y="24" width="122" height="9" rx="2" fill="#4A7A9C" opacity="0.86"/>
    <rect x="0" y="36" width="122" height="9" rx="2" fill="#C88552" opacity="0.78"/>
    <text x="61" y="58" text-anchor="middle" class="math-sm">Z ∈ ℝ<tspan baseline-shift="super" font-size="7.5">N × 8 × 1024</tspan></text>
    <text x="61" y="72" text-anchor="middle" class="pill-t">Zero Target Fit · Linear</text>
  </g>

  <!-- Big flow arrow (a) -> (b) -->
  <path d="M 480 138 L 498 138" fill="none" stroke="#0F766E" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ========================================================================= -->
  <!-- PANEL (b): TOP-RIGHT — INNOVATION 1: SCANNERORTH (GEOMETRIC CENTERPIECE)  -->
  <!-- ========================================================================= -->
  <g filter="url(#softShadow)">
    <rect x="502" y="14" width="464" height="248" rx="9" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="502" y="14" width="464" height="30" rx="9" fill="url(#hdrWarm)"/>
  <rect x="502" y="34" width="464" height="10" fill="url(#hdrWarm)"/>
  <line x1="502" y1="44" x2="966" y2="44" stroke="#E8D6C3" stroke-width="0.9"/>
  <text x="515" y="33.5" class="panel-hdr" fill="#8C4A22">(b) Multi-Source Scanner Orthogonalization (ScannerOrth)</text>

  <!-- Left column of (b): Source Hospitals with skewed HC/MDD prevalence -->
  <text x="558" y="66" text-anchor="middle" class="sub-hdr">Source Sites (√n<tspan baseline-shift="sub" font-size="7.2">k</tspan>)</text>
  {h1}
  {h2}
  {hk}
  <!-- Balance pill showing 50/50 midpoint cancellation of prevalence -->
  <rect x="562" y="170" width="54" height="48" rx="6" fill="#FFFFFF" stroke="#DFC5AD" stroke-width="1"/>
  <circle cx="578" cy="186" r="4.5" fill="#4A7A9C"/>
  <circle cx="600" cy="186" r="4.5" fill="#C85A3F"/>
  <line x1="583" y1="186" x2="595" y2="186" stroke="#334155" stroke-width="1.2"/>
  <circle cx="589" cy="186" r="2.6" fill="#B86B35"/>
  <text x="589" y="205" text-anchor="middle" class="math-sm" fill="#8C4A22">ŝ<tspan baseline-shift="sub" font-size="7.2">k</tspan></text>
  <text x="589" y="215" text-anchor="middle" class="lbl-xs">50/50 mid</text>

  <!-- Arrow from hospitals to 3D subspace diagram -->
  <line x1="620" y1="154" x2="640" y2="154" stroke="#B86B35" stroke-width="1.8" marker-end="url(#arrSienna)"/>

  <!-- Right 68% of (b): LARGE 3D Orthogonal Subspace Diagram -->
  <rect x="645" y="56" width="308" height="194" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>

  <!-- Tilted Scanner Subspace Plane -->
  <polygon points="665,178 742,140 936,140 859,178" fill="#FBF2EA" stroke="#DFC5AD" stroke-width="1.15"/>
  <text x="936" y="193" text-anchor="end" class="lbl-sm" fill="#8C4A22" font-weight="700">Scanner subspace span&#x7B;ŝ<tspan baseline-shift="sub" font-size="7">k</tspan>&#x7D;</text>

  <!-- Origin -->
  <circle cx="800" cy="159" r="3.4" fill="#0F172A"/>

  <!-- Scanner shift arrows inside the tilted plane -->
  <line x1="800" y1="159" x2="710" y2="169" stroke="#B86B35" stroke-width="2.0" marker-end="url(#arrSienna)"/>
  <text x="698" y="172" text-anchor="end" class="math" fill="#8C4A22">ŝ<tspan baseline-shift="sub" font-size="7.5">1</tspan></text>

  <line x1="800" y1="159" x2="884" y2="148" stroke="#B86B35" stroke-width="2.0" marker-end="url(#arrSienna)"/>
  <text x="896" y="152" text-anchor="start" class="math" fill="#8C4A22">ŝ<tspan baseline-shift="sub" font-size="7.5">2</tspan></text>

  <line x1="800" y1="159" x2="754" y2="146" stroke="#D19566" stroke-width="1.6" stroke-dasharray="3.5,2.5" marker-end="url(#arrSienna)"/>
  <text x="742" y="145" text-anchor="end" class="math" fill="#8C4A22">ŝ<tspan baseline-shift="sub" font-size="7.5">K</tspan></text>

  <!-- Bold vertical disease axis orthogonal to plane -->
  <line x1="800" y1="159" x2="800" y2="75" stroke="#0F766E" stroke-width="2.8" marker-end="url(#arrTeal)"/>
  <!-- Right-angle square -->
  <polyline points="800,145 814,145 814,159" fill="none" stroke="#1E293B" stroke-width="1.1"/>
  <text x="814" y="88" class="lbl-md" font-weight="700" fill="#0F766E">w<tspan baseline-shift="super" font-size="7.2">(v)</tspan> ⊥ ŝ<tspan baseline-shift="sub" font-size="7.2">k</tspan><tspan baseline-shift="super" font-size="7.2">(v)</tspan></text>
  <text x="814" y="102" class="lbl-sm" fill="#0F5C66">Invariant MDD–HC Axis</text>

  <!-- MDD cluster (above plane) -->
  <circle cx="776" cy="94" r="4.0" fill="#C85A3F"/>
  <circle cx="786" cy="102" r="4.0" fill="#C85A3F"/>
  <circle cx="769" cy="105" r="4.0" fill="#C85A3F"/>
  <text x="758" y="102" text-anchor="end" class="lbl-sm" fill="#C85A3F" font-weight="700">MDD</text>

  <!-- HC cluster (below plane) -->
  <circle cx="778" cy="186" r="4.0" fill="#4A7A9C"/>
  <circle cx="789" cy="193" r="4.0" fill="#4A7A9C"/>
  <circle cx="771" cy="195" r="4.0" fill="#4A7A9C"/>
  <text x="758" y="193" text-anchor="end" class="lbl-sm" fill="#4A7A9C" font-weight="700">HC</text>

  <!-- Single crisp penalty equation pill at bottom -->
  <rect x="660" y="211" width="278" height="29" rx="5" fill="#FBF2EA" stroke="#E5CDB8" stroke-width="0.9"/>
  <text x="799" y="229.5" text-anchor="middle" class="math-sm">L<tspan baseline-shift="sub" font-size="7.2">orth</tspan>(W) = (λ<tspan baseline-shift="sub" font-size="7.2">orth</tspan>/8) Σ<tspan baseline-shift="sub" font-size="7">k</tspan> ω<tspan baseline-shift="sub" font-size="7">k</tspan> Σ<tspan baseline-shift="sub" font-size="7">v</tspan> ⟨w<tspan baseline-shift="super" font-size="7">(v)</tspan>, ŝ<tspan baseline-shift="sub" font-size="7">k</tspan><tspan baseline-shift="super" font-size="7">(v)</tspan>⟩²</text>

  <!-- Vertical connecting arrows from Top row -> Bottom row -->
  <path d="M 247 262 L 247 278" fill="none" stroke="#0F766E" stroke-width="1.9" marker-end="url(#arrTeal)"/>
  <path d="M 734 262 L 734 278" fill="none" stroke="#B86B35" stroke-width="1.8" stroke-dasharray="4,2.5" marker-end="url(#arrSienna)"/>

  <!-- ========================================================================= -->
  <!-- PANEL (c): BOTTOM-LEFT — INNOVATION 2: 3 VISUAL STAGES                    -->
  <!-- ========================================================================= -->
  <g filter="url(#softShadow)">
    <rect x="14" y="282" width="484" height="236" rx="9" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="14" y="282" width="484" height="30" rx="9" fill="url(#hdrMint)"/>
  <rect x="14" y="302" width="484" height="10" fill="url(#hdrMint)"/>
  <line x1="14" y1="312" x2="498" y2="312" stroke="#C8E1DF" stroke-width="0.9"/>
  <text x="27" y="301.5" class="panel-hdr">(c) Three-Stage Within-Site Difference Learning &amp; Alignment</text>

  <!-- STAGE 1: AdaptDiffCORAL (Covariance Ellipses) -->
  <rect x="24" y="322" width="144" height="184" rx="7" fill="#FFFFFF" stroke="#B6D6D9" stroke-width="0.95"/>
  <rect x="24" y="322" width="144" height="22" rx="7" fill="#E6F4F3"/>
  <rect x="24" y="337" width="144" height="7" fill="#E6F4F3"/>
  <text x="96" y="336.5" text-anchor="middle" class="pill-t">1 · AdaptDiffCORAL</text>

  <!-- Tilted Raw Ellipse -> Aligned Ellipse -->
  <g transform="translate(61, 386)">
    <ellipse cx="0" cy="0" rx="26" ry="11" transform="rotate(-34)" fill="#F5E5DA" fill-opacity="0.75" stroke="#B86B35" stroke-width="1.35"/>
    <ellipse cx="0" cy="0" rx="17" ry="14" transform="rotate(8)" fill="none" stroke="#2B7382" stroke-width="1.0" stroke-dasharray="2.5,2"/>
    <circle cx="0" cy="0" r="2.2" fill="#334155"/>
    <text x="0" y="32" text-anchor="middle" class="math-sm" fill="#8C4A22">Σ<tspan baseline-shift="sub" font-size="7">k</tspan></text>
  </g>
  <line x1="88" y1="386" x2="104" y2="386" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <g transform="translate(133, 386)">
    <ellipse cx="0" cy="0" rx="19" ry="14" transform="rotate(8)" fill="#D3ECEA" fill-opacity="0.82" stroke="#0F766E" stroke-width="1.45"/>
    <circle cx="0" cy="0" r="2.2" fill="#0F766E"/>
    <text x="0" y="32" text-anchor="middle" class="math-sm" fill="#0F5C66">Σ̄<tspan baseline-shift="sub" font-size="7">src</tspan></text>
  </g>

  <!-- Sample-size shrinkage bar graphic -->
  <text x="96" y="440" text-anchor="middle" class="lbl-xs">Adaptive shrinkage</text>
  <rect x="38" y="448" width="116" height="8" rx="4" fill="#E2E8F0"/>
  <rect x="38" y="448" width="84" height="8" rx="4" fill="#2B7382"/>
  <text x="38" y="468" class="lbl-xs">small n</text>
  <text x="154" y="468" text-anchor="end" class="lbl-xs">large n</text>
  <text x="96" y="492" text-anchor="middle" class="math-sm">τ<tspan baseline-shift="sub" font-size="7">k</tspan> = n<tspan baseline-shift="sub" font-size="7">k</tspan> / (n<tspan baseline-shift="sub" font-size="7">k</tspan> + n<tspan baseline-shift="sub" font-size="7">0</tspan>)</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="169" y1="414" x2="181" y2="414" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>

  <!-- STAGE 2: PairDiff + Convex Bowl -->
  <rect x="184" y="322" width="148" height="184" rx="7" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.2"/>
  <rect x="184" y="322" width="148" height="22" rx="7" fill="#0F766E"/>
  <rect x="184" y="337" width="148" height="7" fill="#0F766E"/>
  <text x="258" y="336.5" text-anchor="middle" class="pill-w">2 · PairDiff CONVEX</text>

  <!-- Within-site pair arrows box -->
  <rect x="195" y="352" width="60" height="68" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.85" stroke-dasharray="3,2"/>
  <text x="225" y="363" text-anchor="middle" class="lbl-xs">Site k</text>
  <circle cx="211" cy="408" r="3.8" fill="#4A7A9C"/>
  <circle cx="239" cy="410" r="3.8" fill="#4A7A9C"/>
  <circle cx="214" cy="375" r="3.8" fill="#C85A3F"/>
  <circle cx="242" cy="378" r="3.8" fill="#C85A3F"/>
  <line x1="211" y1="403" x2="214" y2="381" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <line x1="239" y1="405" x2="241" y2="384" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>

  <!-- Offset cancellation visual -->
  <text x="292" y="376" text-anchor="middle" class="math-sm">z<tspan baseline-shift="sub" font-size="7">i</tspan> − z<tspan baseline-shift="sub" font-size="7">j</tspan></text>
  <text x="292" y="395" text-anchor="middle" class="lbl-sm" fill="#8C4A22">μ<tspan baseline-shift="sub" font-size="6.8">k</tspan> − μ<tspan baseline-shift="sub" font-size="6.8">k</tspan></text>
  <line x1="274" y1="396" x2="310" y2="387" stroke="#C85A3F" stroke-width="1.4" stroke-linecap="round"/>
  <text x="292" y="413" text-anchor="middle" class="pill-t">Offset-Free</text>

  <!-- Convex bowl visual (unique global optimum, 0 seed SD) -->
  <path d="M 206 436 Q 258 494 310 436" fill="none" stroke="#0F766E" stroke-width="2.1" stroke-linecap="round"/>
  <circle cx="258" cy="465" r="4.6" fill="#0F766E" stroke="#FFFFFF" stroke-width="1.2"/>
  <text x="258" y="484" text-anchor="middle" class="lbl-xs" font-weight="700" fill="#0F5C66">Strict Convex · 0 Seed SD</text>
  <text x="258" y="497" text-anchor="middle" class="math-sm">L<tspan baseline-shift="sub" font-size="7">diff</tspan> + L<tspan baseline-shift="sub" font-size="7">orth</tspan> + λ<tspan baseline-shift="sub" font-size="7">2</tspan>‖W‖²</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="333" y1="414" x2="345" y2="414" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>

  <!-- STAGE 3: CondMid Target Calibration + Online n_t=1 Fork -->
  <rect x="348" y="322" width="140" height="184" rx="7" fill="#FFFFFF" stroke="#DFC5AD" stroke-width="0.95"/>
  <rect x="348" y="322" width="140" height="22" rx="7" fill="#FBF2EA"/>
  <rect x="348" y="337" width="140" height="7" fill="#FBF2EA"/>
  <text x="418" y="336.5" text-anchor="middle" class="pill-s">3 · CondMid</text>

  <!-- Bimodal density shift visual -->
  <rect x="357" y="352" width="122" height="78" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.8"/>
  <line x1="418" y1="362" x2="418" y2="420" stroke="#334155" stroke-width="1.0" stroke-dasharray="3,2"/>
  <text x="418" y="427" text-anchor="middle" class="lbl-xs">0</text>
  <!-- Pre-shift curve (right) -->
  <path d="M 396 418 Q 417 416 426 388 Q 434 366 442 390 Q 450 409 458 384 Q 465 369 472 404 L 476 418"
        fill="#F5E5DA" fill-opacity="0.65" stroke="#B86B35" stroke-width="1.2" stroke-dasharray="3,2"/>
  <!-- Calibrated curve (centered) -->
  <path d="M 366 418 Q 384 416 394 388 Q 402 366 410 391 Q 418 410 426 391 Q 434 366 442 391 Q 452 416 468 418"
        fill="#D5ECEA" fill-opacity="0.72" stroke="#0F766E" stroke-width="1.4"/>
  <!-- Shift arrow -->
  <line x1="450" y1="366" x2="422" y2="366" stroke="#C85A3F" stroke-width="1.6" marker-end="url(#arrCrimson)"/>
  <text x="436" y="361" text-anchor="middle" class="math-sm" fill="#C85A3F">−βm̂<tspan baseline-shift="sub" font-size="7">t</tspan></text>

  <!-- Graceful Online vs Pool dual-mode visual pills -->
  <rect x="357" y="440" width="122" height="25" rx="5" fill="#E6F4F3" stroke="#9FC5CC" stroke-width="0.85"/>
  <text x="418" y="456" text-anchor="middle" class="pill-t">n<tspan baseline-shift="sub" font-size="6.8">t</tspan> = 1 Online (β = 0)</text>

  <rect x="357" y="471" width="122" height="25" rx="5" fill="#FBF2EA" stroke="#DFC5AD" stroke-width="0.85"/>
  <text x="418" y="487" text-anchor="middle" class="pill-s">n<tspan baseline-shift="sub" font-size="6.8">t</tspan> ≥ 16 Pool (no retrain)</text>

  <!-- Big horizontal flow arrow (c) -> (d) -->
  <path d="M 498 402 L 512 402" fill="none" stroke="#0F766E" stroke-width="2.0" marker-end="url(#arrTeal)"/>

  <!-- ========================================================================= -->
  <!-- PANEL (d): BOTTOM-RIGHT — 8-VIEW FUSION, NESTED LOSO & ATTRIBUTION        -->
  <!-- ========================================================================= -->
  <g filter="url(#softShadow)">
    <rect x="516" y="282" width="450" height="236" rx="9" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="516" y="282" width="450" height="30" rx="9" fill="url(#hdrTeal)"/>
  <rect x="516" y="302" width="450" height="10" fill="url(#hdrTeal)"/>
  <line x1="516" y1="312" x2="966" y2="312" stroke="#D2E4E7" stroke-width="0.9"/>
  <text x="529" y="301.5" class="panel-hdr">(d) 8-View Fusion, Nested LOSO &amp; Closed-Form Attribution</text>

  <!-- Top-left of (d): 8 View Bars -> Equal Fusion -> Probability Gauge -->
  <rect x="525" y="322" width="272" height="86" rx="7" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.95"/>
  <text x="593" y="335.5" text-anchor="middle" class="lbl-sm" font-weight="700">8 Calibrated Views</text>
  {bars_svg_str}
  <line x1="526" y1="376.5" x2="660" y2="376.5" stroke="#94A3B8" stroke-width="0.8"/>
  <text x="593" y="391" text-anchor="middle" class="lbl-xs">4 Atlases × (Fisher-z, Log-Euc)</text>

  <!-- Fusion arrow + Sigma circle -->
  <line x1="664" y1="364" x2="682" y2="364" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <circle cx="697" cy="364" r="13" fill="#E6F4F3" stroke="#0F766E" stroke-width="1.2"/>
  <text x="697" y="368" text-anchor="middle" class="lbl-sm" font-weight="700" fill="#0F5C66">⅛Σ</text>
  <line x1="711" y1="364" x2="725" y2="364" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>

  <!-- Probability Gauge (HC <-> MDD) -->
  <g transform="translate(730, 344)">
    <rect x="0" y="13" width="58" height="12" rx="6" fill="#E2E8F0"/>
    <rect x="0" y="13" width="29" height="12" rx="6" fill="#4A7A9C" opacity="0.75"/>
    <rect x="29" y="13" width="29" height="12" rx="6" fill="#C85A3F" opacity="0.80"/>
    <line x1="29" y1="9" x2="29" y2="29" stroke="#0F172A" stroke-width="1.4"/>
    <text x="29" y="6" text-anchor="middle" class="lbl-xs" font-weight="700">p̂ (0.5)</text>
    <text x="2" y="38" class="lbl-xs" fill="#4A7A9C" font-weight="700">HC</text>
    <text x="56" y="38" text-anchor="end" class="lbl-xs" fill="#C85A3F" font-weight="700">MDD</text>
  </g>

  <!-- Bottom-left of (d): Visual 120-Pair Nested LOSO Loop Diagram -->
  <rect x="525" y="418" width="272" height="88" rx="7" fill="#FFFFFF" stroke="#B6D6D9" stroke-width="0.95"/>
  <text x="661" y="434" text-anchor="middle" class="sub-hdr" fill="#0F5C66">Strict 120-Pair Nested LOSO (Zero Target Labels)</text>

  <!-- Visual site grid (15 source + 1 held-out target) -->
  <g transform="translate(539, 444)">
    <!-- 15 source squares + 1 target crimson square -->
    <rect x="0"  y="0" width="11" height="11" rx="2" fill="#2B7382"/>
    <rect x="14" y="0" width="11" height="11" rx="2" fill="#2B7382"/>
    <rect x="28" y="0" width="11" height="11" rx="2" fill="#2B7382"/>
    <rect x="42" y="0" width="11" height="11" rx="2" fill="#2B7382"/>
    <rect x="56" y="0" width="11" height="11" rx="2" fill="#B86B35"/>
    <rect x="70" y="0" width="11" height="11" rx="2" fill="#C85A3F" stroke="#0F172A" stroke-width="1"/>
    <text x="40" y="25" text-anchor="middle" class="lbl-xs">14 train · 1 inner · 1 outer</text>
    <text x="40" y="38" text-anchor="middle" class="lbl-xs" fill="#0F5C66" font-weight="700">16 sites · N = 1,563</text>
  </g>

  <line x1="635" y1="464" x2="653" y2="464" stroke="#2B7382" stroke-width="1.6" marker-end="url(#arrTeal)"/>

  <rect x="658" y="443" width="128" height="52" rx="6" fill="#E6F4F3" stroke="#9FC5CC" stroke-width="0.9"/>
  <text x="722" y="458" text-anchor="middle" class="pill-t">Inner Select (λ<tspan baseline-shift="sub" font-size="6.5">orth</tspan>, r, β)</text>
  <text x="722" y="473" text-anchor="middle" class="lbl-xs">1 locked checkpoint / fold</text>
  <text x="722" y="487" text-anchor="middle" class="lbl-xs" font-weight="700" fill="#0F4C5C">18-Method Unified Eval</text>

  <!-- Right of (d): Closed-Form Back-Projection -> Dorsal Glass Brain Connectome -->
  <rect x="807" y="322" width="148" height="184" rx="7" fill="#FFFFFF" stroke="#2B7382" stroke-width="1.1"/>
  <rect x="807" y="322" width="148" height="22" rx="7" fill="#E6F4F3"/>
  <rect x="807" y="337" width="148" height="7" fill="#E6F4F3"/>
  <text x="881" y="336.5" text-anchor="middle" class="pill-t">EXACT ATTRIBUTION</text>

  <text x="881" y="359" text-anchor="middle" class="math-sm">W<tspan baseline-shift="sub" font-size="7">z</tspan> → w<tspan baseline-shift="sub" font-size="7">edge</tspan> = (Z<tspan baseline-shift="super" font-size="7">+</tspan>W<tspan baseline-shift="sub" font-size="7">z</tspan>)<tspan baseline-shift="super" font-size="7">T</tspan>X̃</text>
  <line x1="881" y1="366" x2="881" y2="386" stroke="#0F766E" stroke-width="1.6" marker-end="url(#arrTeal)"/>

  {brain_out}

  <text x="881" y="497" text-anchor="middle" class="lbl-xs" font-weight="700" fill="#0F5C66">DMN 27.2% · 14/16 FDR</text>

  <!-- ========================================================================= -->
  <!-- MINIMALIST FOOTER LEGEND STRIP                                            -->
  <!-- ========================================================================= -->
  <rect x="14" y="527" width="952" height="25" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.85"/>
  <g transform="translate(36, 540)">
    <circle cx="0" cy="0" r="4.5" fill="#0F766E"/>
    <text x="10" y="3.2" class="lbl-sm">Invariant disease / difference pathway</text>

    <circle cx="242" cy="0" r="4.5" fill="#B86B35"/>
    <text x="252" y="3.2" class="lbl-sm">Scanner-shift &amp; SPD / calibration pathway</text>

    <circle cx="504" cy="0" r="4.5" fill="#4A7A9C"/>
    <text x="514" y="3.2" class="lbl-sm">Healthy controls (HC)</text>

    <circle cx="652" cy="0" r="4.5" fill="#C85A3F"/>
    <text x="662" y="3.2" class="lbl-sm">MDD patients</text>

    <line x1="766" y1="0" x2="794" y2="0" stroke="#B86B35" stroke-width="1.6" stroke-dasharray="4,2.5"/>
    <text x="802" y="3.2" class="lbl-sm">Orthogonal / nested flow</text>
  </g>
</svg>
'''

svg_path = os.path.join(OUT_DIR, "framework.svg")
html_path = os.path.join(OUT_DIR, "framework.html")
pdf_path = os.path.join(OUT_DIR, "framework.pdf")

with open(svg_path, "w", encoding="utf-8") as f:
    f.write(svg_content)

# Exact page size matching 980 x 562 px at 96dpi -> 10.2083in x 5.8542in
html_content = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: 10.20833in 5.85417in;
    margin: 0;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    width: 980px;
    height: 562px;
    overflow: hidden;
    background: #FFFFFF;
  }}
  svg {{
    display: block;
    width: 980px;
    height: 562px;
  }}
</style>
</head>
<body>
{svg_content}
</body>
</html>'''

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([
    chrome,
    "--headless=new",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_path}",
    f"file://{html_path}",
], check=True)
print("Rendered visual-first vector PDF:", pdf_path, os.path.getsize(pdf_path), "bytes")
