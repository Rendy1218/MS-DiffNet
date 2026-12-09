#!/usr/bin/env python3
"""
Generate a Figma/Illustrator-grade editorial vector schematic for MS-DiffNet
(framework.svg -> framework.html -> Chrome headless -> pure vector framework.pdf).
Palette & visual grammar harmonize 1:1 with the revised Nature/Biology figures:
  Deep Teal #0F766E, Slate-Teal #2B7382, Cool Steel #4A7A9C,
  Warm Sienna #B86B35, Refined Terracotta #C85A3F, Pale Mint #E6F4F3,
  Soft Card #F9FBFC, Hairline #CBD5E1, Charcoal Ink #1E293B.
"""
import os, subprocess

OUT_DIR = "/Users/rendy/.gemini/antigravity-cli/brain/f79f9c66-338d-4b67-afae-faf90b511880/scratch/final_figures"
os.makedirs(OUT_DIR, exist_ok=True)

def mini_heatmap_svg(x0, y0, cell=6.2, mat=None, palette="teal"):
    """Render a crisp 5x5 symmetric mini FC heatmap matrix."""
    if mat is None:
        mat = [
            [1.0, 0.72, 0.25, -0.35, 0.55],
            [0.72, 1.0, 0.60, -0.15, 0.30],
            [0.25, 0.60, 1.0, 0.45, -0.40],
            [-0.35, -0.15, 0.45, 1.0, 0.68],
            [0.55, 0.30, -0.40, 0.68, 1.0],
        ]
    def col(v):
        if palette == "teal":
            if v >= 0.85: return "#0F5C66"
            if v >= 0.55: return "#2B7A88"
            if v >= 0.20: return "#74B4BE"
            if v >= -0.20: return "#E2EFF1"
            return "#C48B62"
        else:
            if v >= 0.85: return "#8C4A22"
            if v >= 0.50: return "#C27A48"
            if v >= 0.15: return "#E5BA96"
            if v >= -0.20: return "#F5EDE6"
            return "#5D8CA8"
    parts = [f'<g transform="translate({x0},{y0})">']
    for r in range(5):
        for c in range(5):
            parts.append(
                f'<rect x="{c*cell:.1f}" y="{r*cell:.1f}" width="{cell-0.8:.1f}" height="{cell-0.8:.1f}" '
                f'rx="0.9" fill="{col(mat[r][c])}"/>'
            )
    sz = 5 * cell
    parts.append(f'<rect x="-1.2" y="-1.2" width="{sz+1.6:.1f}" height="{sz+1.6:.1f}" rx="2.5" fill="none" stroke="#94A3B8" stroke-width="0.75"/>')
    parts.append("</g>")
    return "\n".join(parts)

def mini_hospital_svg(x, y, label, ratio_mdd=0.5, accent="#2B7382"):
    """Minimal editorial hospital icon + prevalence pill bar."""
    w_mdd = 28 * ratio_mdd
    w_hc = 28 - w_mdd
    return f'''
    <g transform="translate({x},{y})">
      <rect x="0" y="6" width="28" height="22" rx="3" fill="#FFFFFF" stroke="{accent}" stroke-width="1.05"/>
      <rect x="8" y="0" width="12" height="7" rx="1.5" fill="#FFFFFF" stroke="{accent}" stroke-width="1.05"/>
      <line x1="14" y1="1.8" x2="14" y2="5.4" stroke="#C85A3F" stroke-width="1.35" stroke-linecap="round"/>
      <line x1="12.2" y1="3.6" x2="15.8" y2="3.6" stroke="#C85A3F" stroke-width="1.35" stroke-linecap="round"/>
      <rect x="4" y="10.5" width="4.5" height="4" rx="0.7" fill="#DCECEF"/>
      <rect x="11.7" y="10.5" width="4.5" height="4" rx="0.7" fill="#DCECEF"/>
      <rect x="19.5" y="10.5" width="4.5" height="4" rx="0.7" fill="#DCECEF"/>
      <rect x="11" y="18.5" width="6" height="9.5" rx="1" fill="#E2E8F0"/>
      <text x="14" y="37" text-anchor="middle" font-size="8.2" font-weight="600" fill="#334155">{label}</text>
      <rect x="0" y="40.5" width="{w_hc:.1f}" height="4.2" rx="1.2" fill="#5A8EA0"/>
      <rect x="{w_hc:.1f}" y="40.5" width="{w_mdd:.1f}" height="4.2" rx="1.2" fill="#C85A3F"/>
    </g>'''

hm_fz = mini_heatmap_svg(32, 134, cell=6.6, palette="teal")
hm_le = mini_heatmap_svg(122, 134, cell=6.6, mat=[
    [1.0, 0.58, 0.12, -0.42, 0.35],
    [0.58, 1.0, 0.48, -0.22, 0.18],
    [0.12, 0.48, 1.0, 0.62, -0.35],
    [-0.42, -0.22, 0.62, 1.0, 0.54],
    [0.35, 0.18, -0.35, 0.54, 1.0],
], palette="sienna")

hosp1 = mini_hospital_svg(264, 96, "Site 1", 0.35, "#2B7382")
hosp2 = mini_hospital_svg(305, 96, "Site 2", 0.68, "#4A7A9C")
hospk = mini_hospital_svg(360, 96, "Site K", 0.52, "#0F766E")

svg_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 555" width="1160" height="555">
  <defs>
    <style>
      text {{
        font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
        fill: #1E293B;
      }}
      .title-main {{ font-size: 15.5px; font-weight: 700; fill: #0F172A; letter-spacing: -0.2px; }}
      .title-sub  {{ font-size: 10.2px; font-weight: 400; fill: #475569; }}
      .panel-hdr  {{ font-size: 11.4px; font-weight: 700; fill: #0F4C5C; }}
      .panel-sub  {{ font-size: 9.0px; font-weight: 500; fill: #64748B; }}
      .card-hdr   {{ font-size: 10.0px; font-weight: 700; fill: #1E293B; }}
      .body-sm    {{ font-size: 8.8px; font-weight: 400; fill: #334155; }}
      .body-xs    {{ font-size: 8.1px; font-weight: 400; fill: #475569; }}
      .math       {{ font-family: "Times New Roman", Georgia, serif; font-style: italic; font-size: 9.8px; fill: #0F172A; }}
      .math-rm    {{ font-family: "Times New Roman", Georgia, serif; font-style: normal; font-size: 9.4px; fill: #0F172A; }}
      .badge-txt  {{ font-size: 8.0px; font-weight: 700; fill: #FFFFFF; letter-spacing: 0.25px; }}
      .badge-teal {{ font-size: 8.0px; font-weight: 700; fill: #0F5C66; }}
      .badge-warm {{ font-size: 8.0px; font-weight: 700; fill: #9A4D22; }}
    </style>

    <!-- Soft drop shadow for subtle editorial elevation -->
    <filter id="cardShadow" x="-2%" y="-2%" width="104%" height="106%">
      <feDropShadow dx="0" dy="1.2" stdDeviation="1.8" flood-color="#0F172A" flood-opacity="0.055"/>
    </filter>

    <!-- Arrowheads -->
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#2B7382"/>
    </marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#64748B"/>
    </marker>
    <marker id="arrSienna" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#B86B35"/>
    </marker>
    <marker id="arrCrimson" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#C85A3F"/>
    </marker>

    <!-- Subtle top header wash -->
    <linearGradient id="tealWash" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#E8F4F5"/>
      <stop offset="100%" stop-color="#F6FAFB"/>
    </linearGradient>
    <linearGradient id="warmWash" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#FBF2EA"/>
      <stop offset="100%" stop-color="#FDF9F5"/>
    </linearGradient>
    <linearGradient id="mintWash" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#E5F3F2"/>
      <stop offset="100%" stop-color="#F4FAF9"/>
    </linearGradient>
  </defs>

  <!-- Pure White Canvas -->
  <rect x="0" y="0" width="1160" height="555" fill="#FFFFFF"/>

  <!-- ==================== HEADER ==================== -->
  <text x="18" y="25" class="title-main">MS-DiffNet: Multi-Source Difference-Space Connectome Adaptation Framework</text>
  <text x="18" y="40" class="title-sub">Pure 4-Atlas Dual-Geometry Functional Connectomes  ·  Prevalence-Invariant Scanner Orthogonalization  ·  Strict 120-Pair Nested LOSO (Zero Target Labels)</text>
  <line x1="18" y1="49" x2="1142" y2="49" stroke="#E2E8F0" stroke-width="1"/>

  <!-- ==================== PANEL (a): MULTI-ATLAS DUAL-GEOMETRY INPUT ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="18" y="59" width="214" height="332" rx="8" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="18" y="59" width="214" height="27" rx="8" fill="url(#tealWash)"/>
  <rect x="18" y="78" width="214" height="8" fill="url(#tealWash)"/>
  <line x1="18" y1="86" x2="232" y2="86" stroke="#D5E6E9" stroke-width="0.9"/>
  <text x="29" y="76.5" class="panel-hdr">(a) Dual-Geometry Input (8 Views)</text>

  <!-- Sub-block 1: 4 Standard Atlases -->
  <text x="29" y="102" class="card-hdr">1. Four Whole-Brain Atlases</text>
  <!-- 4 crisp atlas pills -->
  <g transform="translate(29, 108)">
    <rect x="0" y="0" width="91" height="19" rx="4" fill="#FFFFFF" stroke="#9FC5CC" stroke-width="0.9"/>
    <circle cx="9.5" cy="9.5" r="3.4" fill="#2B7382"/>
    <text x="17" y="12.5" class="body-xs" font-weight="600">AAL-116</text>

    <rect x="98" y="0" width="91" height="19" rx="4" fill="#FFFFFF" stroke="#9FC5CC" stroke-width="0.9"/>
    <circle cx="107.5" cy="9.5" r="3.4" fill="#4A7A9C"/>
    <text x="115" y="12.5" class="body-xs" font-weight="600">CC200</text>

    <rect x="0" y="23" width="91" height="19" rx="4" fill="#FFFFFF" stroke="#9FC5CC" stroke-width="0.9"/>
    <circle cx="9.5" cy="32.5" r="3.4" fill="#5FA3AE"/>
    <text x="17" y="35.5" class="body-xs" font-weight="600">HO-112</text>

    <rect x="98" y="23" width="91" height="19" rx="4" fill="#FFFFFF" stroke="#9FC5CC" stroke-width="0.9"/>
    <circle cx="107.5" cy="32.5" r="3.4" fill="#0F766E"/>
    <text x="115" y="35.5" class="body-xs" font-weight="600">Dosenbach-160</text>
  </g>

  <!-- Sub-block 2: Dual Geometry Heatmaps -->
  <text x="29" y="168" class="card-hdr">2. Complementary Geometries</text>
  <rect x="27" y="175" width="92" height="90" rx="5" fill="#FFFFFF" stroke="#DCE5EA" stroke-width="0.85"/>
  <text x="73" y="188" text-anchor="middle" class="badge-teal">Euclidean</text>
  <text x="73" y="198" text-anchor="middle" class="body-xs">Fisher-z FC</text>
  <g transform="translate(24, 71)">{hm_fz}</g>
  <text x="73" y="257" text-anchor="middle" class="body-xs" fill="#64748B">4 views (off-diag)</text>

  <rect x="125" y="175" width="97" height="90" rx="5" fill="#FFFFFF" stroke="#E5D8CC" stroke-width="0.85"/>
  <text x="173.5" y="188" text-anchor="middle" class="badge-warm">SPD Manifold</text>
  <text x="173.5" y="198" text-anchor="middle" class="body-xs">log(0.9R + 0.1I)</text>
  <g transform="translate(34, 71)">{hm_le}</g>
  <text x="173.5" y="257" text-anchor="middle" class="body-xs" fill="#64748B">4 views (tangent)</text>

  <!-- Down arrow into Dual SVD -->
  <line x1="125" y1="268" x2="125" y2="285" stroke="#2B7382" stroke-width="1.4" marker-end="url(#arrTeal)"/>

  <!-- Sub-block 3: Source-Only Dual SVD -->
  <rect x="29" y="289" width="192" height="90" rx="6" fill="#FFFFFF" stroke="#2B7382" stroke-width="1.15"/>
  <rect x="29" y="289" width="192" height="19" rx="6" fill="#2B7382"/>
  <rect x="29" y="301" width="192" height="7" fill="#2B7382"/>
  <text x="125" y="301.5" text-anchor="middle" class="badge-txt">SOURCE-ONLY DUAL SVD BASIS</text>
  <text x="125" y="321" text-anchor="middle" class="body-sm" font-weight="600">Exact 1,024-d Equal-Energy Basis</text>
  <text x="125" y="335" text-anchor="middle" class="math">Z<tspan baseline-shift="sub" font-size="7.2">src</tspan>, Z<tspan baseline-shift="sub" font-size="7.2">tgt</tspan> ∈ ℝ<tspan baseline-shift="super" font-size="7.2">N × 8 × 1024</tspan></text>
  <rect x="43" y="346" width="164" height="24" rx="4" fill="#E6F4F3"/>
  <text x="125" y="356.5" text-anchor="middle" class="badge-teal">Zero Target Fit · Exact Linear Map</text>
  <text x="125" y="366.5" text-anchor="middle" class="body-xs">Enables closed-form edge back-projection</text>

  <!-- Connecting arrows (a) -> (b) -->
  <path d="M 232 185 L 250 185" fill="none" stroke="#2B7382" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <path d="M 232 332 L 243 332 L 243 295 L 250 295" fill="none" stroke="#2B7382" stroke-width="1.4" stroke-dasharray="3.5,2.5" marker-end="url(#arrTeal)"/>

  <!-- ==================== PANEL (b): INNOVATION 1 - MULTI-SOURCE SCANNER ORTHOGONALIZATION ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="253" y="59" width="272" height="332" rx="8" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="253" y="59" width="272" height="27" rx="8" fill="url(#warmWash)"/>
  <rect x="253" y="78" width="272" height="8" fill="url(#warmWash)"/>
  <line x1="253" y1="86" x2="525" y2="86" stroke="#EAD9C8" stroke-width="0.9"/>
  <text x="264" y="76.5" class="panel-hdr" fill="#8C4A22">(b) Innovation 1: Multi-Source ScannerOrth</text>

  <!-- Hospital row with prevalence imbalance -->
  {hosp1}
  {hosp2}
  <text x="346" y="114" text-anchor="middle" font-size="13" font-weight="700" fill="#94A3B8">···</text>
  {hospk}

  <!-- Mini prevalence callout on right of hospitals -->
  <rect x="401" y="96" width="113" height="47" rx="5" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="0.85"/>
  <text x="409" y="109" class="body-xs" font-weight="700" fill="#334155">Prevalence Skew π<tspan baseline-shift="sub" font-size="6.5">k</tspan></text>
  <rect x="409" y="115" width="9" height="4.2" rx="1" fill="#5A8EA0"/>
  <text x="422" y="119.5" class="body-xs">HC</text>
  <rect x="444" y="115" width="9" height="4.2" rx="1" fill="#C85A3F"/>
  <text x="457" y="119.5" class="body-xs">MDD</text>
  <text x="409" y="132" class="body-xs" fill="#64748B">√n<tspan baseline-shift="sub" font-size="6.5">k</tspan> site weighting ω<tspan baseline-shift="sub" font-size="6.5">k</tspan></text>

  <!-- Formula card: Pure Class-Balanced Site Offset -->
  <rect x="264" y="151" width="250" height="58" rx="6" fill="#FFFFFF" stroke="#DFC5AD" stroke-width="0.95"/>
  <text x="389" y="165" text-anchor="middle" class="card-hdr" font-size="9.4" fill="#8C4A22">Class-Balanced Scanner Shift (Prevalence-Free)</text>
  <text x="389" y="184" text-anchor="middle" class="math">ŝ<tspan baseline-shift="sub" font-size="7.2">k</tspan><tspan baseline-shift="super" font-size="7.2">(v)</tspan> = ½ (μ<tspan baseline-shift="sub" font-size="7.2">k,MDD</tspan><tspan baseline-shift="super" font-size="7.2">(v)</tspan> + μ<tspan baseline-shift="sub" font-size="7.2">k,HC</tspan><tspan baseline-shift="super" font-size="7.2">(v)</tspan>) − m̄<tspan baseline-shift="super" font-size="7.2">(v)</tspan></text>
  <text x="389" y="199" text-anchor="middle" class="body-xs" fill="#64748B">Separates scanner bias from site diagnosis ratio π<tspan baseline-shift="sub" font-size="6.5">k</tspan></text>

  <!-- Geometric Vector Diagram of W perp span s_k -->
  <rect x="264" y="218" width="250" height="161" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="274" y="232.5" class="card-hdr">Geometric Subspace Orthogonalization</text>

  <!-- Shaded nuisance subspace band -->
  <polygon points="278,313 344,287 502,287 436,313" fill="#FBF2EA" stroke="#DFC5AD" stroke-width="0.85"/>
  <text x="502" y="328" text-anchor="end" class="body-xs" fill="#9A4D22" font-weight="600">Scanner subspace span&#x7B;ŝ<tspan baseline-shift="sub" font-size="6.5">k</tspan>&#x7D;</text>

  <!-- Origin -->
  <circle cx="386" cy="300" r="2.8" fill="#1E293B"/>

  <!-- Scanner shift vectors in plane -->
  <line x1="386" y1="300" x2="316" y2="307" stroke="#B86B35" stroke-width="1.5" marker-end="url(#arrSienna)"/>
  <text x="307" y="308" text-anchor="end" class="math" fill="#9A4D22">ŝ<tspan baseline-shift="sub" font-size="7">1</tspan></text>

  <line x1="386" y1="300" x2="452" y2="293" stroke="#B86B35" stroke-width="1.5" marker-end="url(#arrSienna)"/>
  <text x="462" y="296" text-anchor="start" class="math" fill="#9A4D22">ŝ<tspan baseline-shift="sub" font-size="7">2</tspan></text>

  <line x1="386" y1="300" x2="348" y2="291" stroke="#D19566" stroke-width="1.3" stroke-dasharray="2.5,2" marker-end="url(#arrSienna)"/>
  <text x="339" y="290" text-anchor="end" class="math" fill="#9A4D22">ŝ<tspan baseline-shift="sub" font-size="7">K</tspan></text>

  <!-- Vertical disease axis W orthogonal to plane -->
  <line x1="386" y1="300" x2="386" y2="243" stroke="#0F766E" stroke-width="2.1" marker-end="url(#arrTeal)"/>
  <!-- Right-angle symbol -->
  <polyline points="386,289 396,289 396,300" fill="none" stroke="#334155" stroke-width="0.9"/>
  <text x="396" y="253" class="body-sm" font-weight="700" fill="#0F766E">w<tspan baseline-shift="super" font-size="6.8">(v)</tspan> ⊥ ŝ<tspan baseline-shift="sub" font-size="6.8">k</tspan><tspan baseline-shift="super" font-size="6.8">(v)</tspan></text>
  <text x="396" y="265" class="body-xs" fill="#0F5C66">Invariant MDD–HC Axis</text>

  <!-- Mini cluster dots along disease axis -->
  <circle cx="369" cy="254" r="2.7" fill="#C85A3F"/>
  <circle cx="376" cy="260" r="2.7" fill="#C85A3F"/>
  <circle cx="364" cy="262" r="2.7" fill="#C85A3F"/>
  <text x="355" y="260" text-anchor="end" class="body-xs" fill="#C85A3F" font-weight="600">MDD</text>

  <circle cx="372" cy="321" r="2.7" fill="#4A7A9C"/>
  <circle cx="380" cy="326" r="2.7" fill="#4A7A9C"/>
  <circle cx="366" cy="328" r="2.7" fill="#4A7A9C"/>
  <text x="355" y="326" text-anchor="end" class="body-xs" fill="#4A7A9C" font-weight="600">HC</text>

  <!-- Penalty equation pill -->
  <rect x="275" y="339" width="228" height="32" rx="5" fill="#FBF2EA" stroke="#E5CDB8" stroke-width="0.8"/>
  <text x="389" y="352.5" text-anchor="middle" class="math" font-size="9.2">L<tspan baseline-shift="sub" font-size="6.8">orth</tspan>(W) = (λ<tspan baseline-shift="sub" font-size="6.8">orth</tspan>/8) Σ<tspan baseline-shift="sub" font-size="6.8">k</tspan> ω<tspan baseline-shift="sub" font-size="6.8">k</tspan> Σ<tspan baseline-shift="sub" font-size="6.8">v</tspan> ⟨w<tspan baseline-shift="super" font-size="6.8">(v)</tspan>, ŝ<tspan baseline-shift="sub" font-size="6.8">k</tspan><tspan baseline-shift="super" font-size="6.8">(v)</tspan>⟩²</text>
  <text x="389" y="365" text-anchor="middle" class="body-xs" fill="#8C4A22">Eliminates shared-encoder cross-site leakage</text>

  <!-- Connecting arrow (b) -> (c) -->
  <path d="M 525 225 L 545 225" fill="none" stroke="#2B7382" stroke-width="1.7" marker-end="url(#arrTeal)"/>

  <!-- ==================== PANEL (c): INNOVATION 2 - WITHIN-SITE DIFFERENCE LEARNING & TARGET ALIGNMENT ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="548" y="59" width="594" height="332" rx="8" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="548" y="59" width="594" height="27" rx="8" fill="url(#mintWash)"/>
  <rect x="548" y="78" width="594" height="8" fill="url(#mintWash)"/>
  <line x1="548" y1="86" x2="1142" y2="86" stroke="#CBE4E2" stroke-width="0.9"/>
  <text x="560" y="76.5" class="panel-hdr">(c) Innovation 2: Three-Stage Within-Site Difference Learning &amp; Adaptive Target Alignment</text>

  <!-- Stage C1: AdaptDiffCORAL (2nd-order geometry) -->
  <rect x="560" y="96" width="180" height="283" rx="6" fill="#FFFFFF" stroke="#B6D6D9" stroke-width="1"/>
  <rect x="560" y="96" width="180" height="22" rx="6" fill="#E6F4F3"/>
  <rect x="560" y="111" width="180" height="7" fill="#E6F4F3"/>
  <text x="650" y="110.5" text-anchor="middle" class="badge-teal">STAGE 1 · AdaptDiffCORAL</text>

  <text x="650" y="133" text-anchor="middle" class="card-hdr">Within-Site 2nd-Order Alignment</text>
  <text x="650" y="146" text-anchor="middle" class="body-xs">1. Per-site centered RMS gain norm</text>
  <text x="650" y="158" text-anchor="middle" class="body-xs">2. Top-r PC covariance alignment</text>

  <!-- Covariance Ellipses Illustration -->
  <rect x="571" y="166" width="158" height="106" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.8"/>
  <!-- Left ellipse (raw site k tilted) -->
  <g transform="translate(612, 217)">
    <ellipse cx="0" cy="0" rx="28" ry="11" transform="rotate(-32)" fill="#F5E5DA" fill-opacity="0.7" stroke="#B86B35" stroke-width="1.2"/>
    <ellipse cx="0" cy="0" rx="18" ry="15" transform="rotate(10)" fill="none" stroke="#2B7382" stroke-width="1.1" stroke-dasharray="3,2"/>
    <circle cx="0" cy="0" r="2" fill="#334155"/>
    <text x="0" y="34" text-anchor="middle" class="body-xs" fill="#8C4A22">Raw Σ<tspan baseline-shift="sub" font-size="6.5">k</tspan></text>
  </g>
  <!-- Transform arrow -->
  <line x1="642" y1="217" x2="660" y2="217" stroke="#0F766E" stroke-width="1.4" marker-end="url(#arrTeal)"/>
  <!-- Right ellipse (aligned to Σ_src) -->
  <g transform="translate(692, 217)">
    <ellipse cx="0" cy="0" rx="20" ry="15" transform="rotate(8)" fill="#D5ECEA" fill-opacity="0.75" stroke="#0F766E" stroke-width="1.3"/>
    <ellipse cx="0" cy="0" rx="18" ry="14" transform="rotate(10)" fill="none" stroke="#2B7382" stroke-width="1.0" stroke-dasharray="2.5,2"/>
    <circle cx="0" cy="0" r="2" fill="#0F766E"/>
    <text x="0" y="34" text-anchor="middle" class="body-xs" fill="#0F5C66" font-weight="600">Aligned Σ̄<tspan baseline-shift="sub" font-size="6.5">src</tspan></text>
  </g>
  <text x="650" y="179" text-anchor="middle" class="body-xs" fill="#64748B">Shrinkage guards small sites</text>

  <!-- Shrinkage formula -->
  <rect x="571" y="280" width="158" height="44" rx="4" fill="#F2F8F8"/>
  <text x="650" y="294" text-anchor="middle" class="math">g<tspan baseline-shift="sub" font-size="7">k</tspan> = γ·n<tspan baseline-shift="sub" font-size="7">k</tspan>/(n<tspan baseline-shift="sub" font-size="7">k</tspan>+n<tspan baseline-shift="sub" font-size="7">0</tspan>)</text>
  <text x="650" y="309" text-anchor="middle" class="math">τ<tspan baseline-shift="sub" font-size="7">k</tspan> = n<tspan baseline-shift="sub" font-size="7">k</tspan>/(n<tspan baseline-shift="sub" font-size="7">k</tspan>+n<tspan baseline-shift="sub" font-size="7">0</tspan>),  n<tspan baseline-shift="sub" font-size="7">0</tspan>=40</text>

  <text x="650" y="340" text-anchor="middle" class="body-xs">Small sites → gentle shrinkage</text>
  <text x="650" y="352" text-anchor="middle" class="body-xs">Large sites (e.g. S20) → full align</text>
  <text x="650" y="368" text-anchor="middle" class="badge-teal">DeLong gain: p = 0.0178</text>

  <!-- Arrow C1 -> C2 -->
  <line x1="740" y1="225" x2="755" y2="225" stroke="#2B7382" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <!-- Stage C2: PairDiff + Joint Convex Optimization -->
  <rect x="758" y="96" width="184" height="283" rx="6" fill="#FFFFFF" stroke="#2B7382" stroke-width="1.2"/>
  <rect x="758" y="96" width="184" height="22" rx="6" fill="#0F766E"/>
  <rect x="758" y="111" width="184" height="7" fill="#0F766E"/>
  <text x="850" y="110.5" text-anchor="middle" class="badge-txt">STAGE 2 · PairDiff CONVEX LOSS</text>

  <text x="850" y="133" text-anchor="middle" class="card-hdr">Offset-Free Within-Site Pairs</text>
  <text x="850" y="146" text-anchor="middle" class="body-xs">Cancels 100% additive μ<tspan baseline-shift="sub" font-size="6.5">k</tspan> &amp; prevalence π<tspan baseline-shift="sub" font-size="6.5">k</tspan></text>

  <!-- Pairwise difference vector illustration -->
  <rect x="769" y="155" width="162" height="104" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.8"/>
  <!-- Site A group (left) -->
  <rect x="777" y="164" width="66" height="84" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.7" stroke-dasharray="2.5,2"/>
  <text x="810" y="175" text-anchor="middle" class="body-xs" fill="#64748B">Site k</text>
  <!-- HC dots -->
  <circle cx="793" cy="233" r="3.4" fill="#4A7A9C"/>
  <circle cx="814" cy="236" r="3.4" fill="#4A7A9C"/>
  <!-- MDD dots -->
  <circle cx="796" cy="193" r="3.4" fill="#C85A3F"/>
  <circle cx="822" cy="197" r="3.4" fill="#C85A3F"/>
  <!-- Difference vectors inside site k -->
  <line x1="793" y1="229" x2="796" y2="198" stroke="#0F766E" stroke-width="1.35" marker-end="url(#arrTeal)"/>
  <line x1="814" y1="232" x2="821" y2="202" stroke="#0F766E" stroke-width="1.35" marker-end="url(#arrTeal)"/>
  <line x1="795" y1="229" x2="819" y2="201" stroke="#5FA3AE" stroke-width="1.0" stroke-dasharray="2,2"/>

  <!-- Equals cancellation visual on right -->
  <text x="886" y="186" text-anchor="middle" class="math">z<tspan baseline-shift="sub" font-size="7">i</tspan><tspan baseline-shift="super" font-size="7">(k)</tspan> − z<tspan baseline-shift="sub" font-size="7">j</tspan><tspan baseline-shift="super" font-size="7">(k)</tspan></text>
  <line x1="855" y1="194" x2="917" y2="194" stroke="#CBD5E1" stroke-width="0.8"/>
  <text x="886" y="211" text-anchor="middle" class="body-xs" fill="#8C4A22">+ μ<tspan baseline-shift="sub" font-size="6.5">k</tspan> − μ<tspan baseline-shift="sub" font-size="6.5">k</tspan></text>
  <line x1="867" y1="212" x2="905" y2="203" stroke="#C85A3F" stroke-width="1.15" stroke-linecap="round"/>
  <text x="886" y="229" text-anchor="middle" class="badge-teal">= Pure Disease</text>
  <text x="886" y="241" text-anchor="middle" class="badge-teal">Contrast</text>

  <!-- Full Joint Convex Objective -->
  <rect x="769" y="267" width="162" height="66" rx="5" fill="#E6F4F3" stroke="#9FC5CC" stroke-width="0.85"/>
  <text x="850" y="281" text-anchor="middle" class="badge-teal">JOINT CONVEX OBJECTIVE</text>
  <text x="850" y="297" text-anchor="middle" class="math">min<tspan baseline-shift="sub" font-size="7">W</tspan>  L<tspan baseline-shift="sub" font-size="7">diff</tspan>(W) + L<tspan baseline-shift="sub" font-size="7">orth</tspan>(W) + λ<tspan baseline-shift="sub" font-size="7">2</tspan>‖W‖<tspan baseline-shift="sub" font-size="7">F</tspan>²</text>
  <text x="850" y="313" text-anchor="middle" class="body-xs">Strict convexity → unique global</text>
  <text x="850" y="324" text-anchor="middle" class="body-xs">optimum (zero seed variance)</text>

  <text x="850" y="349" text-anchor="middle" class="body-xs">vs BCE+Orth: DeLong p &lt; 0.0001</text>
  <text x="850" y="366" text-anchor="middle" class="badge-teal">vs Shared ERM: p = 0.0007</text>

  <!-- Arrow C2 -> C3 -->
  <line x1="942" y1="225" x2="957" y2="225" stroke="#2B7382" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <!-- Stage C3: CondMid Target Calibration & 8-View Fusion -->
  <rect x="960" y="96" width="170" height="283" rx="6" fill="#FFFFFF" stroke="#DFC5AD" stroke-width="1"/>
  <rect x="960" y="96" width="170" height="22" rx="6" fill="#FBF2EA"/>
  <rect x="960" y="111" width="170" height="7" fill="#FBF2EA"/>
  <text x="1045" y="110.5" text-anchor="middle" class="badge-warm">STAGE 3 · CondMid &amp; FUSION</text>

  <text x="1045" y="133" text-anchor="middle" class="card-hdr">Damped Target Calibration</text>
  <text x="1045" y="146" text-anchor="middle" class="body-xs">Removes unseen residual shift δ<tspan baseline-shift="sub" font-size="6.5">t</tspan><tspan baseline-shift="super" font-size="6.5">⊥</tspan></text>

  <!-- 1D density shift illustration -->
  <rect x="971" y="155" width="148" height="104" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.8"/>
  <!-- Zero decision line -->
  <line x1="1045" y1="168" x2="1045" y2="245" stroke="#334155" stroke-width="1.0" stroke-dasharray="3,2"/>
  <text x="1045" y="254" text-anchor="middle" class="body-xs" fill="#334155">0</text>
  <!-- Pre-shift target bimodal curve (shifted right) -->
  <path d="M 1018 242 Q 1044 240 1054 205 Q 1063 175 1072 206 Q 1082 232 1092 198 Q 1100 178 1109 224 L 1114 242" fill="#F5E5DA" fill-opacity="0.65" stroke="#B86B35" stroke-width="1.2" stroke-dasharray="3,2"/>
  <!-- Post-shift centered curve -->
  <path d="M 982 242 Q 1002 240 1014 205 Q 1024 176 1034 209 Q 1045 232 1056 207 Q 1066 176 1076 208 Q 1086 240 1104 242" fill="#D5ECEA" fill-opacity="0.65" stroke="#0F766E" stroke-width="1.35"/>
  <!-- Shift arrow -->
  <line x1="1082" y1="173" x2="1049" y2="173" stroke="#C85A3F" stroke-width="1.4" marker-end="url(#arrCrimson)"/>
  <text x="1066" y="167" text-anchor="middle" class="math" fill="#C85A3F">−βm̂<tspan baseline-shift="sub" font-size="6.8">t</tspan></text>

  <!-- Calibration formula -->
  <rect x="971" y="267" width="148" height="46" rx="4" fill="#FBF2EA"/>
  <text x="1045" y="281" text-anchor="middle" class="math">m̂<tspan baseline-shift="sub" font-size="7">t</tspan> = ½(μ̂<tspan baseline-shift="sub" font-size="7">t,1</tspan> + μ̂<tspan baseline-shift="sub" font-size="7">t,0</tspan>)</text>
  <text x="1045" y="296" text-anchor="middle" class="math">ℓ̃<tspan baseline-shift="sub" font-size="7">t</tspan> = ℓ<tspan baseline-shift="sub" font-size="7">t</tspan> − β·m̂<tspan baseline-shift="sub" font-size="7">t</tspan></text>
  <text x="1045" y="308" text-anchor="middle" class="body-xs">Equal-weight 8-view prob. fusion</text>

  <!-- Online fallback pill -->
  <rect x="971" y="321" width="148" height="48" rx="5" fill="#FFFFFF" stroke="#0F766E" stroke-width="0.95"/>
  <text x="1045" y="335" text-anchor="middle" class="badge-teal">GRACEFUL ONLINE MODE</text>
  <text x="1045" y="348" text-anchor="middle" class="body-xs">n<tspan baseline-shift="sub" font-size="6.5">t</tspan> = 1 (zero target pool): β = 0</text>
  <text x="1045" y="361" text-anchor="middle" class="body-xs" font-weight="600" fill="#0F5C66">Still 74.16% MacAUC (&gt; all 17)</text>

  <!-- ==================== PANEL (d): BOTTOM BAR - STRICT NESTED LOSO & CLOSED-FORM INTERPRETABILITY ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="18" y="405" width="1124" height="106" rx="8" fill="#FAFCFD" stroke="#CBD5E1" stroke-width="1"/>
  </g>
  <rect x="18" y="405" width="1124" height="24" rx="8" fill="url(#tealWash)"/>
  <rect x="18" y="422" width="1124" height="7" fill="url(#tealWash)"/>
  <line x1="18" y1="429" x2="1142" y2="429" stroke="#D5E6E9" stroke-width="0.9"/>
  <text x="29" y="420.5" class="panel-hdr">(d) Strict Zero-Leakage Nested LOSO Evaluation &amp; Closed-Form Neurobiological Validation</text>

  <!-- Vertical divider in bottom panel -->
  <line x1="572" y1="436" x2="572" y2="503" stroke="#E2E8F0" stroke-width="1"/>

  <!-- Left half: 120-Pair Nested LOSO Protocol -->
  <g transform="translate(30, 437)">
    <rect x="0" y="0" width="118" height="63" rx="6" fill="#FFFFFF" stroke="#9FC5CC" stroke-width="0.95"/>
    <text x="59" y="16" text-anchor="middle" class="badge-teal">16 OUTER FOLDS</text>
    <text x="59" y="31" text-anchor="middle" class="body-sm" font-weight="700">N = 1,563 Subjects</text>
    <text x="59" y="44" text-anchor="middle" class="body-xs">S04 excluded (strict QC)</text>
    <text x="59" y="56" text-anchor="middle" class="body-xs">1 unseen hospital / fold</text>

    <line x1="120" y1="31" x2="140" y2="31" stroke="#2B7382" stroke-width="1.4" marker-end="url(#arrTeal)"/>

    <rect x="144" y="0" width="176" height="63" rx="6" fill="#FFFFFF" stroke="#DFC5AD" stroke-width="0.95"/>
    <text x="232" y="16" text-anchor="middle" class="badge-warm">15 INNER PSEUDO-TARGETS</text>
    <text x="232" y="31" text-anchor="middle" class="body-sm" font-weight="600">Select (λ<tspan baseline-shift="sub" font-size="7">orth</tspan>, r, β) &amp; (λ, E*)</text>
    <text x="232" y="44" text-anchor="middle" class="body-xs">120 inner folds · zero target labels</text>
    <text x="232" y="56" text-anchor="middle" class="body-xs">Unified 18-method benchmark</text>

    <line x1="322" y1="31" x2="342" y2="31" stroke="#2B7382" stroke-width="1.4" marker-end="url(#arrTeal)"/>

    <rect x="346" y="0" width="184" height="63" rx="6" fill="#E6F4F3" stroke="#0F766E" stroke-width="1.05"/>
    <text x="438" y="16" text-anchor="middle" class="badge-teal">LOCKED TERMINAL CHECKPOINT</text>
    <text x="438" y="31" text-anchor="middle" class="body-sm" font-weight="700" fill="#0F4C5C">Mac AUC 74.60% · Pool 72.40%</text>
    <text x="438" y="44" text-anchor="middle" class="body-xs" fill="#0F5C66">Ranks #1 on 6/6 metrics vs 17 methods</text>
    <text x="438" y="56" text-anchor="middle" class="body-xs" fill="#0F5C66">Beats 17/17 significantly (p ≤ 0.018)</text>
  </g>

  <!-- Right half: Closed-Form Interpretability & Clinical Validation -->
  <g transform="translate(588, 437)">
    <rect x="0" y="0" width="168" height="63" rx="6" fill="#FFFFFF" stroke="#9FC5CC" stroke-width="0.95"/>
    <text x="84" y="16" text-anchor="middle" class="badge-teal">EXACT BACK-PROJECTION</text>
    <text x="84" y="31" text-anchor="middle" class="math" font-size="9.2">W<tspan baseline-shift="sub" font-size="6.6">z</tspan> → w<tspan baseline-shift="sub" font-size="6.6">edge</tspan> = (Z<tspan baseline-shift="super" font-size="6.6">+</tspan>W<tspan baseline-shift="sub" font-size="6.6">z</tspan>)<tspan baseline-shift="super" font-size="6.6">T</tspan> X<tspan baseline-shift="sub" font-size="6.6">edge</tspan></text>
    <text x="84" y="45" text-anchor="middle" class="body-xs">Zero post-hoc approximation</text>
    <text x="84" y="57" text-anchor="middle" class="body-xs">All 4 atlases × 2 geometries</text>

    <line x1="170" y1="31" x2="188" y2="31" stroke="#2B7382" stroke-width="1.4" marker-end="url(#arrTeal)"/>

    <rect x="192" y="0" width="166" height="63" rx="6" fill="#FFFFFF" stroke="#9FC5CC" stroke-width="0.95"/>
    <text x="275" y="16" text-anchor="middle" class="badge-teal">BIOMARKER VALIDATION</text>
    <text x="275" y="31" text-anchor="middle" class="body-sm" font-weight="600">DMN Anchors 27.2% Share</text>
    <text x="275" y="44" text-anchor="middle" class="body-xs">14/16 top edges BH-FDR q &lt; 0.05</text>
    <text x="275" y="56" text-anchor="middle" class="body-xs">Adj. Age + Sex + FD + Education</text>

    <line x1="360" y1="31" x2="378" y2="31" stroke="#2B7382" stroke-width="1.4" marker-end="url(#arrTeal)"/>

    <rect x="382" y="0" width="160" height="63" rx="6" fill="#FBF2EA" stroke="#DFC5AD" stroke-width="0.95"/>
    <text x="462" y="16" text-anchor="middle" class="badge-warm">CLINICAL GENERALIZATION</text>
    <text x="462" y="31" text-anchor="middle" class="body-sm" font-weight="600">FEDN AUC 74.4% · S20 70.1%</text>
    <text x="462" y="44" text-anchor="middle" class="body-xs">HAMD ρ = +0.129 (p = 0.0005)</text>
    <text x="462" y="56" text-anchor="middle" class="body-xs">Invariant to meds &amp; recurrence</text>
  </g>

  <!-- Vertical bridge arrows from Stage 2/3 down to Panel (d) -->
  <line x1="850" y1="391" x2="850" y2="404" stroke="#2B7382" stroke-width="1.4" marker-end="url(#arrTeal)"/>
  <line x1="389" y1="391" x2="389" y2="404" stroke="#B86B35" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#arrSienna)"/>

  <!-- ==================== FOOTER LEGEND STRIP ==================== -->
  <rect x="18" y="520" width="1124" height="24" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.8"/>
  <g transform="translate(32, 532)">
    <circle cx="0" cy="0" r="4" fill="#0F766E"/>
    <text x="9" y="3" class="body-xs">Difference-space &amp; invariant disease pathway</text>

    <circle cx="242" cy="0" r="4" fill="#B86B35"/>
    <text x="251" y="3" class="body-xs">Scanner-shift &amp; nuisance calibration pathway</text>

    <circle cx="486" cy="0" r="4" fill="#4A7A9C"/>
    <text x="495" y="3" class="body-xs">Healthy controls (HC)</text>

    <circle cx="606" cy="0" r="4" fill="#C85A3F"/>
    <text x="615" y="3" class="body-xs">Major depressive disorder (MDD)</text>

    <line x1="775" y1="0" x2="800" y2="0" stroke="#2B7382" stroke-width="1.4" stroke-dasharray="3.5,2.5"/>
    <text x="807" y="3" class="body-xs">Zero-label target projection / nested selection flow</text>
  </g>
</svg>
'''

svg_path = os.path.join(OUT_DIR, "framework.svg")
html_path = os.path.join(OUT_DIR, "framework.html")
pdf_path = os.path.join(OUT_DIR, "framework.pdf")

with open(svg_path, "w", encoding="utf-8") as f:
    f.write(svg_content)

# Exact page size matching 1160 x 555 px at 96dpi -> 12.0833in x 5.78125in
html_content = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: 12.0833in 5.78125in;
    margin: 0;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    width: 1160px;
    height: 555px;
    overflow: hidden;
    background: #FFFFFF;
  }}
  svg {{
    display: block;
    width: 1160px;
    height: 555px;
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
cmd = [
    chrome,
    "--headless=new",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_path}",
    f"file://{html_path}",
]
subprocess.run(cmd, check=True)
print("Rendered vector PDF:", pdf_path, os.path.getsize(pdf_path), "bytes")
