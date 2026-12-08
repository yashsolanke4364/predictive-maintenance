# Accessibility self-audit

This is a partial self-audit, not a claim of full WCAG 2.2 AA conformance.

## Implemented

- **Risk is not color-only:** badges include icon and text (`CRITICAL`, `HIGH`, `MODERATE`,
  `LOW`), and the sidebar legend gives each threshold.
- **Color palettes:** plots use Okabe-Ito colors. The SHAP direction palette is orange (`#D55E00`)
  and blue (`#0072B2`); categorical colors are selected to remain distinguishable for
  deuteranopia, protanopia, and tritanopia.
- **Chart alternatives:** each Plotly chart supplies descriptive `alt=` text. SHAP contributions
  are also rendered as a table; histogram and capacity chart data have table views; calibration
  data is paired with a table.
- **Widget guidance:** interactive controls include help text where applicable.
- **Lazy chart rendering:** only the selected workflow tab and expanded calibration chart are
  rendered. This avoids initializing Plotly charts in hidden, zero-sized containers.

## Browser checks

Checked the local app in Chromium at a 375 x 812 viewport in both light and dark themes:

- The document remained 375 px wide with no page-level horizontal overflow.
- The scheduler's data grid uses an internal horizontal scroller on the narrow viewport
  (321 px visible width vs. 817 px content width); some columns require horizontal scrolling.
- The first eight keyboard stops included the skip link and labeled sidebar controls. A visible
  focus ring was present on these stops. This was a partial keyboard traversal, not a full audit
  of every workflow or focus state.
- The browser accessibility snapshot exposed the main and sidebar landmarks, skip link, named
  form controls, alert text, and selected tab state. No screen reader was used, so spoken output
  and announcement behavior remain unverified.
- After restarting with lazy rendering enabled, the initial page loaded without Plotly console
  errors. This check covered the initial page, not every chart interaction.

## Measured color contrast

Colors below were read from computed styles in the local browser. Ratios use the WCAG
relative-luminance formula. These are measurements of the listed text/background pairs, not a
pixel-by-pixel audit of every widget or chart.

| Theme and element | Foreground | Background | Contrast |
|---|---|---|---:|
| Light canvas text | `#2F2D2B` | `#FFFFFF` | 13.72:1 |
| Light sidebar text | `#2F2D2B` | `#F8F8F7` | 12.91:1 |
| Light warning text | `#956B0F` | `#FFFAE5` | 4.57:1 |
| Dark canvas text | `#EDEBE8` | `#171614` | 15.20:1 |
| Dark sidebar text | `#EDEBE8` | `#21201D` | 13.69:1 |
| Dark warning text | `#FBD54F` | `#302917` | 10.12:1 |

The local app rendered light by default. Dark mode was checked using Streamlit's
`--theme.base dark` launch override; the app does not provide an in-app theme switch.

## Remaining limitations

- Screen-reader testing, including live announcement and chart navigation, remains outstanding.
- The narrow-screen data grid requires horizontal scrolling; no attempt has been made to hide
  columns or reduce the amount of data.
- Streamlit owns much of the internal markup, focus styling, and ARIA behavior of tabs, tables,
  and widgets. These checks do not replace assistive-technology testing or a formal WCAG audit.
