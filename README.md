# Temporal Prediksjon + Out-of-Order Batch-DCH + Quadtree Video Studio

**2-kolonners IEEE-artikkel (22 sider, forfatter: Gemini, AI made by Google):** [`dch_prediction_ieee_paper.pdf`](dch_prediction_ieee_paper.pdf) · LaTeX: [`dch_prediction_ieee_paper.tex`](dch_prediction_ieee_paper.tex)

Komplett, frittstående forskningskodebase og to-fase **Tkinter GUI + CLI** (`python main.py`) som måler **out-of-order anker-batching** ($`[F_0, F_d, F_{2d}, \dots]`$, mellomrom $`g = d - 1`$) over ekte lokal **TCP (`127.0.0.1`)** med klient-side **reorder-buffer**.

Prosjektet tester systematisk:

1. **Komplett 2×2 kodek-matrise (`Huffman ∈ {Av, På}` × `Quadtree ∈ {Av, På}`):**
   - `raw_flat` — ingen Huffman, ingen Quadtree (rå flate bytes)
   - `raw_qt` — kun Temporal Quadtree (`SKIP` uendrede/nær-null blader, rå bytes for resten)
   - `huff_flat` — kun adaptiv kanonisk Batch-Huffman (flate rammer)
   - `huff_qt_skip` — Huffman + Quadtree (`SKIP` + 1 felles Huffman-kodebok)
   - `huff_qt_dual` — Huffman + Quadtree (`SKIP` + to separate kodebøker for `CALM`/`HOT`)
   - `huff_qt_hybrid` — tilgjengelig i kodek, GUI og CLI (`--matrix`)
2. **9 bit-deterministiske prediktorer** (ren vektorisert NumPy `float64 → clip(floor(x + 0.5), 0, 255)` `uint8`, kryssverifisert til `max_diff = 0` mot `scipy.interpolate`):
   - `prev_hold`, `nearest`, `linear`, `linear_extrap`, `catmull_rom`, `pchip`, `akima`, `cubic_natural`, `bspline_cubic`
3. **Out-of-order batch-bredde (`8`, `16`, `32` og `64` bit → $`k = 1, 2, 4, 8`$ bilder per pakke)** mot ankeravstand $`d \in \{1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24\}`$.
4. **Eksplisitt testing av maksimal trygg avstand $`d_{\max}`$:** PSNR-terskler ($`40 / 35 / 30 / 25\,\text{dB}`$), tapsfri entropi-kryssing $`H_0(d) \le H_0(d=1)`$, faktisk TCP-trådrate mot $`d=1`$, lossy **drop-gap** (`0` gap-byte på linja), lukket-sløyfe nær-tapsfri $`\mathrm{tol} = \pm 2`$ (**null drift**), og klipp-/bufferspenn-grensen $`(k - 1)\cdot d < N`$.

> **Verifisert eksperimentomfang:** **`540`** vektoriserte prediksjonskurver (del A) + **`2 368`** TCP-tabellrader (**`2 284`** faktiske live TCP-kjøringer + `84` eksakt kopierte overlappsrader i del C2 fra del B og C; **`2 242`** unike parameterkonfigurasjoner). Total kjøretid: **`2 132,4 s`** (`Windows 11`, Python `3.13.14`). **`0` CRC32-feil**, 100 % bit-eksakt tapsfrihet i alle `1 282` tapsfrie rader, og `max |e| = 2` i alle `156` nær-tapsfrie rader.

---

## Hovedfunn (kort oppsummert)

- **Tapsfri naturvideo — out-of-order kubiske splines SLÅR sekvensiell $`d=1`$ Batch-DCH!** På de 3 ekte naturklippene (`264` bilder, `9,28125 MiB` rådata, `huff_qt_dual`) gir $`d=2`$ med `catmull_rom` **`2,718×`** ved `16-bit` (mot `2,691×` ved $`d=1`$, topp reorder-buffer bare **`5` bilder = `0,33 s` @ 15 FPS**), **`2,607×`** ved `8-bit` (**+6,2 %** mot `2,454×`), og `cubic_natural` gir **`1,947×`** ved `64-bit, d=4` (**+6,6 %** mot `1,826×`).
- **Lavere-ordens prediktorer taper tapsfritt mot $`d=1`$** på naturvideo (`16-bit, d=2`): `linear = 2,612×`, `bspline_cubic = 2,547×`, `linear_extrap = 2,292×`, `nearest = prev_hold = 2,258×`.
- **Skarpe syntetiske klipp straffer splines:** På `dynamisk` og `rolig` skaper kubiske splines ringing over skarpe kanter og brå skift (`cubic_natural` faller til `4,80×` / `7,01×` mot `prev_hold`/`nearest` på `10,00×` / `14,42×` ved `d=2, 16b`). Over hele 6-videokorpuset (`528` bilder, `18,5625 MiB`) vinner **`pchip` (`3,494×`)** og **`akima` (`3,481×`)** fordi begge demper oversving.
- **32-bit tar igjen og slår 16-bit ved stor avstand ($`d \ge 6`$):** For `linear` (`huff_qt_dual`, tapsfritt korpus) leder `16-bit` ved $`d \in \{1, 2, 4\}`$, men **`32-bit` tar over ved $`d=6`$ (`2,891×` vs `2,876×`)** og drar fra helt til $`d=16`$ (`2,519×` vs `2,336×`), mens `64-bit` ved $`d=16`$ sprenger klipplengden ($`\text{span} = 7 \times 16 = 112 \ge 88`$).
- **Maksimal trygg avstand $`d_{\max}`$ avhenger sterkt av bevegelse:**
  - `natur_nordlys`: $`d_{\max}(\ge 30\,\text{dB}) = 6`$, $`d_{\max}(H_0 \le H_0(1)) = 4`$ (`catmull_rom`/`cubic_natural`/`pchip`/`akima`)
  - `natur_fossefall`: $`d_{\max}(\ge 30\,\text{dB}) = 4`$, $`d_{\max}(H_0 \le H_0(1)) = 4`$
  - `natur_solnedgang`: kun **`pchip` (`30,50 dB`)** og **`akima` (`30,03 dB`)** holder $`\ge 30\,\text{dB}`$ ved $`d=2`$ ($`d_{\max} = 2`$)
  - Syntetisk (`dynamisk`, `rolig`, `stress`): $`d_{\max} = 1`$ for både $`\ge 30\,\text{dB}`$ og $`H_0 \le H_0(1)`$
- **Lokal spline matcher global spline med 9,7× mindre buffer:** I lossy `drop-gap` (`16-bit, d=4`, 3 naturklipp) gir global `cubic_natural` `32,46 dB` men krever **`87` bilder buffer (`5,80 s` @ 15 FPS)**, mens lokal `catmull_rom` gir **`32,21 dB` med bare `9` bilder (`0,60 s`)** og `pchip` gir **`31,96 dB` med `9` bilder**.
- **Nær-tapsfri lukket sløyfe ($`\mathrm{tol} = \pm 2`$, null drift):** Med 100 % tapsfrie ankre og `SKIP` på gap-blader innenfor $`|F_t - P_t| \le 2`$ hopper `pchip` ved $`d=2`$ over **`65,5 %`** av alle gap-blokker på naturvideo — og løfter TCP-raten fra `2,710×` (snitt `2,718×`, `57,76 dB`) ved $`d=1`$ til **`2,946×` (snitt `2,956×`, `58,72 dB`, +8,8 %)**! Uten Huffman (`raw_qt`) løfter `pchip` ved $`d=4`$ raten fra `1,274×` til **`1,585×` (snitt `1,599×`, +25,2 %)**.
- **Lossy Drop-Gap (`0` gap-byte på linja):** Ved `16-bit, d=4, linear` krymper hele korpuset (`18,5625 MiB`) til **`2,225 MiB` (`8,341×`)** med `huff_qt_dual` (og `27,438×` ved $`d=24`$). På `rolig` når $`d=24`$ **`59,03×`** (`16-bit`), **`73,24×`** (`32-bit`) og **`87,01×`** (`64-bit`).

---

## Hurtigstart (Windows PowerShell)

```powershell
cd C:\dev\delta_huffman_video_prediction

# 1. Start interaktiv to-fase GUI (standard: 16-bit, d=2, linear, Huff + QT-Dual)
python main.py

# 2. GUI med naturvideo, kubisk spline og lossy drop-gap
python main.py --preset natur_nordlys --bits 16 --stride 4 --predictor catmull_rom --drop-gap

# 3. GUI uten Huffman (kun Temporal Quadtree + B-Spline)
python main.py --preset natur_fossefall --bits 16 --stride 4 --predictor bspline_cubic --no-huffman --qt-mode skip

# 4. CLI: kjør hele 2x2 kodek-matrisen (6 varianter inkl. hybrid)
python main.py --no-gui --preset natur_solnedgang --bits 16 --stride 2 --predictor pchip --matrix

# 5. CLI: sammenlign alle 9 prediktorer ved samme stride og bitbredde
python main.py --no-gui --preset natur_nordlys --bits 16 --stride 2 --compare-predictors

# 6. CLI: avstandssveip d_max (d = 1, 2, 3, 4, 6, 8, 12, 16, 24)
python main.py --no-gui --preset natur_solnedgang --bits 16 --predictor pchip --sweep-stride
python main.py --no-gui --preset rolig --bits 16 --predictor linear --drop-gap --sweep-stride

# 7. Kjør enhets-, SciPy-ekvivalens- og TCP round-trip-tester
python test_prediction_codec.py

# 8. Reproduser hele eksperimentpakken og regenerer alle 10 grafer
python run_experiments.py
python plot_results.py
```

Avhengigheter: Python 3.10+ (testet på `3.13.14`), `numpy`, `scipy` (kun for enhetstester), `matplotlib`, `Pillow`, `tkinter`.

---

## Arkitektur og out-of-order `DHVP`-protokoll

For et videoklipp med $`N`$ bilder ($`t = 0, 1, \dots, N-1`$) og ankeravstand $`d \ge 1`$ (mellomrom $`g = d - 1`$) deles bildene i to disjunkte mengder (`pin_last=True` sikrer alltid høyre endepunkt for interpolasjon):

```math
\mathcal{A} = \{0, d, 2d, \dots, \lfloor (N-1)/d \rfloor d\} \cup \{N - 1\}, \qquad
\mathcal{G} = \{0, 1, \dots, N-1\} \setminus \mathcal{A}
```

- **Anker-strøm (`PASS_ANCHOR = 0`):** Ankre $`A_0, A_1, \dots, A_{M-1}`$ samles i **strided** $`W`$-bits byte-lane-batches ($`W \in \{8, 16, 32, 64\}`$, $`k = W / 8 \in \{1, 2, 4, 8\}`$ ankre per pakke) og kodes tapsfritt som temporale anker-deltaer $`A_j - A_{j-1}`$ med egen adaptiv Huffman-kodebok.
- **Gap-strøm (`PASS_GAP_RESIDUAL = 1` / `PASS_GAP_DROP = 2`):** Så snart mottakerens reorder-buffer inneholder den høyeste nødvendige ankerindeksen $`r(t)`$ for et gap-bilde $`t \in \mathcal{G}`$, beregnes prediksjonen $`P_t`$ deterministisk på begge sider:
  - **Tapsfri (`tol = 0`):** Residualen $`R_t = (F_t - P_t) \bmod 256`$ sendes i en egen separat Huffman-strøm, flettet (*interleaved*) mellom anker-batchene for minimal bufferlatens.
  - **Nær-tapsfri lukket sløyfe (`tol > 0`):** Når $`d > 1`$ forblir **alle ankre 100 % tapsfrie** (`tol_anchor = 0`). Kun gap-blader i Quadtree der $`\max |F_t - P_t| \le \mathrm{tol}`$ merkes `SKIP` og rekonstrueres som $`\hat{F}_t = P_t`$. Siden ingen prediktor bruker gap-bilder som input, kan feil **aldri** forplante seg til neste intervall ($`\hat{A}_j = A_j`$ for alle $`j`$, og $`\max |F_t - \hat{F}_t| \le \mathrm{tol}`$ for alle $`t \in \mathcal{G}`$).
  - **Lossy Drop-Gap (`--drop-gap`):** Sender `0` byte for alle gap-bilder (`gap_wire_bytes = 0`). Mottakeren syntetiserer klare gap-bilder fortløpende så snart anker-batchen ankommer, noe som gir eksakt strømmende bufferstørrelse $`\text{Buf} = k \cdot d`$ for 2-punkts interpolasjon (`linear`, `nearest`).
- **Pakkeheader (`DHVP`, fast `56` byte big-endian + `2m` byte `uint16 frame_ids`):**
  Struct-format `>4sIHHBBBBBBBBBBHIIIIIIII` med `PASS_ANCHOR`/`PASS_GAP_RESIDUAL`/`PASS_GAP_DROP`, `FLAG_USE_HUFFMAN = 0x40`, `FLAG_ESCAPE_SINGLETONS = 0x80`, CRC32 per bilde/batch og eksplisitte visningsindekser (`frame_ids`) for eksakt rekkefølgegjenoppretting. *(Merk: Den ekstra `frame_ids`-tabellen gjør at `d=1, 16-bit, huff_qt_dual` får `60 B` header mot `52 B` i `DHVQ`, slik at referanseraten er `3,786×` mot `3,788×`.)*

**Lukket-sløyfe feilgaranti (`tol > 0`, $`d > 1`$) og teoretisk batch-spenn:**

```math
\hat{A}_j = A_j \;\;\forall j, \qquad
\max_{x,y,c} |F_t(x,y,c) - \hat{F}_t(x,y,c)| \le \mathrm{tol} \;\;\forall t \in \mathcal{G}
```

```math
\mathrm{span}(W, d) = (k - 1)\cdot d, \qquad k = W / 8
```

Når $`\mathrm{span}(W, d) \ge N`$, spenner én enkelt anker-batch over hele klippet (f.eks. `64-bit` ved $`d=16`$ på $`N=88`$: $`\mathrm{span} = 7 \times 16 = 112 \ge 88`$).

![Out-of-order DHVP-sendeplan og Reorder-Buffer Pareto](results/charts/08_ooo_schedule_and_reorder_buffer.png)

---

## Matematikk for de 9 prediktorene

For et gap-bilde $`t \in (A_i, A_{i+1})`$ setter vi intervallengden $`h_i = A_{i+1} - A_i`$, normalisert posisjon $`u = (t - A_i) / h_i \in (0, 1)`$, og sekanthelning $`\delta_i = (A_{i+1} - A_i)^{-1}(F_{A_{i+1}} - F_{A_i})`$. Alle prediktorer evalueres piksel- og kanalvis i IEEE-754 `float64` og kvantiseres bit-deterministisk (uten banker's rounding):

```math
P_t = \mathrm{clip}(\lfloor \tilde{P}_t + 0.5 \rfloor,\, 0,\, 255) \in \{0, \dots, 255\}
```

| Prediktor | Type | Stencil (ankre) | $`r(t)`$ offset | Formel / helningsregel |
| :--- | :--- | :--- | :---: | :--- |
| `prev_hold` | Kausal 0.-orden | $`\{i\}`$ | $`i`$ | $`\tilde{P}_t = F_{A_i}`$ |
| `nearest` | 0.-orden nabo | $`\{i, i+1\}`$ | $`i+1`$ | $`F_{A_i}`$ hvis $`u \le 0.5`$, ellers $`F_{A_{i+1}}`$ |
| `linear` | 1.-orden interp. | $`\{i, i+1\}`$ | $`i+1`$ | $`(1 - u) F_{A_i} + u F_{A_{i+1}}`$ |
| `linear_extrap` | Kausal ekstrap. | $`\{i-1, i\}`$ | $`i`$ | $`F_{A_i} + \delta_{i-1}(t - A_i)`$ (hold for $`i=0`$) |
| `catmull_rom` | Kardinal kubisk Hermite | $`\{i-1, i, i+1, i+2\}`$ | $`i+2`$ | Sentral ikke-uniform sekanthelning $`m_k = \frac{F_{A_{k+1}} - F_{A_{k-1}}}{A_{k+1} - A_{k-1}}`$ |
| `pchip` | Monoton kubisk (Fritsch–Carlson) | $`\{i-1, i, i+1, i+2\}`$ | $`i+2`$ | Vektet harmonisk snitt når $`\delta_{k-1}\delta_k > 0`$, ellers $`m_k = 0`$ |
| `akima` | Robust lokal kubisk | $`\{i-2, \dots, i+3\}`$ | $`i+3`$ | $`w_1 = |\delta_{k+1} - \delta_k|,\; w_2 = |\delta_{k-1} - \delta_{k-2}|`$ |
| `cubic_natural` | Global $`C^2`$ spline | $`\{0, \dots, M-1\}`$ | $`M-1`$ | Tridiagonalt Thomas-system med $`S''(A_0) = S''(A_{M-1}) = 0`$ |
| `bspline_cubic` | Glattende kubisk B-spline | $`\{i-1, i, i+1, i+2\}`$ | $`i+2`$ | $`\frac{1}{6}[(1-u)^3 F_{i-1} + (3u^3-6u^2+4)F_i + (-3u^3+3u^2+3u+1)F_{i+1} + u^3 F_{i+2}]`$ |

De kubiske Hermite-prediktorene (`catmull_rom`, `pchip`, `akima`) deler samme basis på $`u \in [0, 1]`$:

```math
H(u) = (2u^3 - 3u^2 + 1) F_{A_i} + (u^3 - 2u^2 + u) h_i m_i + (-2u^3 + 3u^2) F_{A_{i+1}} + (u^3 - u^2) h_i m_{i+1}
```

For `pchip` (Fritsch–Carlson, identisk med `scipy.interpolate.PchipInterpolator`) settes vektene $`w_1 = 2 h_k + h_{k-1}`$ og $`w_2 = h_k + 2 h_{k-1}`$:

```math
m_k = \begin{cases}
\frac{w_1 + w_2}{w_1 / \delta_{k-1} + w_2 / \delta_k}, & \delta_{k-1}\delta_k > 0 \\
0, & \delta_{k-1}\delta_k \le 0
\end{cases}
```

Alle 8 lokale prediktorer slices direkte til sitt lokale stencil-vindu (prefix-invariant, verifisert i [`test_prediction_codec.py`](test_prediction_codec.py)), mens `cubic_natural`, `pchip` og `akima` er verifisert til `max_diff = 0` mot `scipy.interpolate` også over ujevnt haleintervall (`[0, 4, 8, 12, 16, 20, 24, 25]`).

---

## Verifiserte eksperimentresultater

**Korpus:** 6 videoer × `88` bilder (`128×96×3`, `36 864 B/bilde`) = **`528` bilder (`19 464 192 B` = `18,5625 MiB` rådata)**. De 3 ekte naturklippene (`01_nordlys_fjord.dhclip`, `02_fossefall_skog.dhclip`, `03_solnedgang_hav.dhclip`) utgjør **`264` bilder (`9,28125 MiB` rådata)**.

![Visuelt galleri over alle 6 testvideoer](results/charts/06_video_corpus_gallery.png)

### 1. Maksimal trygg avstand $`d_{\max}`$ og prediksjonskvalitet (del A — 540 kurver)

![Prediksjonskvalitet, entropi og d_max](results/charts/01_predictor_distance_dmax.png)

Tabellen viser største testede $`d \in \{1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24\}`$ som fortsatt oppfyller gap-PSNR-terskelen eller kombinert 0.-ordens entropi $`H_0(d) \le H_0(d=1)`$:

| Video (`H0(d=1)`) | Prediktor | $`d_{\max}`$ (35 dB) | $`d_{\max}`$ (30 dB) | $`d_{\max}`$ (25 dB) | $`d_{\max}`$ ($`H_0 \le H_0(1)`$) | Gap-PSNR $`d=2`$ | Gap-PSNR $`d=4`$ | Gap-PSNR $`d=8`$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`natur_nordlys`** (`3,716 b/B`) | `catmull_rom` | **4** | **6** | **16** | **4** | 39,34 dB | 35,18 dB | 27,40 dB |
| | `cubic_natural` | **4** | **6** | 12 | **4** | 39,24 dB | **35,85 dB** | 26,94 dB |
| | `akima` | 3 | **6** | **16** | **4** | **39,37 dB** | 34,50 dB | 27,50 dB |
| | `pchip` | 3 | **6** | **16** | **4** | 39,29 dB | 34,67 dB | 27,57 dB |
| | `linear` | 3 | **6** | **16** | 3 | 38,70 dB | 34,04 dB | **27,74 dB** |
| | `bspline_cubic` | 3 | 4 | 12 | 3 | 38,30 dB | 32,87 dB | 27,39 dB |
| | `nearest` | 1 | 3 | 8 | 1 | 32,09 dB | 29,91 dB | 26,05 dB |
| | `prev_hold` | 1 | 2 | 4 | 1 | 32,09 dB | 26,96 dB | 22,78 dB |
| | `linear_extrap` | 1 | 2 | 4 | 1 | 32,88 dB | 25,56 dB | 21,30 dB |
| **`natur_fossefall`** (`3,611 b/B`) | `pchip` | 1 | **4** | **24** | **4** | **34,43 dB** | 31,69 dB | 28,19 dB |
| | `linear` | 1 | **4** | **24** | **4** | 34,38 dB | **31,74 dB** | 28,45 dB |
| | `catmull_rom` / `akima` | 1 | **4** | **24** | **4** | 34,33 / 34,37 | 31,72 / 31,64 | 28,00 / 28,11 |
| | `cubic_natural` | 1 | **4** | **24** | **4** | 34,10 dB | 31,62 dB | 27,63 dB |
| | `bspline_cubic` | 1 | **4** | **24** | 3 | 34,33 dB | 31,47 dB | **28,55 dB** |
| | `nearest` / `prev_hold` | 1 | 3 / 2 | 20 / 10 | 1 | 31,46 dB | 29,88 / 28,25 | 27,41 / 25,68 |
| | `linear_extrap` | 1 | 2 | 4 | 1 | 30,16 dB | 26,01 dB | 23,78 dB |
| **`natur_solnedgang`** (`3,669 b/B`) | `pchip` | 1 | **2** | **4** | **2** | **30,50 dB** | 25,59 dB | 20,96 dB |
| | `akima` | 1 | **2** | **4** | **2** | **30,03 dB** | 25,51 dB | 20,91 dB |
| | `catmull_rom` | 1 | 1 | **4** | **2** | 29,89 dB | 25,78 dB | 20,66 dB |
| | `cubic_natural` | 1 | 1 | **4** | **2** | 29,58 dB | **25,95 dB** | 20,15 dB |
| | `linear` | 1 | 1 | **4** | **2** | 29,78 dB | 25,36 dB | **21,06 dB** |
| | `bspline_cubic` | 1 | 1 | 3 | 1 | 29,61 dB | 24,72 dB | 20,97 dB |
| | `nearest` / `prev_hold` | 1 | 1 | 2 | 1 | 25,84 dB | 23,12 / 20,89 | 20,54 / 18,35 |
| | `linear_extrap` | 1 | 1 | 2 | 1 | 25,01 dB | 19,36 dB | 16,15 dB |

*(Ingen video nådde $`d_{\max}(\ge 40\,\text{dB}) > 1`$ på rene gap-bilder; syntetiske klipp har $`d_{\max} = 1`$ for $`\ge 30\,\text{dB}`$ og $`H_0`$, med beste gap-PSNR ved $`d=2`$: `rolig` `26,37 dB` (`linear`, $`d_{\max}(25\,\text{dB}) = 3`$), `dynamisk` `19,59 dB` (`bspline_cubic`), `stress` `18,50 dB` (`akima`).)*

---

### 2. Komplett 2×2 kodek-matrise × 9 prediktorer (del B — `d=2`, `16-bit`, 100 % tapsfri)

![2x2 kodek-matrise og 9 prediktorer](results/charts/02_factorial_2x2_predictors.png)

Byte-vektet kompresjonsrate (`sum(raw) / sum(wire)`) over alle 6 videoer (`18,5625 MiB` rådata), pluss kolonne for de 3 naturklippene (`9,28125 MiB`) med `huff_qt_dual`:

| Prediktor | `raw_flat` | `raw_qt` | `huff_flat` | `huff_qt_skip` | `huff_qt_dual` (alle 6) | `huff_qt_dual` (3 natur) | Topp buffer (latens @15) | Snitt FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Referanse `d=1` (in-order)* | *0,999×* | *1,446×* | *3,368×* | *—* | *3,786×* | *2,691×* | *2 f (72 KiB, 0,13 s)* | *—* |
| **`pchip`** | 0,999× | 1,317× | **3,203×** | **3,387×** | **3,494×** | 2,686× | 5 f (180 KiB, 0,33 s) | 42,0 |
| **`akima`** | 0,999× | 1,318× | 3,193× | 3,376× | 3,481× | **2,707×** | 7 f (252 KiB, 0,47 s) | 36,8 |
| `linear` | 0,999× | 1,320× | 3,133× | 3,311× | 3,430× | 2,612× | 5 f (180 KiB, 0,33 s) | 45,2 |
| **`catmull_rom`** | 0,999× | 1,262× | 3,072× | 3,222× | 3,327× | **2,718×** | 5 f (180 KiB, 0,33 s) | 42,3 |
| `bspline_cubic` | 0,999× | 1,293× | 2,958× | 3,111× | 3,227× | 2,547× | 5 f (180 KiB, 0,33 s) | 41,4 |
| `prev_hold` | 0,999× | **1,378×** | 2,895× | 3,068× | 3,173× | 2,258× | **3 f (108 KiB, 0,20 s)** | 45,9 |
| `nearest` | 0,999× | **1,378×** | 2,895× | 3,068× | 3,173× | 2,258× | 5 f (180 KiB, 0,33 s) | **47,2** |
| `cubic_natural` | 0,999× | 1,206× | 2,919× | 3,030× | 3,132× | **2,713×** | 46 f (1656 KiB, 3,07 s) | 39,5 |
| `linear_extrap` | 0,999× | 1,296× | 2,819× | 2,961× | 3,062× | 2,292× | **3 f (108 KiB, 0,20 s)** | 44,9 |

**Vinner per video (`d=2`, `16-bit`, `huff_qt_dual`, tapsfri):**
- `natur_nordlys` (`d=1: 2,58×`): **`cubic_natural = 2,74×`**, `catmull_rom = 2,72×`, `akima = 2,70×`, `pchip = 2,67×` *(dårligst: `nearest = 2,13×`)*
- `natur_fossefall` (`d=1: 2,90×`): **`catmull_rom = 2,93×`**, `akima = 2,92×`, `cubic_natural = 2,89×`, `pchip = 2,88×` *(dårligst: `linear_extrap = 2,53×`)*
- `natur_solnedgang` (`d=1: 2,61×`): `cubic_natural = 2,54×`, `catmull_rom = 2,54×`, `akima = 2,53×`, `pchip = 2,53×` *(dårligst: `nearest = 2,16×`)*
- `dynamisk` (`d=1: 12,00×`): **`prev_hold = 10,00×`**, `nearest = 10,00×`, `linear = 7,72×` *(dårligst: `cubic_natural = 4,80×`)*
- `rolig` (`d=1: 19,36×`): **`prev_hold = 14,42×`**, `nearest = 14,42×`, `linear = 11,07×` *(dårligst: `cubic_natural = 7,01×`)*
- `stress` (`d=1: 2,99×`): **`pchip = 2,65×`**, `akima = 2,63×`, `linear = 2,63×` *(dårligst: `cubic_natural = 2,18×`)*

![Per-video 6x9 varmekart, wire-byte-oppdeling og live TCP FPS](results/charts/09_per_video_heatmap_and_wire_breakdown.png)

*Anker- vs. gap-strøm (`pchip, d=2, 16-bit`, korpus):* Med `huff_qt_dual` krymper hele korpuset fra `18,56 MiB` til **`5,31 MiB`** (`3,39 MiB` ankre + bare **`1,92 MiB`** gap-residualer — **43 % mindre enn anker-strømmen**, med kun `3,5 %` samlet overhead for header, Quadtree-tre og Huffman-tabeller). Alle 9 prediktorer kjører i sanntid over live TCP (`36,8–47,2 FPS`).

---

### 3. Out-of-order batch-bredde (`8/16/32/64` bit) × avstand $`d`$ (del C & C2)

![Out-of-order batching mot avstand](results/charts/03_ooo_batch_vs_distance.png)

**Korpus tapsfri (`linear`, `huff_qt_dual`, `528` bilder — topp reorder-buffer og teoretisk batch-spenn i parentes):**

| Avstand $`d`$ | Gap $`g`$ | `8-bit` ($`k=1`$) | `16-bit` ($`k=2`$) | `32-bit` ($`k=4`$) | `64-bit` ($`k=8`$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** *(in-order)* | 0 | 3,502× (`buf=1, sp=0`) | **3,786×** (`buf=2, sp=1`) | 3,516× (`buf=4, sp=3`) | 2,729× (`buf=8, sp=7`) |
| **`2`** | 1 | 3,360× (`buf=2, sp=0`) | **3,430×** (`buf=5, sp=2`) | 3,140× (`buf=11, sp=6`) | 2,495× (`buf=23, sp=14`) |
| **`4`** | 3 | 2,770× (`buf=2, sp=0`) | **3,063×** (`buf=5, sp=4`) | 2,978× (`buf=9, sp=12`) | 2,394× (`buf=18, sp=28`) |
| **`6`** *(kryssing!)* | 5 | 2,452× (`buf=2, sp=0`) | 2,876× (`buf=5, sp=6`) | **2,891×** (`buf=9, sp=18`) | 2,355× (`buf=17, sp=42`) |
| **`8`** | 7 | 2,218× (`buf=2, sp=0`) | 2,663× (`buf=5, sp=8`) | **2,723×** (`buf=9, sp=24`) | 2,208× (`buf=15, sp=56`) |
| **`12`** | 11 | 2,044× (`buf=2, sp=0`) | 2,505× (`buf=5, sp=12`) | **2,670×** (`buf=9, sp=36`) | 2,280× (`buf=15, sp=84`) |
| **`16`** | 15 | 1,850× (`buf=2, sp=0`) | 2,336× (`buf=5, sp=16`) | **2,519×** (`buf=8, sp=48`) | 2,193× (`buf=14, sp=112 >= 88!`) |

**Naturvideo tapsfri (`huff_qt_dual`, `264` bilder, del C2 — fet skrift slår $`d=1`$):**

| Bitbredde | $`d=1`$ (baseline) | $`d=2`$ `linear` | $`d=2`$ `catmull_rom` | $`d=2`$ `pchip` | $`d=2`$ `cubic_natural` | $`d=4`$ `catmull_rom` | $`d=4`$ `cubic_natural` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8-bit`** | 2,454× | **2,513×** | **2,607×** (+6,2 %) | **2,591×** | **2,591×** | 2,375× | 2,439× |
| **`16-bit`** | 2,691× | 2,612× | **2,718×** (+1,0 %) | 2,686× | **2,713×** | 2,547× | 2,609× |
| **`32-bit`** | 2,479× | 2,348× | 2,432× | 2,395× | 2,439× | 2,385× | 2,447× |
| **`64-bit`** | 1,826× | **1,829×** | **1,911×** | **1,844×** | **1,925×** | **1,857×** | **1,947×** (+6,6 %) |

*Merk om buffer i tapsfri vs. drop-gap modus:* I tapsfri modus flushes gap-pakker fortløpende mellom anker-batchene (`5` bilder for `16-bit linear`), mens i `drop-gap`-modus må mottakeren holde anker-batchen og syntetisere hele gap-vinduet ($`\text{Buf} = k \cdot d`$, opptil `48` bilder for `16-bit, d=24` og `87` bilder for global `cubic_natural`).

---

### 4. Lossy Drop-Gap (`0` gap-byte) og nær-tapsfri $`\mathrm{tol} = \pm 2`$ (del D & E)

![Lossy drop-gap og nær-tapsfri tol=2](results/charts/04_drop_gap_rd_and_tol2.png)

**Lossy Drop-Gap — hele korpuset (`16-bit`, `linear`, `huff_qt_dual`, `0` gap-byte på linja):**

| Avstand $`d`$ | Wire-størrelse | Total TCP-rate | Buffer (latens @15) | Snitt PSNR (3 natur) | Snitt PSNR (alle 6) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | 3,392 MiB | 5,473× | 4 f (0,27 s) | 37,40 dB | 30,98 dB |
| `3` | 2,667 MiB | 6,960× | 6 f (0,40 s) | 34,05 dB | 28,03 dB |
| `4` | 2,225 MiB | 8,341× | 8 f (0,53 s) | 31,69 dB | 26,30 dB |
| `6` | 1,676 MiB | 11,076× | 12 f (0,80 s) | 28,33 dB | 23,61 dB |
| `8` | 1,361 MiB | 13,638× | 16 f (1,07 s) | 26,39 dB | 22,13 dB |
| `12` | 1,007 MiB | 18,427× | 24 f (1,60 s) | 24,57 dB | 20,48 dB |
| `16` | 0,915 MiB | 20,281× | 32 f (2,13 s) | 24,49 dB | 20,08 dB |
| `24` | 0,677 MiB | **27,438×** | 48 f (3,20 s) | 23,21 dB | 18,93 dB |

2×2-dekomponering i `drop-gap` (`d=4, 16-bit, linear`, korpus): `raw_flat = 3,823×` (`4,856 MiB`) → `raw_qt = 4,403×` (`4,216 MiB`) → `huff_flat = 8,034×` (`2,311 MiB`) → **`huff_qt_dual = 8,341×` (`2,225 MiB`)**. På `rolig` ved $`d=24`$ (`17,43 dB`): `8b = 53,77×`, `16b = 59,03×`, `32b = 73,24×`, **`64b = 87,01×` (`37 284 B` for 88 bilder!)**.

**Drop-Gap prediktor-sammenligning på naturvideo (`16-bit, huff_qt_dual`, samme anker-rate for alle 9):**
- Ved $`d=2`$ (`3,927×`): **`pchip 37,85 dB` (`buf=5f`)**, `akima 37,70 dB` (`6f`), `catmull_rom 37,63 dB` (`5f`), `cubic_natural 37,42 dB` (`87f`), `linear 37,40 dB` (`4f`), `bspline_cubic 37,19 dB` (`5f`), `nearest 32,91 dB` (`4f`), `prev_hold 32,91 dB` (`3f`), `linear_extrap 32,46 dB` (`3f`).
- Ved $`d=4`$ (`6,191×`): **`cubic_natural 32,46 dB` (`buf=87f / 5,80 s`)**, **`catmull_rom 32,21 dB` (`buf=9f / 0,60 s` — 9,7× mindre buffer!)**, `pchip 31,96 dB` (`9f`), `akima 31,87 dB` (`11f`), `linear 31,69 dB` (`8f`), `bspline_cubic 31,00 dB` (`9f`), `nearest 28,95 dB` (`8f`), `prev_hold 26,68 dB` (`7f`), `linear_extrap 24,96 dB` (`7f`).

**Lukket-sløyfe nær-tapsfri $`\mathrm{tol} = \pm 2`$ (`16-bit`, 3 naturvideoer, ankre 100 % tapsfrie, garantert $`\max|e| = 2`$):**

| Kodek | Prediktor | $`d`$ | Gap `SKIP` | Rate (byte-vektet) | Rate (snitt 3 klipp) | Slutt-PSNR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_qt` | `linear` *(ref)* | 1 | 0,0 % | 1,274× | 1,277× | 57,76 dB |
| `raw_qt` | `linear` | 2 / 4 | 58,9 % / 46,5 % | 1,430× / 1,535× | 1,431× / 1,552× | 58,91 / 58,44 dB |
| `raw_qt` | **`pchip`** | 2 / **4** | **65,5 %** / 49,3 % | 1,500× / **1,585×** | 1,500× / **1,599×** | 58,72 / 58,40 dB |
| `huff_qt_skip` | `linear` *(ref)* | 1 | 0,0 % | 2,710× | 2,718× | 57,76 dB |
| `huff_qt_skip` | `nearest` | 2 / 4 | 38,4 % / 32,4 % | 2,328× / 2,302× | 2,347× / 2,316× | 60,21 / 59,26 dB |
| `huff_qt_skip` | `bspline_cubic` | 2 / 4 | 55,8 % / 43,1 % | 2,716× / 2,516× | 2,733× / 2,546× | 59,47 / 58,62 dB |
| `huff_qt_skip` | `linear` | 2 / 4 | 58,9 % / 46,5 % | 2,797× / 2,704× | 2,810× / 2,732× | 58,91 / 58,44 dB |
| `huff_qt_skip` | **`pchip`** | **2** / 4 / 8 | **65,5 %** / 49,3 % / 35,0 % | **2,946×** / **2,818×** / 2,458× | **2,956×** / **2,843×** / 2,487× | 58,72 / 58,40 / 58,71 dB |

---

### 5. Visuell sammenligning, `d_max`-nedbrytning og 90-bilders hale-sjekk

**Predikerte bilder og feilkart på `Solnedgang` (`t=22, d=4`):**

![Visuell sammenligning av prediksjon og feilkart](results/charts/05_visual_predictions_errors.png)

**Kontrast — jevn naturvideo (`Nordlys`) vs. skarpe syntetiske kanter (`Dynamisk`, `t=22, d=4`):**
På `Nordlys` løfter `cubic_natural` PSNR med **+7,2 dB** over `nearest` (`36,6 dB`, `Zero = 57 %`, `H0 = 2,43 b/B` mot `29,4 dB`, `4,27 b/B`). På `Dynamisk` skaper de samme kubiske splinene tydelige spøkelsesbilder og Gibbs-ringing (`Zero` faller fra `90 %` til `28 %`, `H0` øker fra `0,85` til `4,19 b/B`), mens monoton `pchip` fjerner oversvinget helt (`Zero = 82 %`, `1,54 b/B`).

![Splines på Nordlys vs ringing på Dynamisk](results/charts/07_visual_nordlys_vs_dynamisk_splines.png)

**Visuell `d_max`-nedbrytning (`d = 1..24`) og ekte 1D piksel-splines:**

![Visuell d_max-nedbrytning og ekte 1D piksel-splines](results/charts/10_distance_breakdown_and_1d_splines.png)

Ekstra sjekk på ikke-delelig klipplengde **`90` bilder** (`natur_solnedgang`, `d=4`, `24` ankre + `66` gap, `pchip`, `huff_qt_dual`, tapsfri):

| Bitbredde | Pakker | Topp buffer | TCP-rate | CRC32-feil | Eksakt tapsfri |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `8-bit` | 90 | 3 f | 2,160× | 0 | Ja |
| `16-bit` | 45 | 5 f | **2,341×** | 0 | Ja |
| `32-bit` | 23 | 10 f | 2,225× | 0 | Ja |
| `64-bit` | 12 | 18 f | 1,684× | 0 | Ja |

---

## Interaktivt GUI Studio (`python main.py`)

- **Fase 1 (Live out-of-order TCP-strøm):** Sender anker-batches og gap-residualer over lokal loopback-TCP i sanntid med live statistikk for sendt rekkefølge, reorder-buffer, prediksjons-PSNR og wire-bytes.
- **Fase 2 (Oppsummering + synkronisert spoling):**
  - Tidslinje-scrubber med `Spill/Pause` og snarvei til bildet med størst prediksjonsfeil (`⚠ Verste feil`).
  - **5 høyrevisninger:** `Predikert (uten residual)`, `Feilkart |F - P| (×4.5)`, `ΔQuadtree-kart`, `Dybdekart (32→4)` og `Dekodet (CRC32)`.
  - **3 klikkbare bunngrafer:** Klikk på et bilde for å spole direkte dit.
  - **3 trådsikre popup-dialoger** (kjørt i bakgrunnstråd med `queue.Queue`):
    - `⚡ 2×2 Matrise` — kjører alle kodekkombinasjoner (`Huffman × Quadtree`) på valgt video/avstand
    - `🔍 9 Prediktorer` — rangerer alle 9 prediktorer med PSNR, entropi, rate og buffer
    - `📏 Avstand d_max` — sveiper $`d = 1 \dots 24`$ og viser når PSNR, entropi eller batch-spenn bryter sammen

---

## Prosjektstruktur og datafiler

- [`main.py`](main.py) — CLI og GUI-inngangspunkt (`--no-gui`, `--matrix`, `--compare-predictors`, `--sweep-stride`, `--bits`, `--stride`, `--predictor`, `--huffman`/`--no-huffman`, `--qt-mode`, `--tol`, `--drop-gap`, `--escape`/`--no-escape`, `--preset`, `--video`, `--frames`, `--gray`, `--fps`)
- [`gui/app.py`](gui/app.py) — `PredictionVideoStudioApp` (to-fase Tkinter studio + 3 popup-dialoger)
- [`codec/predictors.py`](codec/predictors.py) — Alle 9 vektoriserte prediktorer, lokal stencil-slicing, ankerplan (`build_anchor_schedule`), `d_max`/spenn-hjelpere og PPM-feilkart
- [`codec/protocol.py`](codec/protocol.py) — Fast 56-byte `DHVP`-header + `uint16 frame_ids`
- [`codec/quadtree.py`](codec/quadtree.py) — Temporal Quadtree (`SKIP` / `CALM` / `HOT`)
- [`codec/batch_huffman.py`](codec/batch_huffman.py) — 8/16/32/64-bits byte-lane adaptiv kanonisk Huffman med singleton-escape
- [`network/stream_nodes.py`](network/stream_nodes.py) — Live TCP-server/klient, `plan_out_of_order_schedule`, separate anker-/gap-kodebøker, klient-side reorder-buffer
- [`test_prediction_codec.py`](test_prediction_codec.py) — Enhets-, SciPy-ekvivalens-, prefix-invarians- og TCP-tester
- [`run_experiments.py`](run_experiments.py) — Komplett benchmark-motor (del A–F) med checkpointing
- [`plot_results.py`](plot_results.py) — Genererer alle 10 norske grafer i `results/charts/` (`--extra-only` for kun `06`–`10`)
- [`plot_results_en.py`](plot_results_en.py) — Genererer alle 9 engelske 210-DPI IEEE-figurer i `results/charts_en/`
- **2-kolonners IEEE-artikkel** *(forfatter: Gemini, AI made by Google — 22 sider, 7 formelle teoremer/bevis, 27 referanser, 10 tabeller og 9 210-DPI figurer plassert etter referansene, 0 `Overfull \hbox`):*
  - [`dch_prediction_ieee_paper.pdf`](dch_prediction_ieee_paper.pdf) (`3,70 MiB`, ferdig kompilert med `tectonic`)
  - [`dch_prediction_ieee_paper.tex`](dch_prediction_ieee_paper.tex) (`IEEEtran` LaTeX-kilde)
- **Rådata og CSV-tabeller:**
  - [`results/experiment_results.json`](results/experiment_results.json) (4,42 MB — alle deltabeller + metadata)
  - [`results/summary_factorial.csv`](results/summary_factorial.csv) (del B: 2×2 × 9 prediktorer)
  - [`results/summary_batch_stride.csv`](results/summary_batch_stride.csv) (del C: 8/16/32/64b × avstand $`d`$)
  - [`results/summary_drop_gap.csv`](results/summary_drop_gap.csv) (del D: lossy drop-gap)
- **Grafer (10 stk., alle innebygd ovenfor):**
  - [`results/charts/01_predictor_distance_dmax.png`](results/charts/01_predictor_distance_dmax.png)
  - [`results/charts/02_factorial_2x2_predictors.png`](results/charts/02_factorial_2x2_predictors.png)
  - [`results/charts/03_ooo_batch_vs_distance.png`](results/charts/03_ooo_batch_vs_distance.png)
  - [`results/charts/04_drop_gap_rd_and_tol2.png`](results/charts/04_drop_gap_rd_and_tol2.png)
  - [`results/charts/05_visual_predictions_errors.png`](results/charts/05_visual_predictions_errors.png)
  - [`results/charts/06_video_corpus_gallery.png`](results/charts/06_video_corpus_gallery.png)
  - [`results/charts/07_visual_nordlys_vs_dynamisk_splines.png`](results/charts/07_visual_nordlys_vs_dynamisk_splines.png)
  - [`results/charts/08_ooo_schedule_and_reorder_buffer.png`](results/charts/08_ooo_schedule_and_reorder_buffer.png)
  - [`results/charts/09_per_video_heatmap_and_wire_breakdown.png`](results/charts/09_per_video_heatmap_and_wire_breakdown.png)
  - [`results/charts/10_distance_breakdown_and_1d_splines.png`](results/charts/10_distance_breakdown_and_1d_splines.png)
