# Humanization audit: website, documentation, and UI

Reviewed 29 November 2026; updated 1 December 2026. This audit treats “LLM-like” as an editing diagnosis,
not an authorship accusation. No word, punctuation mark, layout, or icon proves
that a model wrote a page. The useful question is whether a pattern makes the
project less specific, less trustworthy, or harder to operate.

## Evidence used

- Large-corpus work finds model-specific lexical preferences, heavier
  nominalization, and systematic rhetorical differences. These are population
  signals, not reliable tests for one sentence: [PNAS, *Do LLMs write like
  humans?*](https://doi.org/10.1073/pnas.2422455122) and [COLING 2025, *Why Does
  ChatGPT “Delve” So Much?*](https://aclanthology.org/2025.coling-main.426/).
- Plain-language guidance supports named actors, concrete verbs, short units of
  thought, and descriptive headings: [U.S. National Archives clear-writing
  principles](https://www.archives.gov/federal-register/write/legal-docs/clear-writing.html)
  and [Digital.gov plain-language guide](https://digital.gov/guides/plain-language).
- Progressive disclosure should keep the common task and its prerequisites
  visible while moving rare detail behind specific labels: [Nielsen Norman
  Group](https://www.nngroup.com/articles/progressive-disclosure/).
- A card is one possible container, not a default information architecture.
  Material Design explicitly recommends simpler grouping when headings,
  whitespace, or dividers are enough: [Material Design card
  guidance](https://m3.material.io/components/cards/guidelines).
- Contrast, reflow, focus, meaningful control names, and color-independent state
  are requirements rather than aesthetic preferences: [WCAG
  2.2](https://www.w3.org/TR/WCAG22/) and [W3C writing for web
  accessibility](https://www.w3.org/WAI/tips/writing/).
- Vercel's interface guidance treats motion as cause-and-effect feedback, asks
  sites to preserve keyboard and deep-link behavior, and requires a reduced-
  motion path: [Web Interface Guidelines](https://vercel.com/design/guidelines).
- Linear's 2026 interface refresh deliberately gives content more weight than
  navigation, uses softer separation, and keeps dense information scannable:
  [Behind the latest design refresh](https://linear.app/now/behind-the-latest-design-refresh).
- Material's motion guidance uses animation to explain hierarchy and change,
  not as ambient decoration: [Understanding
  motion](https://m2.material.io/design/motion/understanding-motion/).
- Comments should explain a constraint, side effect, or reason that the code
  cannot express. They should not repeat a signature or narrate syntax: [PEP
  257](https://peps.python.org/pep-0257/), [PEP
  8](https://peps.python.org/pep-0008/), and [Google technical writing on sample
  code](https://developers.google.com/tech-writing/two/sample-code).

## Baseline diagnosis

The existing site had already been edited against a phrase scanner. That
scanner returned zero flags across the HTML. A separate repository-wide scan
still found 84 uses of “exactly” and hundreds of broad quantifiers such as
“every” and “all.” The mismatch matters: optimizing against a list of taboo
words can remove obvious clichés while leaving unsupported certainty,
over-explanation, generic structure, and visual sameness intact.

The site also tried to serve three readers with one linear chapter sequence.
Beginners received a dense definition wall on the home page; neural-network
users had to pass material they already knew; lab users had to hunt through the
same chapters for commands and limits.

## Findings and changes

### A. Claims, prose, and explanation

| ID | Before revision | Why it read as generated or was hard to follow | Revision |
|---|---|---|---|
| A01 | “works more like a brain than a normal computer” | A broad biological analogy replaces the actual execution model. | Open with the software task and the hardware checks. Biology stays in the optional background page. |
| A02 | “neurons only do work when they send a spike, which can save a lot of energy” | It moves from event-driven execution to an energy claim with no board measurement. | State that the project counts SynOps and has not measured board energy or latency. |
| A03 | “exact software copy of the chip” | “Exact” collapses a software model, reference simulator, and physical FPGA into one thing. | Name `IntegerSim`, the exported PyTorch path, and the boundary of the comparison. |
| A04 | “the chip simulator gave the same answer” used as “on the chip” | The prose alternates between simulator and hardware as if they were interchangeable. | Reserve *simulator* and *software comparison* for software results; use *FPGA* only for physical execution. |
| A05 | “Every network it proposes fits the chip from the start” | Search proposals, pre-training checks, completed exports, and board fit are different states. | Describe the actual sequence: resolve, check, train, export, compare. |
| A06 | “the best one scores the same on the chip as it did in the search” | This claims physical equivalence from software agreement. | Say that recorded exported models matched the repository simulator on the stated clips. |
| A07 | “measures how much each setting matters” | A balanced search can report associations; it does not automatically isolate causal effects. | Use “reports setting comparisons” and keep causal language for matched studies. |
| A08 | “far above” and “beat” around the paper result | Promotional comparison language hides differences in model, preprocessing, and execution. | Present the paper value as context and label the comparison uncontrolled. |
| A09 | The home page mixed validation-selected and highest test scores | Readers could treat the largest number as the selected result. | Label both values and explain which one determined selection. |
| A10 | “goal 90%” sat beside measured values | An arbitrary target looked like evidence or a project requirement. | Remove it from the headline evidence row. |
| A11 | “any dataset” | A custom loader does not make arbitrary tasks or models compatible. | Say “image-shaped classification dataset through `DatasetBundle`.” |
| A12 | “every setting,” “every term,” “every idea” | Repeated completeness claims sound promotional and are brittle as the code changes. | Prefer named scope: search settings, glossary entries, or concepts covered on a specific page. |
| A13 | Repeated “exactly” | The word was often doing the work of evidence. | Keep it only for a defined equality or tested comparison; name the comparison and sample otherwise. |
| A14 | General claims before concrete cases | The reader had to trust an assertion before seeing how it affected a network. | Lead the hardware section with 128 × 128 × 2 = 32,768 input lines versus a 16,000-line limit. |
| A15 | Five definitions before the reader had a task | The home page became a glossary instead of an orientation. | Move definitions to the pages that need them and keep the linked glossary available. |
| A16 | Long paragraphs introduced the chip, neuron, CNN, search, and simulator together | Too many new models had to be held in memory at once. | Give each home section one job and point to the page that teaches the mechanism. |
| A17 | “Why it matters” repeated the promise in four paragraphs | The section restated motivation without changing what the reader could do. | Replace it with scope and a concrete constraint. |
| A18 | The numbered page sequence implied one correct reading order | The three audiences need different prerequisites. | Add three explicit paths and retain the full map as reference. |
| A19 | Forward references appeared after explanations had already begun | “Later” and page letters added navigation work without resolving the current term. | Define the minimum locally; link to deeper material from the sentence that needs it. |
| A20 | Many headings used schoolbook wording (“What this is,” “Why it matters”) | Generic headings carry little information scent. | Use task or claim headings such as “What the project does” and “Why hardware constraints change the search.” |
| A21 | Short slogans gave observations more certainty than their evidence | A memorable line can outlive the qualification beneath it. | Use subject–verb statements with the measurement and limitation in the same block. |
| A22 | Terms such as *deployable*, *chip fit*, and *hardware accuracy* were used broadly | Each can mean shape checks, arithmetic compatibility, simulator agreement, or physical execution. | Name the stage and avoid the umbrella term when the distinction affects interpretation. |
| A23 | SynOps were described as what the chip “spends” | Operation counts are not joules. | Call SynOps an activity-dependent count and state what it omits. |
| A24 | Cause was inferred from options that changed together | Search results are confounded by architecture and training choices. | Use “observed with” or “associated with” until a matched ablation exists. |
| A25 | The site attempted exhaustive novice explanations in every route | Experts had to repeatedly skip basics; beginners still lacked a stable path. | Put the beginner sequence in one route and keep operational pages concise. |
| A26 | “Read it top to bottom” and similar instructions narrated the reading experience | The copy told readers how the explanation was organized instead of giving them the information. | Replace reader choreography with a concrete statement of the task, mechanism, or evidence. |
| A27 | Eight repeated “Problem / Idea / The new problem” transitions | The fixed rhetorical template made unrelated engineering issues sound like parts of a manufactured story. | Use specific labels: Compute cost, Hardware constraint, Training difficulty, Deployment gap, Search space, and Selection risk. |
| A28 | “Every idea comes with a picture you can play with” and similar promises | “Every,” “idea,” and “play with” are vague promotional language; they do not identify what a control changes or what a diagram measures. | Remove the promise. Interactive blocks describe their actual control and output locally. |
| A29 | “Data centers draw as much power as a small town,” “every limit buys something,” and “obeying the chip's rules has not cost accuracy” | These are memorable conclusions without a defined comparison, measurement, or controlled baseline. | State the measured operation, cited estimate, implementation constraint, or comparison boundary directly. |

### B. Information architecture and navigation

| ID | Before revision | Problem | Revision |
|---|---|---|---|
| B01 | Twelve peer links filled the global navigation | Every page looked equally important and the bar overflowed at narrow widths. | Keep five task groups in the bar and move the complete index into “All docs.” |
| B02 | Page letters A–H were the primary navigation vocabulary | Letters help sequence chapters but do not describe a destination. | Use Overview, Learn, Search, Results, and Use the tool. Letters remain inside the complete index. |
| B03 | The home page said “read the pages in order” | It ignored prior knowledge and immediate lab tasks. | Offer routes for lab, NN-experienced, and ML-new readers. |
| B04 | The README opened with features | A reader could not tell whether their model or task was supported. | Put entry points and scope before commands and feature detail. |
| B05 | The guide opened as if every reader already knew the project boundary | New users could run a long search with the wrong mental model. | Add a short scope block and links to the needed prerequisite explanation. |
| B06 | The package README was “file by file” | File order is not the same as a maintainer's task. | Explain the plan boundary and group files by stage. |
| B07 | The home page duplicated large portions of the foundations chapters | It increased reading time without replacing those chapters. | Keep purpose, boundary, one example, workflow, evidence, and routes. |
| B08 | Important caveats were buried in later result prose | The hero could be quoted without the qualification. | Put the FPGA and energy boundary directly under the primary actions. |
| B09 | Reference, glossary, and guide competed with narrative chapters | Lookup tools and learning pages are different modes. | Group them under “Use the tool” and “All docs.” |
| B10 | The site used a uniform page-card grid as its map | Sequential chapters, references, and task guides received equal visual treatment. | Use a plain grouped directory with headings and text links. |
| B11 | Advanced details sometimes appeared before the smallest working story | Readers encountered implementation names before the input-to-result path. | State the workflow first; keep field tables, equations, and source excerpts nearby but secondary. |
| B12 | Some disclosures used generic labels such as “details” | The label did not predict the contents. | Use concrete labels such as “Full statistical method” or “Source excerpt.” |
| B13 | No one-screen statement said what the program cannot do | Readers inferred arbitrary-model support from “configurable.” | Add a supported/out-of-scope comparison on the home page and README. |
| B14 | “Success” could mean a command exited, a model fit limits, or a board ran it | The guide lacked one shared completion vocabulary. | Tie each stage to a named artifact or check. |
| B15 | The global sequence mixed learning and operation | Lab members paid a large navigation tax. | Separate conceptual and task paths while retaining cross-links. |

### C. Visual and UI patterns

| ID | Before revision | Problem | Revision |
|---|---|---|---|
| C01 | “SNN / Silicon” wordmark | It looked like a generic AI-generated startup name rather than the repository. | Use the actual package name, `snnsearch`, with a quiet product descriptor. |
| C02 | Generic ECG/spike squiggle icon | The symbol could mean health, audio, or “AI.” It did not encode the system. | Replace it with a small candidate-search mark: several possible nodes, one selected route, and one output. |
| C03 | Inline data-URI favicon on every page | The icon was hard to maintain and inconsistent with a named asset. | Use one local `assets/mark.svg` everywhere. |
| C04 | Dotted hero texture | It added “technical” decoration without explaining anything. | Use a solid reading surface. |
| C05 | Radial glows behind the page | Decorative gradients made the design feel template-led. | Remove the glows. |
| C06 | Frosted navigation and repeated backdrop blur | Glass effects were used even where no layered context existed. | Use an opaque navigation surface and ordinary borders. |
| C07 | Shadowed demo/card surfaces | Shadows gave every block the same dashboard weight. | Use borders and spacing; reserve a shadow for the open docs menu. |
| C08 | Uniform card grid for the page map | It obscured sequence and priority. | Replace it with a grouped text directory. |
| C09 | Pill-like tags under every card | Tags repeated words from the title and description. | Remove them from the directory treatment. |
| C10 | Uppercase, letter-spaced micro-labels throughout | Repetition created a synthetic “design system” voice and reduced reading speed. | Use sentence case for normal labels; reserve monospace for code and measured values. |
| C11 | Oversized generic hero | The project name arrived before the task and boundary. | Use a task headline, compact actions, and a visible scope note. |
| C12 | Metric cards placed all numbers at equal authority | A paper baseline and selected result looked directly comparable. | Use one evidence row and put the comparison limitation in the same section. |
| C13 | Long nav labels were horizontally clipped on mobile | The content appeared unfinished at the exact width novices are likely to use. | Use compact task groups, an overflow-safe second row, and an explicit menu. |
| C14 | Theme-dependent color names in prose | Prose changed between “blue” and “amber,” which tied meaning to decoration. | Keep meaning in labels and use color only as reinforcement. |
| C15 | Red/green status styling carried strong judgment | Color could dominate the actual violated constraint. | Keep explicit words and values; use restrained color for reinforcement. |
| C16 | Multiple `.verdict` definitions served unrelated components | A shared class could silently change prose callouts when demo controls changed. | Keep result findings and interactive pass/fail states as separate component concepts. |
| C17 | Reveal-on-scroll code remained after content was made always visible | Dead behavior suggests iterative generated scaffolding and adds maintenance cost. | Remove the reveal function and initialization. |
| C18 | External fonts were requested although the final stack can use system fonts | The request added latency and weakened offline behavior. | Remove Google Font links and use system UI and monospace stacks. |
| C19 | Repeated rounded/contained components made every section look interactive | Readers had to inspect containers to discover whether they did anything. | Keep containers for demos, code, tables, or a real comparison; use plain flow elsewhere. |
| C20 | Page chrome had no obvious repository identity | The visual brand overrode the actual tool name. | Put `snnsearch` first and “HiAER-Spike classifier search” second. |
| C21 | Warm beige page color, gold dark-theme accent, then an overcorrection to blue | The palette suggested a generic “editorial technology” template and gave the interface a louder identity than the technical content. | Use black and translucent white glass in dark mode; invert those values in light mode. Reserve color for data and status. |
| C22 | Square corners on navigation, controls, demos, tables, and disclosures | Repeating one hard-edged treatment made unlike components feel generated from one primitive. | Use modest radii according to role: compact controls, larger demo panels, and plain prose with no container. |
| C23 | Prose, reference blocks, and interactive demos had similar borders and surface weight | Readers could not tell what was operable without inspecting each block. | Keep prose in the page flow; give demos a two-surface instrument layout with controls separated from output. |
| C24 | Range sliders used four-pixel rectangular thumbs | The controls looked like unfinished browser-theme overrides and were hard to target. | Use circular 16-pixel thumbs, a visible track, and larger mobile targets. |
| C25 | Long pages had section highlighting only in the desktop table of contents | A reader on a narrow screen had no persistent sense of progress. | Add a two-pixel reading-progress line to the shared navigation. |
| C26 | Hover and selected states varied across buttons, tabs, rows, and reading paths | Interaction feedback felt incidental rather than designed. | Use monochrome inversion, restrained background changes, and short cause-and-effect transitions. |
| C27 | Motion could easily become another decorative “dynamic” effect | Scroll reveals and ambient animation would add activity without information. | Limit motion to direct feedback and progress; honor `prefers-reduced-motion`. |
| C28 | The first monochrome “glass” pass used a broad gray fill with hard vertical separators | On a black page, the opaque gradient read as gunmetal rather than transparent glass. | Lower the fill opacity, place subtle light behind the surface, soften internal dividers, and add narrow reflected and inset edge highlights. |
| C29 | Static highlights still left large panels looking like tinted metal | Glass needs a changing reflection and visible material behind it; a gray gradient alone cannot create refraction. | Use a near-clear fill, a gradient border, visible background detail, and a pointer-tracked specular highlight. |
| C30 | Glass surfaces sat over a nearly featureless black background | Without visible detail behind the blur, transparency was impossible to distinguish from a dark fill. | Add a low-contrast monochrome contour field, use smoked translucent panels, soften the blur, and strengthen the rounded rim to match the supplied reference. |
| C31 | A fully monochrome interface removed useful distinctions between concepts, interactions, and data | When every cue is white or gray, readers must rely on shape and position alone, and animated demos lose visual focus. | Use violet on heading and term text, cyan for interaction, and pink for secondary data; keep surfaces and primary controls monochrome. |
| C32 | Bright contour lines, white panel fill, and large moving highlights compounded inside glass panels | The overlapping layers washed muted text into the background and made whole demos look fogged over. | Reduce the contour opacity, lower the dark-mode fill and rim intensity, halve the blur, and constrain moving highlights to low-opacity color. |
| C33 | Compact metric rows inherited the generic glossary rule for every nested `span` | Glossary terms became block elements inside the grid, splitting labels and stretching dotted underlines across an entire column. | Exclude metric rows from automatic glossary wrapping, target only direct label children, restore outer-cell padding, and keep desktop metric labels on one line. |
| C34 | Section titles relied on light-violet text for prominence | The hue reduced contrast while doing little to separate the title from nearby prose. | Return title text to the theme's highest-contrast color and create hierarchy with weight, spacing, a diffused pastel halo, and a luminous reflection line. |
| C35 | The first structural title treatment painted its border gradient across the full light-mode heading | The large saturated rectangle overwhelmed the page and exposed the dark-mode purple palette where it did not fit. | Remove the heading fill and use semantic theme tokens: teal/blue/rose in light mode and violet/cyan/pink in dark mode. |
| C36 | Replacing the filled heading with a hard vertical rail still looked unrelated to the liquid-glass system | The rigid marker solved contrast but introduced a new visual language. | Use no heading container or hard border; borrow the site's existing soft glow and reflected-gradient vocabulary instead. |
| C37 | The supported/out-of-scope prose comparison was rendered as two large glass cards | Static lists gained the visual weight of interactive tools, and the light-mode refraction obscured their text. | Remove glass behavior from the scope comparison and use two plain columns separated by one quiet rule. |
| C38 | Audience-path rows combined table dividers, rounded hover cards, and a hover-only black rail | The row changed visual language on hover, labels looked detached, and the three paths did not scan as one set. | Use consistent plain rows, a small glass badge for each audience label, aligned content columns, and no full-row hover treatment. |

### D. README, guide, and code comments

| ID | Before revision | Problem | Revision |
|---|---|---|---|
| D01 | README feature: “Any dataset” | Overstated the abstraction boundary. | Limit the claim to image-shaped classification via `DatasetBundle`. |
| D02 | README feature: comparison against simulator and FPGA | It implied every run reached physical hardware. | Separate software comparison from board execution. |
| D03 | Commands appeared before model/task scope | Users could invest time before learning their task was unsupported. | Move scope above the command table. |
| D04 | GUIDE described the winner as checked “against the chip's simulator” without defining the boundary | “Chip” made the check sound physical. | Name the integer simulator and add the boundary in the introduction. |
| D05 | GUIDE assumed one level of prior knowledge | It did not say which conceptual page a new user needed. | Add three reader-specific prerequisites. |
| D06 | Package map called SynOps an “energy proxy” | The label encourages physical interpretations the metric cannot support. | Call it an activity-dependent operation count. |
| D07 | Front-end source header claimed functions mirrored Python “line-for-line” | The implementation is a behavioral port, not literally the same code. | Say what is ported and point to the numerical comparison test. |
| D08 | Front-end comment emphasized “SAME” in capitals | Assertion and typography substituted for the test contract. | Name `tests/test_snn_port.js` and the behavior it compares. |
| D09 | Shared script had the same reference comment twice | Duplication is a typical generated-edit artifact. | Remove the duplicate while rebuilding navigation. |
| D10 | Comments used large decorative divider blocks | They add scroll without adding a constraint. | Keep short section labels where they aid navigation; remove promotional headers. |
| D11 | Some comments narrated the next line | Obvious narration hides the comments that explain chip-specific behavior. | Retain rationale, invariants, units, and compatibility constraints. |
| D12 | “Everything else reads the plan” | The absolute was concise but not literally useful to a maintainer. | Name the model builder, checks, and structural cost calculations. |
| D13 | README and site used different product names | The repository, package, and wordmark felt like separate projects. | Use `snnsearch` consistently; keep the repository slug only where needed. |
| D14 | The prose scanner's zero count was treated as a quality result | Phrase absence does not measure clarity or evidence. | Keep pattern scans as prompts and use task/scope review as the acceptance criterion. |
| D15 | Citations and precise figures could be repeated without local provenance | A copied number can outlive its qualification. | Link results to protocol and keep uncontrolled comparisons explicitly labeled. |

## Audience acceptance checks

The revision should be tested as three short teach-backs, not with a claim that
it “works for everyone.”

1. **Lab user:** locate the input-line limit, run `summary`, identify the failed
   layer or field, and explain what a clean simulator comparison does *not*
   establish.
2. **NN user new to SNNs:** explain the persistent membrane state, the time
   dimension, the chip's fire/reset/leak/integrate order, and what the loss reads.
3. **ML beginner:** explain training versus test data, describe one artificial
   neuron, and trace input → state → spike → class decision without using an
   undefined term.

## Remaining work that needs evidence, not copy editing

- Physical-board execution, latency, and power/energy for the reported model.
- Repeated seeds and paired predictions for uncertainty claims.
- Matched ablations before assigning causal effects to pooling or another
  setting.
- A real first-use session with one reader from each audience. Record where
  they hesitate; do not infer comprehension from page length or the absence of
  jargon flags.
