# Label audit — instructions given to the annotator

These are the written conventions applied to each MIMIC-IV-ECG machine report in the label audits
(audit A: development of the v2 rules; audit C: blinded check of the v2 rules on new reports).
The annotator was a large language model (Claude, Anthropic). It judged the **text of the report**,
not the tracing. In audit C the outputs of the rules were not shown to the annotator, and its
annotations were fixed before the rule outputs (`audit_key_C.csv`) were opened.

**Task.** For each report, mark (1) each of the 11 labels that the report **asserts**, following the
conventions below. Leave empty if absent.

**Reference.** AHA/ACCF/HRS recommendations for the standardization and interpretation of the ECG
(Mason 2007; parts III–VI, 2009), the fourth universal definition of myocardial infarction
(Thygesen 2018), and the ACC/AHA/HRS bradycardia and conduction guideline (Kusumoto 2019).

**Uncertainty.** "possible", "consider", "borderline", "questionable", "suggests" before the diagnosis → 0.
"probable" → 1. "cannot rule out", "rule out" → 0.

**Negation.** "no longer", "not", "no evidence of", "resolved", … → 0.

| Label | Convention |
|---|---|
| NORM | 1 only if the report says "normal ECG" AND mentions none of the other 10 labels. "otherwise normal ECG" → 0. "Borderline ECG" / "Abnormal ECG" are not labels. |
| AFIB | Atrial fibrillation or atrial flutter. |
| AVB | First-degree (PR > 200 ms, including "prolonged PR interval"), second-degree (Mobitz I/II, Wenckebach) or third-degree AV block. "borderline prolonged PR" → 0. The 2:1 conduction of a flutter is not an AV block. |
| LVH | Left ventricular hypertrophy ("LVH", including "LVH with secondary repolarization"). |
| STT_ISCH | PRIMARY ST-T abnormalities: non-specific or suggestive of ischaemia/injury (ST elevation or depression, T inversion or abnormality, tall T waves). Do NOT count SECONDARY abnormalities ("due to" LVH, bundle branch block, conduction delay, pacing; "LVH with ST-T changes"), early repolarization, normal variants, juvenile T waves. "may be due to hypertrophy and/or ischemia" → 1 (ischaemia not excluded). |
| MI | Infarction of any age ("age undetermined", "old", "acute"); STEMI. |
| RBBB / LBBB | Right / left bundle branch block, complete or incomplete. |
| FASC | Left anterior or posterior fascicular block ("fascicular block", "hemiblock"). |
| STACH / SBRAD | Sinus tachycardia / sinus bradycardia only (not atrial tachycardia, etc.). |

Columns of the grid: one column per label (1 = asserted), `done` (x when the row is finished),
`uncertain` (x if the text is ambiguous, with a comment).
