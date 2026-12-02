# Example contracts

Three contracts used by the demo (`streamlit run app.py`). All three are from the **test split**,
so neither the reranker nor the risk rules were tuned on them.

| File | Original file in CUAD v1 |
|---|---|
| `1_eDiets_Co-Branding_Agreement.pdf` | `EdietsComInc_20001030_10QSB_EX-10.4_2606646_EX-10.4_Co-Branding Agreement.pdf` |
| `2_Euromedia_Content_License_Agreement.pdf` | `EuromediaHoldingsCorp_20070215_10SB12G_EX-10.B(01)_525118_EX-10.B(01)_Content License Agreement.pdf` |
| `3_El_Pollo_Loco_Development_Agreement.pdf` | `ElPolloLocoHoldingsInc_20200306_10-K_EX-10.16_12041700_EX-10.16_Development Agreement.pdf` |

They are public SEC filings, taken from the Contract Understanding Atticus Dataset (CUAD) by
The Atticus Project, licensed under CC BY 4.0. Hendrycks, D., Burns, C., Chen, A. and Ball, S.,
"CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review", NeurIPS Datasets and
Benchmarks, 2021. Files were renamed for readability; each is byte-identical to its original.
