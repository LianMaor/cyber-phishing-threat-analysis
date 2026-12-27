# Data

The corpora are downloaded, not committed: `python -m src.m4.download_data` fetches four files into `data/raw/` and verifies their MD5 checksums.

**Source:** A. I. Champa, M. F. Rabbi, M. F. Zibran, *Phishing Email Curated Datasets*, Zenodo, 2023, [doi:10.5281/zenodo.8339691](https://doi.org/10.5281/zenodo.8339691), CC BY 4.0. The authors ask users to cite "Curated Datasets and Feature Analysis for Phishing Email Detection with Machine Learning" (ICMI 2024) and "Why Phishing Emails Escape Detection: A Closer Look at the Failure Points" (ISDFS 2024).

| File | Label 0 | Label 1 | Main period | Use in M4 |
| :--- | ---: | ---: | :--- | :--- |
| `Nazario.csv` | 0 | 1,565 | 2015-2022 | Phishing class |
| `Nigerian_Fraud.csv` | 0 | 3,332 | 2001-2007 | Phishing class (advance-fee fraud) |
| `CEAS_08.csv` | 17,312 | 21,842 | 2008 | Label 0 = legitimate class; label 1 = spam probe only |
| `SpamAssasin.csv` | 4,091 | 1,718 | 2002 | Label 0 = legitimate class; label 1 = spam probe only |

**Label 1 does not mean the same thing in every file.** The Zenodo record does not define it. In CEAS-08 and SpamAssassin, the messages we sampled were general spam such as software and pharmacy adverts. Calling them phishing would train a spam filter, so they are excluded from training and Test and used only as a separate probe.

## Cleaning and split

1. Drop messages with fewer than 5 words, then exact duplicates after normalisation.
2. Remove URLs, addresses, numbers and tokens that identify the collection (such as the Nazario recipient) from the model text.
3. Group near-duplicates (MinHash on 4-word shingles) and messages with the same specific subject, so a campaign or thread never crosses splits.
4. Split by group, stratified by source: 60% Train, 10% Validation, 10% Calibration, 20% Test (seed 42).

| Split | Nazario | Nigerian fraud | CEAS-08 legitimate | SpamAssassin legitimate |
| :--- | ---: | ---: | ---: | ---: |
| Train | 914 | 1,939 | 10,255 | 2,446 |
| Validation | 152 | 323 | 1,710 | 407 |
| Calibration | 153 | 323 | 1,709 | 407 |
| Test | 304 | 647 | 3,418 | 815 |

Final set: 25,922 messages in 13,155 groups. `outputs/m4/split_manifest.csv` records the split of every message by hashed ID.

## Limitations

- **Class and source are tied together.** No source supplies both classes, so a model can partly learn the collection, its era or mailing-list style. See the cross-source test in `docs/M4_ai_integration.md`.
- Legitimate mail is from 2002-2008 and mostly mailing lists; it does not represent modern corporate mail.
- The labels contain noise: a few "phishing" rows are ordinary messages, including a researcher's letter to the corpus owner.
- English only in practice, with no attachments, email authentication results or full headers. Only about 16% of Nazario bodies contain a visible URL, probably because links were lost when HTML was converted to text.
