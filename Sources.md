# ChibiGPT training sources

Scope: English-language literary text for base-model pretraining.

## Source rules

ChibiGPT may use suitable material from Project Gutenberg, Wikisource, or other sources when
the exact work and edition have a documented reuse basis. A platform's name alone is not proof
that a text is reusable in Germany or elsewhere.

Check the underlying work and any separately protected translation, introduction, notes,
illustrations, or editorial material. Record the source, edition, license or public-domain basis,
access date, local filename, and cleaning steps. If rights are unclear, do not use the text.

## Source policies

- [Project Gutenberg license](https://www.gutenberg.org/policy/license)
- [Project Gutenberg permissions](https://www.gutenberg.org/policy/permission.html)
- [Wikisource reuse policy](https://en.wikisource.org/wiki/Wikisource:REUSE)
- [Wikisource licensing policy](https://en.wikisource.org/wiki/Wikisource:Licensing)
- [German Copyright Act, UrhG §64](https://www.gesetze-im-internet.de/urhg/__64.html)
- [German Copyright Act, UrhG §69](https://www.gesetze-im-internet.de/urhg/__69.html)

Project Gutenberg includes works with different rights statuses; check each ebook's notice.
Wikisource includes public-domain and licensed material; some contributions may require
attribution and ShareAlike compliance. German copyright generally lasts for the author's life
plus 70 years, subject to statutory rules and exceptions. This is not legal advice.

## Current raw corpus

The following seven text files are currently present in `data/raw/`. The listed Project
Gutenberg pages identify the source records; the exact downloaded edition and rights notice
should still be checked before redistribution.

1. **Alice's Adventures in Wonderland** — Lewis Carroll, [eBook #11](https://www.gutenberg.org/ebooks/11). Local file: `Alice's Adventures in Wonderland.txt`.
2. **The Adventures of Sherlock Holmes** — Arthur Conan Doyle, [eBook #48320](https://www.gutenberg.org/ebooks/48320). Local file: `The Adventures of Sherlock Holmes.txt`.
3. **The Wonderful Wizard of Oz** — L. Frank Baum, [eBook #55](https://www.gutenberg.org/ebooks/55). Local file: `The Wonderful Wizard of Oz.txt`.
4. **Pride and Prejudice** — Jane Austen, [eBook #1342](https://www.gutenberg.org/ebooks/1342). Local file: `Pride and Prejudice.txt`.
5. **The Time Machine** — H. G. Wells, [eBook #35](https://www.gutenberg.org/ebooks/35). Local file: `The Time Machine.txt`.
6. **Treasure Island** — Robert Louis Stevenson, [eBook #120](https://www.gutenberg.org/ebooks/120). Local file: `Treasure Island.txt`.
7. **The Secret Garden** — Frances Hodgson Burnett, [eBook #113](https://www.gutenberg.org/ebooks/113). Local file: `The Secret Garden.txt`.

The original authors' death dates are not, by themselves, a complete rights assessment of every
edition or contribution. Keep the source notices and check the exact files before publishing
the corpus or model artifacts.

## Cleaning and provenance

The first three files were previously cleaned to remove Gutenberg boilerplate and selected
non-narrative material. The four additional files are present in the raw corpus; their exact
cleaning should be reviewed before training-data redistribution.

For each future addition, record:

- Title, author, publication date, and edition or transcription.
- Source platform, stable page URL, and item identifier.
- Exact license or public-domain basis for relevant jurisdictions.
- Translator, editor, illustrator, and other contributors.
- Access date, local filename, and cleaning or modification notes.
- Required attribution and ShareAlike notices.

## Candidate modern-English sources (reviewed 2026-12-19)

These are source families evaluated for a modern-English supplement. They are not yet
included in the local corpus. Check the exact dataset release, item-level notices, and
attribution requirements before downloading or preprocessing.

### Priority candidates

1. **Mozilla Common Voice Text Language Identification dataset** — This is the
   preferred Common Voice option for ChibiGPT because it is a text-only TSV export, not the
   88.67 GB speech archive. The listed release is 950.41 MB and contains 19 million sentences
   across more than 300 languages, with a `lang` column that allows English-only filtering.
   It contains validated sentence text from Common Voice scripted (v23) and spontaneous (v1)
   projects, including short scripted sentences and full spontaneous transcriptions. Its listed
   license is CC0-1.0. The dataset was created for text-based language identification, so inspect
   the English subset for quality and repetition before training. The repository importer
   `src.import_common_voice` extracts rows where `lang=en` and writes a local provenance file.
   - Dataset page and download: [Mozilla Common Voice Text Language Identification dataset](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882)
   - General Common Voice data rights: [Common Voice data rights](https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/)
   - Sentence guidelines: [Sentence collection guidelines](https://common-voice.github.io/common-voice-docs/en/contribute/guidelines/sentences/)
   - The separate English Scripted Speech 28.0 archive is 88.67 GB; do not download it for this text-only workflow unless there is a specific need.

2. **European Commission / EU-owned English web content and publications** — The Commission's
   general legal notice says EU-owned website content is CC BY 4.0 unless a page or item states
   otherwise. This can provide contemporary explanatory, administrative, policy, and public
   information prose. Exclude third-party quotations, images, and separately credited works;
   retain title, author or institution, source URL, license, and change notices.
   - Legal notice: [European Commission legal notice](https://digital-strategy.ec.europa.eu/en/pages/legal-notice)
   - Publications Office copyright notice: [Publications Office copyright notice](https://op.europa.eu/en/web/about-us/legal-notices/publications-office-of-the-european-union-copyright)

3. **UK public-sector text explicitly marked Open Government Licence (OGL) v3.0** — OGL permits
   copying, adaptation, and commercial or non-commercial reuse when its conditions are met.
   This can add contemporary public-facing and explanatory English. Only use pages/documents
   that actually identify OGL coverage; do not assume every public-sector page is covered.
   Preserve the provider's attribution statement and link to the licence.
   - OGL v3.0: [Open Government Licence 3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)
   - Attribution guidance: [OGL attribution guidance](https://www.nationalarchives.gov.uk/information-management/re-using-public-sector-information/uk-government-licensing-framework/open-government-licence/copyright-notices-attribution-statements/)

### Optional, with additional licensing review

1. **English Wikipedia / Wikimedia text exports** — Current text is useful for broad modern
   vocabulary and factual explanatory prose. Wikimedia text generally carries CC BY-SA 4.0
   and/or GFDL obligations, with exceptions and imported material requiring attention.
   Preserve article/revision attribution and license notices. Because ShareAlike can affect
   redistribution of adapted material, keep this separate until the project's dataset and
   model-artifact licensing approach is reviewed.
   - Data exports: [Wikimedia data dumps](https://meta.wikimedia.org/wiki/Data_dumps)
   - Terms of Use: [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Terms_of_Use)
   - CC BY-SA 4.0: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

### Not a default choice

1. **OpenStax textbooks** — These are contemporary and educational, but OpenStax's current
   licensing guidance describes its textbook library as CC BY-NC-SA 4.0. That is more
   restrictive than CC BY or CC0 and includes a non-commercial condition and ShareAlike.
   Some individual older titles may display different notices, so verify each book's own
   license. Do not add OpenStax content to a general-purpose corpus until the project's
   intended use and model distribution plan are compatible with the exact terms.
   - Licensing guidance: [OpenStax licensing information](https://help.openstax.org/s/article/Licensing-information-of-OpenStax-textbooks)
   - Textbook library: [OpenStax textbook library](https://openstax.org/subjects)

### Collection guidance

For the next corpus version, prioritize CC0 and CC BY 4.0 items with clear item-level
permissions. Use filtered Common Voice English as a short-sentence supplement, and use
contemporary institutional material for longer paragraphs. Keep CC BY-SA and CC BY-NC-SA
sources in separate buckets until their implications have been assessed. Do not scrape
copyrighted news articles, blogs, forums, or general websites merely because they are publicly
readable.

The licensing of trained weights is not automatically settled by the license of the source
texts. The effect of training on model artifacts is a separate legal question; do not label
the resulting weights MIT, CC0, or otherwise freely reusable solely based on this source list.
