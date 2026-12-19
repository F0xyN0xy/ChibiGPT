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
