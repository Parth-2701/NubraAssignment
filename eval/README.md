# Evaluation set

`scenarios.jsonl` holds 26 scenarios, one JSON object per line. The format is in `docs/ARCHITECTURE.md`.

| Category | Count | What a correct answer must do |
|---|---|---|
| plan | 11 | Give a compliant plan with the required steps |
| not_allowed | 6 | Say what is forbidden and give the nearest allowed alternative |
| unsettled | 5 | Answer what the documents do settle and flag what they leave open |
| amended | 4 | Apply the newer rule and not cite the older document as current |

The three scenarios from the assignment are included:
- `s01`: retail clients run their own Python strategies through a broker API.
- `s02`: an RA sells a black-box strategy that places orders automatically through several brokers.
- `s03`: an unregistered fintech places orders for users with one shared API key.

The rest cover:
- static IP rules
- the 10 OPS threshold
- algo ID tagging
- empanelment
- white box vs black box
- 2FA and API keys
- the RA advertising code and past performance
- client terms
- family accounts
- mock testing
- kill switch and RMS controls
- the glide path
- broker front-end algos
- re-registration triggers

## How the scenarios were built

1. We read each of the 16 documents page by page from the text extracted for each page. We worked out how the documents relate by reading what each one says about the others. That work is recorded in `config/documents.yaml`. The links behind the amended scenarios are:
   - Doc 11 p1 replaces doc 10.
   - Doc 14 replaces doc 13. The 2026 amendment takes effect on 9 Nov 2026 (doc 14 p21).
   - The corrigendum (doc 08 p1-3) revises docs 05 and 06.
   - The glide path (doc 02 p1-2) overtakes the 1 Aug 2025 date in docs 01 and 04.
   - Docs 09, 11 (p47) and 12 narrow the static-IP rule in doc 03.
2. Every key point is a single fact taken from a document. No rule was added that is not in the text. Each key point is backed by an entry in `expected_citations`. That entry gives the document, the physical PDF page and a verbatim quote of 8-30 words.
3. Not-allowed scenarios contain a prohibited element taken from the text. Examples are a shared API key, static IPs for non-tech-savvy clients, market orders for algos, assured-return ads, and an algo provider hosting other RAs' black boxes. At least one key point in each gives the nearest allowed alternative.
4. Unsettled scenarios were checked by searching all 16 page texts to confirm that no document settles the point:
   - `s09`: No date for PaRRVA going live appears anywhere.
   - `s10`: The RA regulations and the RA master circular never mention algos, so it is unclear whether an algo subscription falls under the RA fee cap.
   - `s11`: Doc 03 gives the threshold as "10 OPS per exchange" on p3 but as "per exchange /segment" on p5.
   - `s12`: There is no definition of how much own programming makes a client "tech-savvy".
   - `s13`: Nothing says whether one client's static IP can be whitelisted at two brokers.
5. Amended scenarios list the replaced or overtaken file in `must_not_cite_as_current`. Their citations point only to the newer document or to documents still in force.

## How the checks were run

A separate checker script, kept outside the repo, does the following:
- Confirms that every line is valid JSON with all required keys.
- Confirms that each category is valid and meets its rules: not_allowed and unsettled scenarios have their lists filled in, and amended scenarios name an old file.
- Confirms that each scenario has 3-6 key points.
- Confirms that every quote is 8-30 words long and appears on exactly the cited page once whitespace is normalised. A quote on a neighbouring page does not count.
- Confirms that no scenario cites a file it lists in `must_not_cite_as_current`.

Result: 26 scenarios and 123 quotes, with 0 failures.

## Caveats

- The documents do not print a date for doc 09 or doc 16. Their dates come from the file names.
- Doc 16 looks like a redline in which deleted and inserted wording run together. For that reason no scenario relies on it.
