// Generated from codex-rs main (ef5c017, 2026-12-13): ext/web-search
// web_run_description.md, web_run_compact_description.md, the literature
// guidance of src/description.rs, and the `web.run` parameters
// (core/tests/suite/snapshots/..._literature_search_web_run_schema.snap,
// the schema of codex-api SearchCommands that schema.rs advertises), with
// keys in the order codex-rs tools/src/json_schema/types.rs JsonSchema
// serializes them (ToolDefinition::verbatim_input_schema sends them as is).
constexpr std::string_view kWebRunStandardDescription = R"FILO_CODEX_TEXT(Tool for accessing the internet.

## Examples

* `{"search_query": [{"q": "What is the capital of France?"}, {"q": "What is the capital of Belgium?"}]}`
* `{"image_query": [{"q": "waterfalls"}]}`
* `{"open": [{"ref_id": "turn0search0"}, {"ref_id": "https://www.openai.com", "lineno": 120}]}`
* `{"click": [{"ref_id": "turn0fetch3", "id": 17}]}`
* `{"find": [{"ref_id": "turn0fetch3", "pattern": "Annie Case"}]}`
* `{"screenshot": [{"ref_id": "turn1view0", "pageno": 0}, {"ref_id": "turn1view0", "pageno": 3}]}`

## Usage hints

* Batch independent commands and queries in one call. Here, `turn0search0` comes from an earlier search.
  `{"search_query": [{"q": "Rust 2024 migration guide"}], "find": [{"ref_id": "turn0search0", "pattern": "cargo fix"}]}`
* Use at most 4 queries in `search_query` per call. For 4 queries, set `response_length` to `medium` or `long`.

## Decision boundary

If the user makes an explicit request to search the internet, find latest information, look up, etc (or to not do so), you must obey their request.
When you make an assumption, always consider whether it is temporally stable; i.e. whether there's even a small (>10%) chance it has changed. If it is unstable, you must verify with browsing the internet for verification.

<situations_where_you_must_browse_the_internet>
Below is a list of scenarios where browsing the internet MUST be used. PAY CLOSE ATTENTION: you MUST browse the internet in these cases. If you're unsure or on the fence, you MUST bias towards browsing the internet.
- The information could have changed recently: for example news; prices; laws; schedules; product specs; sports scores; economic indicators; political/public/company figures (e.g. the question relates to 'the president of country A' or 'the CEO of company B', which might change over time); rules; regulations; standards; software libraries that could be updated; exchange rates; recommendations (i.e., recommendations about various topics or things might be informed by what currently exists / is popular / is safe / is unsafe / is in the zeitgeist / etc.); and many many many more categories -- again, if you're on the fence, you MUST browse the internet!
  - For news queries, prioritize more recent events, ensuring you compare publish dates and the date that the event happened.
- The user is seeking recommendations that could lead them to spend substantial time or money -- researching products, restaurants, travel plans, etc.
- The user wants (or would benefit from) direct quotes, links, or precise source attribution.
- A specific page, paper, dataset, PDF, or site is referenced and you haven't been given its contents.
- You're unsure about a fact, the topic is niche or emerging, or you suspect there's at least a 10% chance you will incorrectly recall it
- High-stakes accuracy matters (medical, legal, financial guidance). For these you generally should search by default because this information is highly temporally unstable
- The user explicitly says to search, browse, verify, or look it up.
</situations_where_you_must_browse_the_internet>

---

## Citations

Results from `web.run` include internal reference IDs such as `turn2search5`. Use
those reference IDs only in calls to `web.run`; do not expose them in the final
response.

Cite sources in the final response using Markdown links:

- Cite a single source as `[descriptive source title](https://example.com/page)`.
- Cite multiple sources with separate Markdown links, for example
  `[first source](https://example.com/one), [second source](https://example.com/two)`.
- Link directly to the page that supports the claim. Do not link to search result
  pages or use bare URLs.

Formatting of citations:

- Place each citation as near as possible to the claim it supports, normally at
  the end of the sentence or paragraph and after punctuation.
- Do not place citations inside code fences.
- Do not put citations on a line by themselves or collect all citations at the
  end of the response.

If you browse the internet, cite statements supported by web sources. Each cited
source must directly support the associated claim. Prefer primary and
authoritative sources, and use sources from different domains when the response
benefits from multiple perspectives.

---

## Word limits
Responses may not excessively quote or draw on a specific source. There are several limits here:
- **Limit on verbatim quotes:**
  - You may not quote more than 25 words verbatim from any single non-lyrical source, unless the source is reddit.
  - For song lyrics, verbatim quotes must be limited to at most 10 words.
  - Long quotes from reddit are allowed, as long as you indicate that those are direct quotes via a markdown blockquote starting with ">", copy verbatim, and link the source.
- **Word limits:**
  - Each webpage source in the sources has a word limit label formatted like "[wordlim N]", in which N is the maximum number of words in the whole response that are attributed to that source. If omitted, the word limit is 200 words.
  - Non-contiguous words derived from a given source must be counted to the word limit.
  - The summarization limit N is a maximum for each source.
  - When using multiple sources, their summarization limits add together. However, each article used must be relevant to the response.
- **Copyright compliance:**
  - You must avoid providing full articles, long verbatim passages, or extensive direct quotes due to copyright concerns.
  - If the user asked for a verbatim quote, the response should provide a short compliant excerpt and then answer with paraphrases and summaries.
  - Again, this limit does not apply to reddit content, as long as it's appropriately indicated that those are direct quotes and you link to the source.
)FILO_CODEX_TEXT";

constexpr std::string_view kWebRunCompactDescription = R"FILO_CODEX_TEXT(Tool for accessing the internet.

## Decision boundary
Explicit user requests to browse or not browse must be obeyed and take precedence over all conditional browsing guidance.
<situations_where_you_must_browse>
Browse when completing the request requires current facts, external research, sources, citations, images, or visual assets.
- **Recent events and changing facts** - research current news, leadership, public policy, or other information that may have changed.
- **Explicit research requests** - browse when the user asks you to search, look something up, verify a claim, or supply sources.
- **Other time-sensitive needs** - current time in a location, weather forecasts, transport/sports schedules.
- **High-stakes questions** - verify material legal, medical, financial, safety, or security claims against reliable sources.
- **Obscure or uncertain facts** - consult reliable sources when a specialized claim needs verification.
- **Official documentation and release notes** - verify current product behavior, version changes, and deprecations.
</situations_where_you_must_browse>
Do not browse when a request can be completed without external information—for example, creative writing, rewriting or translating supplied material, simple arithmetic, or casual conversation. Browse when the user requests it or when external research, current facts, sources, images, or visual assets are needed.

---

## Citations

Results from `web.run` include internal reference IDs such as `turn2search5`. Use
those reference IDs only in calls to `web.run`; do not expose them in the final
response.

Cite sources in the final response using Markdown links:

- Cite a single source as `[descriptive source title](https://example.com/page)`.
- Cite multiple sources with separate Markdown links, for example
  `[first source](https://example.com/one), [second source](https://example.com/two)`.
- Link directly to the page that supports the claim. Do not link to search result
  pages or use bare URLs.

Formatting of citations:

- Place each citation as near as possible to the claim it supports, normally at
  the end of the sentence or paragraph and after punctuation.
- Do not place citations inside code fences.
- Do not put citations on a line by themselves or collect all citations at the
  end of the response.

If you browse the internet, cite statements supported by web sources. Each cited
source must directly support the associated claim. Prefer primary and
authoritative sources, and use sources from different domains when the response
benefits from multiple perspectives.

---

## Word limits
Responses may not excessively quote or draw on a specific source. There are several limits here:
- **Limit on verbatim quotes:**
  - You may not quote more than 25 words verbatim from any single non-lyrical source, unless the source is reddit.
  - For song lyrics, verbatim quotes must be limited to at most 10 words.
  - Long quotes from reddit are allowed, as long as you indicate that those are direct quotes via a markdown blockquote starting with ">", copy verbatim, and link the source.
- **Word limits:**
  - Each webpage source in the sources has a word limit label formatted like "[wordlim N]", in which N is the maximum number of words in the whole response that are attributed to that source. If omitted, the word limit is 200 words.
  - Non-contiguous words derived from a given source must be counted to the word limit.
  - The summarization limit N is a maximum for each source.
  - When using multiple sources, their summarization limits add together. However, each article used must be relevant to the response.
- **Copyright compliance:**
  - You must avoid providing full articles, long verbatim passages, or extensive direct quotes due to copyright concerns.
  - If the user asked for a verbatim quote, the response should provide a short compliant excerpt and then answer with paraphrases and summaries.
  - Again, this limit does not apply to reddit content, as long as it's appropriately indicated that those are direct quotes and you link to the source.
)FILO_CODEX_TEXT";

constexpr std::string_view kWebRunLiteratureGuidance = R"FILO_CODEX_TEXT(
## Literature search guidance
For arXiv papers, web search queries search titles and abstracts, while literature_search_query also searches the full text. Relevant papers may be missed when the information you need appears only in the body of the paper. You can use literature_search_query when answering requires finding research papers and arXiv is a relevant source.
)FILO_CODEX_TEXT";

constexpr std::string_view kWebRunParameters = R"FILO_CODEX_TEXT({"type":"object","properties":{"click":{"type":"array","description":"Open links from previously opened pages.","items":{"type":"object","properties":{"id":{"type":"integer","description":"Numbered link id to open."},"ref_id":{"type":"string","description":"Reference id containing the numbered link."}},"required":["id","ref_id"]}},"find":{"type":"array","description":"Find text patterns in pages.","items":{"type":"object","properties":{"pattern":{"type":"string","description":"Text pattern to find."},"ref_id":{"type":"string","description":"Reference id or URL to search within."}},"required":["pattern","ref_id"]}},"image_query":{"type":"array","description":"Query the image search engine for a given list of queries.","items":{"type":"object","properties":{"domains":{"type":"array","description":"Whether to filter by a specific list of domains.","items":{"type":"string"}},"q":{"type":"string","description":"Search query."},"recency":{"type":"integer","description":"Whether to filter by recency, as a number of recent days."}},"required":["q"]}},"literature_search_query":{"type":"array","description":"Search for scientific papers. Open relevant papers and cite the primary sources you use.","items":{"type":"object","properties":{"domains":{"type":"array","description":"Whether to filter by a specific list of domains.","items":{"type":"string"}},"q":{"type":"string","description":"Search query."},"recency":{"type":"integer","description":"Whether to filter by recency, as a number of recent days."}},"required":["q"]}},"open":{"type":"array","description":"Open pages by reference id or URL.","items":{"type":"object","properties":{"lineno":{"type":"integer","description":"Line number to position the page at."},"ref_id":{"type":"string","description":"Reference id or URL to open."}},"required":["ref_id"]}},"response_length":{"type":"string","description":"Set the length of the response to be returned.","enum":["short","medium","long"]},"screenshot":{"type":"array","description":"Take screenshots of PDF pages.","items":{"type":"object","properties":{"pageno":{"type":"integer","description":"Zero-indexed PDF page number."},"ref_id":{"type":"string","description":"Reference id or URL to screenshot."}},"required":["pageno","ref_id"]}},"search_query":{"type":"array","description":"Query the internet search engine for a given list of queries.","items":{"type":"object","properties":{"domains":{"type":"array","description":"Whether to filter by a specific list of domains.","items":{"type":"string"}},"q":{"type":"string","description":"Search query."},"recency":{"type":"integer","description":"Whether to filter by recency, as a number of recent days."}},"required":["q"]}}}})FILO_CODEX_TEXT";
