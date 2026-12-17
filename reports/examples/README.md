# Example answers (s01-s03)

Real pipeline outputs (live models, no cache) saved as `s01.json`, `s02.json`, `s03.json`. Every citation was checked on its page by the pipeline (`quote_on_page`) and passed the semantic verifier. Key points come from `eval/scenarios.jsonl`. Status: covered / partial / not covered. This run is honest about gaps; it did not reach full coverage.

## s01 (broker lets retail clients run own Python strategies)
1. Tech-savvy clients; registration only above the OPS threshold: covered. 03 p3 "If a client wishes to place orders at a speed exceeding the Threshold Order Per Second (OPS) i.e. 10 OPS, they must register their algorithm".
2. Sub-threshold orders tagged as algo orders with the generic ID: partial. Orders must be tagged with the exchange identifier (01 p2); the generic ID 99999 and the predefined API key are not stated.
3. Unique client API key plus broker-whitelisted static IP, no open APIs, static IP for tech-savvy only: covered. 11 p46 "put in place system, processes and policies to ensure that open API are not permitted"; 12 p1-2 limit static IP to tech-savvy clients.
4. OAuth/2FA and daily logout: partial. OAuth/2FA covered (03 p6, 11 p46); daily logout not covered.
5. Tech-savvy undertaking, penalty: partial. Undertaking and no-recourse wording covered (12 p2 "shall take an undertaking from such clients"); the per-client penalty is not covered.
6. Monitor and reject orders above the OPS limit, route through RMS: covered. 03 p3 "the broker shall reject/ not accept/not process any orders exceeding the OPS limit"; 11 p48 "routed through electronic / automated risk management system".

## s02 (RA selling a black-box options strategy via three brokers)
1. Registered as RA and keeps a research report per algo: covered. 09 p2 "the Algo Provider shall Register as a Research Analyst and maintain a detailed research report for each such algo".
2. RA must also become an exchange-empanelled Algo Provider: covered. 09 p2 "any RA wishing to deploy any Black Box Algo shall be required to become an Algo Provider".
3. Hosted on broker servers, broker principal: covered. 09 p2 "all Algos developed by Algo Providers need to be hosted on the Trading Member's server".
4. Each broker registers the algo; same algo ID reused through another broker: partial. Broker permission per algo covered (11 p47); reuse of the existing algo ID not covered.
5. No modification; fresh registration; RA certificate renewal / Deemed Surrendered: covered. 11 p18 "apply for fresh registration in case of any change in logic governing the algo"; 11 p15 "renew their RA certificate prior to expiry ... else the Algo".
6. RA cannot execute trades or take credentials: partial. Listed under not_allowed, but its citation is the broker-server hosting rule (09 p2), not the RA rule on page 60 of document 15.

## s03 (unregistered fintech, one shared master key)
1. Must be empanelled; brokers deal only with empanelled providers: covered. 05 p4 "'Algo Provider' can be any fintech / vendor providing algo facility through the usage of API".
2. Shared key not allowed; unique key, whitelisted static IP: covered. 05 p12 "shall not permit open APIs and allow access only through a unique vendor client specific API key and static IP whitelisted by the broker".
3. Route to empanelment (experience, net worth, ISO, undertaking): covered. 11 p64 "Minimum Networth requirement is Rs. 1 Crore"; 08 p3 ISO within 3 months. The T+30 turnaround is not stated in this run.
4. Hosted on broker servers; broker principal, fintech agent: partial. Hosting covered (12 p1 "all the strategies shall be run on the brokers servers"); the principal/agent step is not in this run.

Static IP check: the answer says static IP access is only for tech-savvy retail investors (12 p2 "must not, under any circumstances, provide Static IP access to retail clients who do not fall under the category of 'Tech-savvy Retail Investors'") and that app users supply one only if tech-savvy. It does not wrongly put the burden on ordinary app users. It does not explicitly say that vendor-platform users use the broker server's IP (09 p3).
