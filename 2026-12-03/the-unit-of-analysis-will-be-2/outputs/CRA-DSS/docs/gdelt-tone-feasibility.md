# GDELT tone feasibility and exploratory pilot

## Product and historical alignment

The pilot asks whether a narrowly sampled, archival media-tone feature adds predictive value to the five-variable CRA-DSS specification on matched country-years in the UCDP Africa region. It uses GDELT 1.0 Event Database **Daily Updates**, which began on 1 April 2013. The earlier backfile uses event-date partitions and lacks the daily stream's source URL field. GDELT 2.0 Event and Mentions streams began in February 2015. These products cannot supply the same daily-vintage feature for the original 1991–2012 training block. [GDELT data access](https://gdeltproject.org/data.html) · [GDELT 1.0 codebook](https://data.gdeltproject.org/documentation/GDELT-Data_Format_Codebook.pdf) · [GDELT 2.0 launch](https://blog.gdeltproject.org/gdelt-2-0-our-global-world-in-realtime/)

Use the official daily exports for **1–7 November** in each forecast origin year from 2013 through 2017. Keep events with both the event date and the recorded ingestion date inside the seven-day window. Require the ingestion date to match the archive day, and the event date to be on or before ingestion. The cutoff is 7 November, before the 31 December origin. The census begins with every Phase 2 eligible row with region `Africa` for these five origins. Publish losses due to the original complete-case restriction, a missing geographic join and incomplete media coverage.

Map the event-location FIPS code to the dated Phase 2 World Bank economy code through a fixed crosswalk. Actor nationality, outlet location and newspaper audience have different meanings from event geography. Require a usable action geocode, a finite `AvgTone` in its documented range, and an HTTP or HTTPS source URL. Within a country and week, take the median event-record tone of rows grouped by the exact representative source URL, then the median across those URL groups. Require five distinct URL groups to form an indicator. URL grouping reduces repeated weighting of the same displayed URL. The event-format score is already an aggregate over reported mentions, and one displayed URL does not identify every contributing report. [Event tone and source field definitions](https://data.gdeltproject.org/documentation/GDELT-Data_Format_Codebook.pdf)

GDELT documents a daily release cadence for this stream. The observed `DATEADDED` field and dated exports support a date-aligned retrospective analysis. Current archive headers and checksums identify the downloads used in this project. They provide limited evidence about the exact bytes first available on each historical date. The 2026 UCDP, World Bank and V-Dem vintages remain revised retrospective inputs. GDELT permits redistribution of its datasets with attribution and a link to the project. News content remains subject to the original publishers' terms. The audit stores archives locally and publishes provenance and aggregate coverage. [Daily file index](https://data.gdeltproject.org/events/index.html) · [GDELT terms of use](https://gdeltproject.org/about.html)

## Comparison set before evaluation

Keep the Phase 1 next-year conflict outcome, UCDP lag, socioeconomic indicators and governance indicators. Compare Logistic Regression with these five predictors and with the same predictors plus the media-tone feature. Use identical complete-case keys and outcomes for both arms in every fit and evaluation. The scope, window, geographic match and URL minimum are specified before examining pilot performance.

Use target years **2014–2016** for pilot training, omit **2017** as a release buffer, and evaluate on **2018**. Inside training, fit each baseline candidate on 2014 and score it on 2016 with 2015 as a buffer. Choose `C` from `0.1`, `1` and `10` by highest Average Precision, then lowest Brier score and smallest `C`. Apply the selected `C` to both arms. Fit all scaling within the corresponding fit block. Require paired observations from both outcome classes within each required year block. Save pooled Average Precision, Brier score and sample sizes.

The proposed comparison would reuse part of the previously examined 2014–2018 validation block. The one-week indicator would describe GDELT’s event-selected media coverage. Estimating population sentiment or the effect of an intervention requires a separate design.

## Observed availability and feasibility decision

All 35 exports matched the publisher's MD5 index. The downloaded archives total 410,162,189 bytes. The manifest records dates, URLs, member names, HTTP `Last-Modified` headers and SHA-256 digests. All seven November 2013 archives served at retrieval report modification on 15 February 2014, after their 31 December 2013 forecast origin. The 28 later archives report next-day modification. The 2013 header dates cannot establish that the served bytes were available at the 2013 origin, even though the event and ingestion dates pass the row filters. [Pinned archive manifest](phase5-reference/gdelt-archives.json)

Use the current server header as a conservative publication screen. A complete seven-day window passes if each file has a reported modification timestamp by 31 December of the origin year. Passing the screen provides supporting evidence of timing. Establishing the exact historical vintage requires an independently dated snapshot or checksum.

| Target year | Eligible Africa rows | Phase 2 matched | At least five eligible URLs | Publication-screened rows | Screened positives |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2014 | 53 | 52 | 50 | 0 | 0 |
| 2015 | 53 | 51 | 50 | 50 | 16 |
| 2016 | 53 | 52 | 51 | 51 | 18 |
| 2017 | 53 | 52 | 50 | 50 | 15 |
| 2018 | 53 | 52 | 50 | 50 | 15 |
| **Total** | **265** | **259** | **251** | **201** | **64** |

The one-to-one crosswalk covered all 259 Phase 2 matched rows. It uses 47 Natural Earth admin-0 records, three tiny-country records and three exact GDELT country-level action labels for Cape Verde (CV), Seychelles (SE) and South Sudan (OD). The last three labels were verified in the 1–7 November 2017 files against the Phase 2 keys. The daily audit counts malformed rows, invalid dates, missing action geography, codes outside the crosswalk, missing HTTP sources and invalid tone. Media coverage reflects which events and sources GDELT detected. Five URLs can come from one outlet, and the archive may underrepresent small countries, local languages and unreported events. [Crosswalk](phase5-reference/gdelt-africa-crosswalk.csv) · [Natural Earth v5.1.2 source](https://github.com/nvkelso/natural-earth-vector/tree/v5.1.2/geojson) · [Coverage](phase5-reference/gdelt-coverage.csv) · [Daily exclusions](phase5-reference/gdelt-daily-audit.csv)

**The planned pilot could not support historically aligned model selection.** The publication screen removes every target-2014 row from the internal tuning fit. The remaining training targets, 2015 and 2016, cannot support a chronological tuning fold with the annual-label publication buffer. No model fit, sentiment feature or performance comparison was produced. Sentiment analysis remains a future research extension. A later study needs dated archive evidence and enough training years to separate model selection, label publication and evaluation. [Feasibility result](phase5-reference/gdelt-audit.json)

## Reproduction

Use the verified Phase 2 panel and the exact archive bytes listed in the manifest. The optional `--download` flag fetches missing pinned exports into a local directory. Allow approximately 410 MB for the archives.

~~~powershell
.\.venv\Scripts\python.exe -m cra_dss.research.gdelt_audit --phase2-run artifacts/phase2-for-phase3 --archive-dir artifacts/gdelt-inputs --output-dir artifacts/gdelt-feasibility --download
~~~
