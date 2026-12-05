# Public dashboard data and attribution

The CRA-DSS deployment bundle is shared under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). Credit CRA-DSS and the upstream sources listed here when sharing it, link to the license, and indicate any changes. Share adaptations under the same license. This notice covers the data bundle. The provider releases retain their own terms.

## Publication scope

| File inside `validation-bundle.zip` | Contents |
| --- | --- |
| `country-years.csv` | The 980 eligible 2014–2018 validation rows. Includes country names and identifiers, origin and target years, binary UCDP outcomes, the two full-feature model probabilities where available, and names of missing inputs. The 126 unscored rows retain blank probabilities. |
| `observed-outcomes.csv` | The 5,166 eligible training and validation observations used in the historical profile, reduced to country ID, target year and binary UCDP outcome. The history preserves gaps in eligibility. |
| `shap-values.csv` | The original 854 row-level XGBoost explanations, including their XGBoost probabilities and log-odds contributions. Feature-named columns contain signed contributions from the fitted model. |

The bundle contains country-level derived outputs and no provider archives, underlying WDI or V-Dem measurements, individual records, event coordinates, credentials, model weights or test-period predictions. It projects the verified Phase 2 panel and Phase 3 exports for display. Selection and packaging leave the model probabilities and SHAP contributions at their original precision. Source releases postdate the forecast origins, so this is a fixed-vintage retrospective research demonstration.

## Upstream sources

- **Uppsala Conflict Data Program (UCDP)**. UCDP/PRIO Armed Conflict Dataset v26.1 and UCDP Country-Year Dataset on Organized Violence v26.1, distributed under CC BY 4.0. CRA-DSS uses the former for state-based occurrence and the latter for eligible country-years. [UCDP Download Centre and licensing](https://ucdp.uu.se/downloads/) · [Gleditsch et al. (2002)](https://doi.org/10.1177/0022343302039005007) · [Davies, Pettersson and Öberg (2026)](https://doi.org/10.1093/jopres/xjag046) · [Sundberg and Melander (2013)](https://doi.org/10.1177/0022343313484347)
- **World Bank, World Development Indicators**, release dated 2026-11-11. Both series list CC BY 4.0 with the World Bank's dataset terms. GDP per capita credits national statistical organizations and central banks, OECD National Accounts and World Bank staff. Population credits the UN Population Division, national statistical offices, Eurostat and the UN Statistics Division. The World Bank and data providers do not endorse CRA-DSS or its findings. [GDP per capita, constant 2015 US$](https://data.worldbank.org/indicator/NY.GDP.PCAP.KD) · [Total population](https://data.worldbank.org/indicator/SP.POP.TOTL) · [World Bank dataset terms](https://data.worldbank.org/summary-terms-of-use)
- **Varieties of Democracy (V-Dem) Project**. Michael Coppedge et al. (2026), *V-Dem Country-Year Dataset v16*, Core release, March 2026. CRA-DSS used the Electoral Democracy Index and Judicial Constraints on the Executive Index under CC BY-SA 4.0 and applies ShareAlike to this derived bundle. [Dataset DOI](https://doi.org/10.23696/vdemds26) · [V-Dem licensing FAQ](https://v-dem.net/about/faq/)
- **Natural Earth**. The dashboard's checked-in country boundaries and small-state markers are based on public-domain Natural Earth geometry. The geometry is served separately from the country-year bundle. [Natural Earth terms of use](https://www.naturalearthdata.com/about/terms-of-use/)
