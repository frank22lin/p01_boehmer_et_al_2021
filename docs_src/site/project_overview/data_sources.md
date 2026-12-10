# From the raw feeds to the exhibits

| Source | Role in the pipeline |
| --- | --- |
| NYSE Daily TAQ on WRDS | `pull_taq_retail.py` groups trades into subpenny price bins and aggregates volume. |
| TAQ master, WRDS TAQ–CRSP links and CRSP name history | `build_taq_cusip_link.py` checks the security match and supplements missing links. |
| CRSP daily and monthly stock files | `build_retail_panel.py` attaches permanent identifiers, applies the common-stock and prior-month price screens, and provides the return and size inputs. |
| Compustat and CRSP–Compustat links | Firm characteristics supply controls. Report dates provide an independent earnings-calendar check. |
| I/B/E/S | Quarterly releases, timestamps and forecasts establish the announcement session and earnings surprise. |
| Fama–French daily factors | The portfolio tests estimate weekly three-factor alphas. |
| FINRA Tick Size Pilot assignments | The pilot study groups securities by assignment and compares classifier coverage before and during the pilot. |

The catalog contains aggregate research outputs. The full stock-day panel can be rebuilt with the access and setup described in the [repository README](https://github.com/frank22lin/p01_boehmer_et_al_2021#data-pipeline).
