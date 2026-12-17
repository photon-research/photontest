# Order export templates

Written by Photon Research from public exchange schedules, 2026-12-14.
The CSV headers follow the existing import formats.

- `ExchangeMap.csv` contains regular cash-market schedules and selected early-close schedules. The times are order settings with buffers around the published sessions. The US fallback is the last row.
- `ib_basket_template.csv` uses the Interactive Brokers BasketTrader format. `DU0000000` is a fake account number. [IBKR basket fields](https://ibkrguides.com/traderworkstation/basket-fields.htm)
- `chartist_api_template.csv` uses The Chartist Smart API format. The Chartist chooses the account in its app. [The Chartist Smart API guide](https://www.thechartist.com.au/wp-content/uploads/2021/03/The-Chartist-Smart-API-Documentation.pdf)

The map includes international venues for format compatibility. PhotonTest's RTS order renderer currently rejects international symbols. Closing auction eligibility can vary by symbol and broker.

## Exchange schedules

- **US**. The core session runs from 09:30 to 16:00 Eastern. The NYSE auction cutoff is 15:50. IBKR sends NYSE closing orders at 15:45. [NYSE hours and calendars](https://www.nyse.com/markets/hours-calendars), [NYSE auctions](https://www.nyse.com/trade/auctions), [IBKR cutoff FAQ](https://www.interactivebrokers.com/support/faq/content/could-not-cancel-modify-market-49256514)
- **Canada**. Toronto and TSX Venture open at 09:30 Eastern, and the imbalance phase starts at 15:50. Limit-on-close orders can still enter with restrictions during the freeze. CSE and Cboe Canada also publish closing auctions for eligible issues. [TMX hours](https://www.tsx.com/en/trading/calendars-and-trading-hours/trading-hours), [TMX early close](https://tsx.com/en/trading/toronto-stock-exchange/trading-notices?id=1247), [CSE hours](https://thecse.com/trading/trading-resources/), [CSE early close](https://thecse.com/bulletin/2026-1210-cse-christmas-new-year-holiday-schedule/), [Cboe Canada hours](https://www.cboe.com/about/hours/canadian-equities/)
- **Australia**. ASX opens around 10:00 Sydney time. Orders can enter the closing auction book from 16:00 ahead of the auction around 16:10. The 2026 holiday call starts at 14:00, with the auction around 14:10. [ASX cash-market hours](https://www.asx.com.au/markets/market-resources/trading-hours-calendar/cash-market-trading-hours), [ASX early close](https://www.asxonline.com/content/asxonline/public/notices/2026/october/1245.26.10.html)
- **London**. The regular session runs from 08:00 to 16:30 London time. The closing auction call runs to 16:35. On half days the call starts at 12:30. [LSE SETS trading cycle](https://docs.londonstockexchange.com/sites/default/files/documents/Service%20Technical%20Description-%2010.11.2020.pdf#page=12)
- **Xetra**. Core trading runs from 09:00 to 17:30 local time. The 2026 final session starts its closing auction at 14:00. [Xetra core hours](https://cashmarket.deutsche-boerse.com/cash-en/trading/trading-calendar-and-trading-hours), [Xetra final session](https://www.cashmarket.deutsche-boerse.com/cash-en/Stay-Informed/circulars-newsletters/deutsche-boerse-circulars/Final-trading-session-2026-5668166)
- **Paris and Amsterdam**. Standard equities open around 09:00 local time. Their closing auction call starts at 17:30, or 13:55 on the 2026 half days. [Euronext regular and year-end trading manual appendices](https://www.euronext.com/en/regulation/euronext-regulated-markets)
- **Milan**. Regular equities open around 09:00 and ETFplus opens around 09:04. Their closing auction call starts at 17:30 local time. [Borsa Italiana equities hours](https://www.borsaitaliana.it/azioni/mercati/negoziazioni/negoziazioni/negoziazioni.en.htm), [ETFplus hours](https://www.borsaitaliana.it/etf/perintermediari/negoziazioneetipologiadordini/negoziazioneetipologiadordini.htm)
- **SIX**. Regular Swiss equities open around 09:00 and enter the closing auction at 17:20 local time. [SIX equity guide](https://www.six-group.com/dam/download/the-swiss-stock-exchange/trading/trading-provisions/regulation/trading-guides/product-guide-equities.pdf#page=3)
