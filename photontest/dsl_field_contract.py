"""Public DSL field-context contract for runtime identifiers.

This module is the code authority for which runtime-only identifiers are legal
in each public expression-bearing field. Plain OHLCV columns, indicators,
calendar identifiers, and normal matrix-backed variables remain generally
available; this contract only governs field-specific runtime state such as
`fill_price`, `NetExp`, or `mae`.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any

from photontest.expr_ast import BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, String, UnaryOp, Variable, walk
from photontest.expr_parser import parse_expression


@dataclass(frozen=True, slots=True)
class DSLFieldContract:
    field_name: str
    evaluation_basis: str
    placeholder_semantics: str
    allowed_runtime_identifiers: tuple[str, ...]
    preparation_order: int | None = None


REALTEST_RUNTIME_STATISTICS = (
    'Number', 'StartEquity', 'WinAmt', 'LossAmt', 'Exposure', 'Exits', 'Wins', 'Losses',
    'WinPct', 'LossPct', 'WinPctAlloc', 'LossPctAlloc', 'NetPct', 'TWEQ',
    'DDPct', 'DDDlr', 'DDBars', 'MaxDDPct', 'MaxDDDlr', 'MaxDDBars', 'Entries', 'Compounded',
    'Invested', 'LongInv', 'ShortInv', 'Dividends', 'FuturesMargin', 'RollCosts',
)
REALTEST_PREVIOUS_STATISTICS = ('WinAmt', 'WinPct', 'Exits', 'Entries', 'NetPct', 'TWEQ')
REALTEST_RUNTIME_NAMES = tuple('RT' + name for name in REALTEST_RUNTIME_STATISTICS) + tuple(
    'RTPrev' + name for name in REALTEST_PREVIOUS_STATISTICS)
# Statistic series read only periods back (S.Equity[k], S.Alloc[k]; strategy_numbers.STATISTIC_SERIES): normalize
# lowers them to these names inside an offset.
REALTEST_STATISTIC_SERIES_NAMES = ('RTEquity', 'RTAlloc')
# Current-period statistics published only when the period completes: inside a trading formula the
# unfinished period always reads 0, so they are refused; the completed period ([1]) stays supported.
UNSETTLED_CURRENT_PERIOD_STATISTICS = {'rtnetpct': ('S.NetPct', 'S.NetPct[1]')}
REALTEST_MULTI_GROUP_STATISTICS = frozenset({
    'RTWinAmt', 'RTExits', 'RTCompounded', 'RTInvested', 'RTLongInv', 'RTShortInv',
    'RTDividends', 'RTFuturesMargin', 'RTRollCosts',
})
# Equity statistics over a StatsGroup of more than one strategy (a PhotonTest extension, native RealTest gives the
# same values: tests/fixtures/realtest_controls/gap_d): the account statistics computed on the group's P&L, the sum of
# its non-tracker members' period profit, advanced like the account's.
REALTEST_GROUP_EQUITY_STATISTICS = frozenset({
    'RTTWEQ', 'RTNetPct', 'RTDDPct', 'RTDDDlr', 'RTDDBars', 'RTMaxDDPct', 'RTMaxDDDlr', 'RTMaxDDBars',
    'RTPrevNetPct', 'RTPrevTWEQ', *REALTEST_STATISTIC_SERIES_NAMES,
})

_RUNTIME_IDENTIFIER_ALIASES: dict[str, tuple[str, ...]] = {
    "bars_held": ("bars_held", "barsheld"),
    "PrevExitStop": ("prevexitstop",),
    "PrevExitLimit": ("prevexitlimit",),
    "fill_price": ("fill_price", "fillprice"),
    "fill_shares": ("fill_shares", "fillshares", "shares"),
    "fill_value": ("fill_value", "fillvalue"),
    "is_exit": ("is_exit", "isexit"),
    "is_stop_limit_fill": ("is_stop_limit_fill", "isstoplimitfill"),
    "side": ("side",),
    "position_shares": ("position_shares", "positionshares"),
    "unrealized_pnl": ("unrealized_pnl", "unrealizedpnl"),
    "unrealized_pct": ("unrealized_pct", "unrealizedpct"),
    "high_since_entry": (
        "high_since_entry",
        "highsinceentry",
        "highest_since_entry",
        "highestsinceentry",
        "trailing_high",
        "trailinghigh",
        "trail_high",
        "trailhigh",
    ),
    "low_since_entry": (
        "low_since_entry",
        "lowsinceentry",
        "lowest_since_entry",
        "lowestsinceentry",
        "trailing_low",
        "trailinglow",
        "trail_low",
        "traillow",
    ),
    "close_high_since_entry": ("close_high_since_entry", "closehighsinceentry"),
    "close_low_since_entry": ("close_low_since_entry", "closelowsinceentry"),
    "NetExp": ("netexp", "s.netexp"),
    "LongExp": ("longexp", "s.longexp"),
    "ShortExp": ("shortexp", "s.shortexp"),
    "GrossExp": ("grossexp", "s.grossexp"),
    "PosCount": ("poscount", "s.positions"),
    "PendingCount": ("pendingcount", "s.pending"),
    "Equity": ("equity", "s.equity", "s.alloc"),
    "Cash": ("cash", "s.cash"),
    "CorePnL": ("core_pnl", "corepnl"),
    "StrategyEquity": ("strategyequity", "strategy_equity", "strat_equity"),
    "OwnEquity": ("ownequity", "own_equity"),
    "AccountEquity": ("accountequity", "account_equity"),
    "StrategyDrawdown": ("strategydrawdown", "strategy_drawdown", "strat_drawdown"),
    "StrategyDrawdownPct": ("strategydrawdownpct", "strategy_drawdown_pct", "strat_drawdown_pct", "s.ddpct"),
    "StrategyM2M": ("strategym2m", "strategy_m2m", "strat_m2m", "s.m2m"),
    "StrategyMAE": ("strategymae", "strategy_mae", "strat_mae", "s.mae"),
    "StrategyMFE": ("strategymfe", "strategy_mfe", "strat_mfe", "s.mfe"),
    "StrategyDrawdownDlr": ("strategydrawdowndlr", "strategy_drawdown_dlr", "strat_drawdown_dlr", "s.dddlr"),
    "StrategyDrawdownBars": ("strategydrawdownbars", "strategy_drawdown_bars", "strat_drawdown_bars", "s.ddbars"),
    "StrategyBarsPerYear": ("strategybarsperyear", "strategy_bars_per_year", "strat_bars_per_year", "s.bpy"),
    "StrategyBarsPerQuarter": ("strategybarsperquarter", "strategy_bars_per_quarter", "strat_bars_per_quarter", "s.bpq"),
    "StrategyBarsPerMonth": ("strategybarspermonth", "strategy_bars_per_month", "strat_bars_per_month", "s.bpm"),
    "StrategyBarsPerWeek": ("strategybarsperweek", "strategy_bars_per_week", "strat_bars_per_week", "s.bpw"),
    "StrategyEntries": ("strategyentries", "strategy_entries", "strat_entries", "s.entries"),
    "StrategyExits": ("strategyexits", "strategy_exits", "strat_exits", "s.exits"),
    "StrategyWins": ("strategywins", "strategy_wins", "strat_wins", "s.wins"),
    "StrategyLosses": ("strategylosses", "strategy_losses", "strat_losses", "s.losses"),
    "StrategyWinPct": ("strategywinpct", "strategy_win_pct", "strat_win_pct", "s.winpct"),
    "StrategyLossPct": ("strategylosspct", "strategy_loss_pct", "strat_loss_pct", "s.losspct"),
    "StrategyWinPctAlloc": ("strategywinpctalloc", "strategy_win_pct_alloc", "strat_win_pct_alloc", "s.winpctalloc"),
    "StrategyLossPctAlloc": ("strategylosspctalloc", "strategy_loss_pct_alloc", "strat_loss_pct_alloc", "s.losspctalloc"),
    "t_profit": ("t_profit", "tprofit", "last_trade_profit"),
    "t_bars_held": ("t_bars_held", "tbarsheld", "last_trade_bars_held"),
    "exit_num": ("exit_num", "exitnum"),
    "fill_qty": ("fill_qty", "fillqty"),
    "mae": ("mae",),
    "mfe": ("mfe",),
    **{name: (name.lower(),) for name in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES},
    'EntryDate': ('entrydate',),
    'RTBarDate': ('rtbardate',),
}

RUNTIME_IDENTIFIER_DESCRIPTIONS: dict[str, str] = {
    "bars_held": "Bars since entry for the active position.",
    "PrevExitStop": "Last calculated stop level of the held position; undefined before its first level, retained across repeated formula rows.",
    "PrevExitLimit": "Last calculated limit level of the held position; undefined before its first level, retained across repeated formula rows.",
    "fill_price": "Formula-visible entry fill price for the active position or current fill context.",
    "fill_shares": "Absolute shares or contracts in the current fill.",
    "fill_value": "Absolute filled notional value for the current fill, in account currency.",
    "is_exit": "1 for exit-side fill evaluation, 0 for entry-side fill evaluation.",
    "is_stop_limit_fill": "1 for a fill of a stop, limit or stop-limit order (entry or exit), 0 for a market fill. Commission and Slippage only; a PhotonTest addition.",
    "side": "Signed strategy side for the active fill: 1 for long and -1 for short.",
    "position_shares": "Absolute active position size in shares or contracts.",
    "unrealized_pnl": "Live mark-to-market PnL for the active trade using the formula-bar close and formula-visible fill_price basis.",
    "unrealized_pct": "Live mark-to-market return ratio for the active trade using the formula-bar close and formula-visible fill_price basis; 0.05 means +5%.",
    "high_since_entry": "Running intratrade high: through the prior close for an intrabar stop or limit (the entry on its first bar), including the current bar at the close.",
    "low_since_entry": "Running intratrade low: through the prior close for an intrabar stop or limit (the entry on its first bar), including the current bar at the close.",
    "close_high_since_entry": "Highest close since entry.",
    "close_low_since_entry": "Lowest close since entry.",
    "NetExp": "Signed net exposure ratio. The additive alias `S.NetExp` inherits the same semantics and field legality.",
    "LongExp": "Long exposure ratio. The additive alias `S.LongExp` inherits the same semantics and field legality.",
    "ShortExp": "Short exposure ratio. The additive alias `S.ShortExp` inherits the same semantics and field legality.",
    "GrossExp": "Gross exposure ratio. The additive alias `S.GrossExp` inherits the same semantics and field legality.",
    "PosCount": "Active-position count for the current strategy. The additive alias `S.Positions` inherits the same semantics and field legality.",
    "PendingCount": "Pending-entry count for the current strategy. The additive alias `S.Pending` inherits the same semantics and field legality.",
    "Equity": "Allocator equity basis for the current strategy or combined bucket (RealTest's S.Alloc). The additive aliases `S.Equity` and `S.Alloc` inherit the same semantics and field legality.",
    "Cash": "Allocator cash basis for the current strategy or combined bucket. The additive alias `S.Cash` inherits the same semantics and field legality.",
    "CorePnL": "Current live core PnL scalar.",
    "StrategyEquity": "Per-strategy live equity scalar.",
    "OwnEquity": "The strategy's own equity, live: its open positions at the formula bar's close plus its realized P&L, net of its commission, from the account start (AccountSize) in one account without strategy allocations, else from its sleeve start (RealTest's `S.Equity` outside `Allocation`). The one real strategy of a shared account that starts with it owns the account: its OwnEquity also counts the account's interest and other postings (dividends, flows, roll and funding costs).",
    "AccountEquity": "The account's equity, live: cash plus every open position at the formula bar's close (RealTest's `Combined(S.Equity)` in a formula).",
    "StrategyDrawdown": "Per-strategy live drawdown scalar.",
    "StrategyDrawdownPct": "Per-strategy live drawdown ratio. The additive alias `S.DDPct` inherits the same semantics and field legality.",
    "StrategyM2M": "Per-strategy live open-position mark-to-market PnL in dollars. The additive alias `S.M2M` inherits the same semantics and field legality.",
    "StrategyMAE": "Per-strategy same-bar worst-case open-position PnL in dollars using the current bar low/high path. The additive alias `S.MAE` inherits the same semantics and field legality.",
    "StrategyMFE": "Per-strategy same-bar best-case open-position PnL in dollars using the current bar high/low path. The additive alias `S.MFE` inherits the same semantics and field legality.",
    "StrategyDrawdownDlr": "Per-strategy live drawdown in dollars. The additive alias `S.DDDlr` inherits the same semantics and field legality.",
    "StrategyDrawdownBars": "Per-strategy current drawdown duration in bars. The additive alias `S.DDBars` inherits the same semantics and field legality.",
    "StrategyBarsPerYear": "Number of stat bars per year in the current test context. The additive alias `S.BPY` inherits the same semantics and field legality.",
    "StrategyBarsPerQuarter": "Number of stat bars per quarter in the current test context. The additive alias `S.BPQ` inherits the same semantics and field legality.",
    "StrategyBarsPerMonth": "Number of stat bars per month in the current test context. The additive alias `S.BPM` inherits the same semantics and field legality.",
    "StrategyBarsPerWeek": "Number of stat bars per week in the current test context. The additive alias `S.BPW` inherits the same semantics and field legality.",
    "StrategyEntries": "Per-strategy stat-period entry count. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.Entries` inherits the same semantics and field legality.",
    "StrategyExits": "Per-strategy stat-period full-exit count. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.Exits` inherits the same semantics and field legality.",
    "StrategyWins": "Per-strategy stat-period winning full-exit count. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.Wins` inherits the same semantics and field legality.",
    "StrategyLosses": "Per-strategy stat-period losing full-exit count. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.Losses` inherits the same semantics and field legality.",
    "StrategyWinPct": "Per-strategy stat-period sum of winning trade dollar gain divided by trade dollar position size. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.WinPct` inherits the same semantics and field legality.",
    "StrategyLossPct": "Per-strategy stat-period sum of losing trade dollar loss divided by trade dollar position size, expressed as a positive value. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.LossPct` inherits the same semantics and field legality.",
    "StrategyWinPctAlloc": "Per-strategy stat-period sum of winning trade dollar gain divided by strategy allocation at trade entry. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.WinPctAlloc` inherits the same semantics and field legality.",
    "StrategyLossPctAlloc": "Per-strategy stat-period sum of losing trade dollar loss divided by strategy allocation at trade entry, expressed as a positive value. In allocator and other entry-related runtime fields this uses the prior completed stat period; in exit fields it uses the live current stat period. The additive alias `S.LossPctAlloc` inherits the same semantics and field legality.",
    "t_profit": "Last-trade realized profit scalar.",
    "t_bars_held": "Last-trade holding-period scalar.",
    "exit_num": "Number of partial exits already taken on the active position.",
    "fill_qty": "Original fill quantity for the active trade.",
    "mae": "Running maximum adverse excursion scalar for the active trade.",
    "mfe": "Running maximum favorable excursion scalar for the active trade.",
    **{'RT'+name: 'Imported RealTest statistic '+name+'; source-specific period and trade-piece semantics.'
       for name in REALTEST_RUNTIME_STATISTICS},
    **{'RTPrev'+name: 'Imported RealTest '+name+' from the preceding completed daily period.'
       for name in REALTEST_PREVIOUS_STATISTICS},
    'RTBarDate': 'Source holding-time formula date from the completion label.',
    'EntryDate': 'Calendar date label of the original position fill bar (YYYYMMDD). Partial exits retain it.',
}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical_name, aliases in _RUNTIME_IDENTIFIER_ALIASES.items():
    for alias in aliases:
        _ALIAS_TO_CANONICAL[alias.lower()] = canonical_name

_STAT_PERIOD_RUNTIME_IDENTIFIERS = (
    "StrategyBarsPerYear",
    "StrategyBarsPerQuarter",
    "StrategyBarsPerMonth",
    "StrategyBarsPerWeek",
)

_STRATEGY_PERIOD_COUNT_RUNTIME_IDENTIFIERS = (
    "StrategyEntries",
    "StrategyExits",
)

_STRATEGY_PERIOD_WINLOSS_RUNTIME_IDENTIFIERS = (
    "StrategyWins",
    "StrategyLosses",
    "StrategyWinPct",
    "StrategyLossPct",
    "StrategyWinPctAlloc",
    "StrategyLossPctAlloc",
)

_ALLOCATOR_RUNTIME_IDENTIFIERS = (
    "NetExp",
    "LongExp",
    "ShortExp",
    "GrossExp",
    "PosCount",
    "PendingCount",
    "Equity",
    "Cash",
    "CorePnL",
    *_STAT_PERIOD_RUNTIME_IDENTIFIERS,
    *_STRATEGY_PERIOD_COUNT_RUNTIME_IDENTIFIERS,
    *_STRATEGY_PERIOD_WINLOSS_RUNTIME_IDENTIFIERS,
    *REALTEST_RUNTIME_NAMES,
    *REALTEST_STATISTIC_SERIES_NAMES,
)
# Quantity and QtyFinal: the allocator scalars plus the strategy runtime snapshot at the
# formula bar, the entry side and the cell's current position size (FF-6).
_SIZING_RUNTIME_IDENTIFIERS = (
    *_ALLOCATOR_RUNTIME_IDENTIFIERS,
    "side",
    "fill_shares",
    "StrategyEquity",
    "OwnEquity",
    "AccountEquity",
    "StrategyDrawdown",
    "StrategyDrawdownPct",
    "StrategyM2M",
    "StrategyMAE",
    "StrategyMFE",
    "StrategyDrawdownDlr",
    "StrategyDrawdownBars",
)
_SLIPPAGE_RUNTIME_IDENTIFIERS = (
    "bars_held",
    "fill_price",
    "is_exit",
    "position_shares",
    "high_since_entry",
    "low_since_entry",
    "close_high_since_entry",
    "close_low_since_entry",
    *_ALLOCATOR_RUNTIME_IDENTIFIERS,
)
_COMMISSION_RUNTIME_IDENTIFIERS = (
    "bars_held",
    "fill_price",
    "fill_shares",
    "fill_value",
    "is_exit",
    "is_stop_limit_fill",
    "side",
    "position_shares",
    *_ALLOCATOR_RUNTIME_IDENTIFIERS,
)
_EXIT_RUNTIME_IDENTIFIERS = (
    'EntryDate', 'RTBarDate',
    'PrevExitStop', 'PrevExitLimit',
    "bars_held",
    "fill_price",
    "is_exit",
    "position_shares",
    "unrealized_pnl",
    "unrealized_pct",
    "high_since_entry",
    "low_since_entry",
    "close_high_since_entry",
    "close_low_since_entry",
    *_ALLOCATOR_RUNTIME_IDENTIFIERS,
    "StrategyEquity",
    "OwnEquity",
    "AccountEquity",
    "StrategyDrawdown",
    "StrategyDrawdownPct",
    "StrategyM2M",
    "StrategyMAE",
    "StrategyMFE",
    "StrategyDrawdownDlr",
    "StrategyDrawdownBars",
    *_STAT_PERIOD_RUNTIME_IDENTIFIERS,
    *_STRATEGY_PERIOD_COUNT_RUNTIME_IDENTIFIERS,
    *_STRATEGY_PERIOD_WINLOSS_RUNTIME_IDENTIFIERS,
    "t_profit",
    "t_bars_held",
    "exit_num",
    "fill_qty",
    "mae",
    "mfe",
)

FIELD_CONTRACTS: dict[str, DSLFieldContract] = {
    "entry_setup": DSLFieldContract(
        field_name="entry_setup",
        evaluation_basis="Signal-stage base-bar context before any fill exists. Evaluated as a static matrix and shifted by entry timing when applicable.",
        placeholder_semantics="No runtime-only identifiers are legal here. There is no active position, no fill, and no allocator snapshot in this field.",
        allowed_runtime_identifiers=("RTRollCosts",),
        preparation_order=0,
    ),
    "daily_setup": DSLFieldContract(
        field_name="daily_setup",
        evaluation_basis="Entry-only prior completed daily-session context. The prepared gate is applied to entry admission and never to exits or shared gates.",
        placeholder_semantics="No runtime-only identifiers are legal here. DailySetup is a market expression evaluated on the prior completed daily session.",
        allowed_runtime_identifiers=(),
        preparation_order=0,
    ),
    "setup_score": DSLFieldContract(
        field_name="setup_score",
        evaluation_basis="Signal-stage base-bar ranking context before fills. Evaluated as a static matrix and shifted with the entry signal when applicable.",
        placeholder_semantics="No runtime-only identifiers are legal here. Ranking happens before any fill or live allocator state is available.",
        allowed_runtime_identifiers=(),
        preparation_order=2,
    ),
    "category": DSLFieldContract(
        field_name="category",
        evaluation_basis="Signal-stage pure category context before fills. Evaluated as a static integer-valued matrix and shifted with entry timing.",
        placeholder_semantics="No runtime-only identifiers are legal here. Category zero is uncategorized; negative integers are valid categories.",
        allowed_runtime_identifiers=(),
        preparation_order=3,
    ),
    "entry_limit": DSLFieldContract(
        field_name="entry_limit",
        evaluation_basis="Signal-stage entry-price context before fills. Evaluated as a static matrix and shifted with entry timing.",
        placeholder_semantics="No runtime-only identifiers are legal here. Entry prices must be derivable from bar data and static matrices only.",
        allowed_runtime_identifiers=(),
        preparation_order=4,
    ),
    "entry_stop": DSLFieldContract(
        field_name="entry_stop",
        evaluation_basis="Signal-stage entry-price context before fills. Evaluated as a static matrix and shifted with entry timing.",
        placeholder_semantics="No runtime-only identifiers are legal here. Entry prices must be derivable from bar data and static matrices only.",
        allowed_runtime_identifiers=(),
        preparation_order=5,
    ),
    "limit_extra": DSLFieldContract(
        field_name="limit_extra",
        evaluation_basis="Signal-stage auxiliary entry-limit excursion context before fills. Evaluated as a static matrix and shifted with entry timing.",
        placeholder_semantics="No runtime-only identifiers are legal here.",
        allowed_runtime_identifiers=(),
        preparation_order=8,
    ),
    "exit_rule": DSLFieldContract(
        field_name="exit_rule",
        evaluation_basis="Active-position exit context. Uses the live formula bar and current trade state, including allocator and lifecycle scalars.",
        placeholder_semantics="Only evaluated with an active position. `fill_price` is finite, `bars_held` is fill bar minus entry bar (0 on an entry-day exit), `is_exit = 1`, `position_shares` is live, and the trailing watermark identifiers reflect the current trade state.",
        allowed_runtime_identifiers=_EXIT_RUNTIME_IDENTIFIERS,
        preparation_order=1,
    ),
    "exit_stop": DSLFieldContract(
        field_name="exit_stop",
        evaluation_basis="Active-position exit-order price context. Uses the same live trade snapshot as `exit_rule`.",
        placeholder_semantics="Only evaluated with an active position. Runtime exit and lifecycle identifiers use the same semantics as `exit_rule`.",
        allowed_runtime_identifiers=_EXIT_RUNTIME_IDENTIFIERS,
        preparation_order=7,
    ),
    "exit_limit": DSLFieldContract(
        field_name="exit_limit",
        evaluation_basis="Active-position exit-order price context. Uses the same live trade snapshot as `exit_rule`.",
        placeholder_semantics="Only evaluated with an active position. Runtime exit and lifecycle identifiers use the same semantics as `exit_rule`.",
        allowed_runtime_identifiers=_EXIT_RUNTIME_IDENTIFIERS,
        preparation_order=6,
    ),
    "max_setups": DSLFieldContract(
        field_name="max_setups",
        evaluation_basis="Per-strategy allocator-turn context before scheduling candidates for the current bar.",
        placeholder_semantics="No fill or active-position identifiers are legal here. Only allocator scalars are populated.",
        allowed_runtime_identifiers=_ALLOCATOR_RUNTIME_IDENTIFIERS,
        preparation_order=11,
    ),
    "quantity_expr": DSLFieldContract(
        field_name="quantity_expr",
        evaluation_basis="Pre-entry sizing context before the new fill exists. Evaluated with allocator exposure, counts, equity, and cash, and the strategy runtime snapshot at the formula bar.",
        placeholder_semantics="`side` is the entry side and `Shares` the cell's current position size (0 when flat); the strategy snapshot identifiers (StrategyM2M, StrategyEquity, ...) read the strategy's live positions at the formula bar. `fill_price`, `bars_held`, trailing watermarks, and lifecycle metrics are intentionally unsupported.",
        allowed_runtime_identifiers=_SIZING_RUNTIME_IDENTIFIERS,
        preparation_order=9,
    ),
    "qty_round": DSLFieldContract(
        field_name="qty_round",
        evaluation_basis="Static per-strategy quantity-step context at the existing entry sizing and rounding stage.",
        placeholder_semantics="Only data, parameter, and other prepared static expressions are legal; active-position and allocator runtime state is unsupported.",
        allowed_runtime_identifiers=(),
        preparation_order=9,
    ),
    "price_round": DSLFieldContract(
        field_name="price_round",
        evaluation_basis="Static per-strategy price-step context at the existing order and fill price rounding stages.",
        placeholder_semantics="Only data, parameter, and other prepared static expressions are legal; active-position and allocator runtime state is unsupported.",
        allowed_runtime_identifiers=(),
        preparation_order=9,
    ),
    "slippage": DSLFieldContract(
        field_name="slippage",
        evaluation_basis="Per-fill context on the fill bar. `fill_price` is the current fill's raw price, with `is_exit = 0` on entries and `is_exit = 1` on exits (the active trade snapshot). A formula reading the fill bar's high, low, close or volume is refused unless every fill is at a close.",
        placeholder_semantics="Entry fills use `bars_held = 0`, `position_shares = 0`, and trailing watermark identifiers as `NaN`. Exit fills use the active-position snapshot with `bars_held` measured as fill bar minus entry bar. Trade-lifecycle metrics such as `t_profit`, `exit_num`, `mae`, and `mfe` are not populated here.",
        allowed_runtime_identifiers=(*_SLIPPAGE_RUNTIME_IDENTIFIERS, "is_stop_limit_fill"),
        preparation_order=10,
    ),
    "commission": DSLFieldContract(
        field_name="commission",
        evaluation_basis="Per-fill context. The formula is evaluated once for each entry or exit fill.",
        placeholder_semantics="`fill_shares` is the absolute quantity in the current fill, `fill_value` is its absolute notional in account currency, `fill_price` is the execution price, and `is_exit` is 0 for entry or 1 for exit. The result is a signed account-currency amount for that fill.",
        allowed_runtime_identifiers=_COMMISSION_RUNTIME_IDENTIFIERS,
        preparation_order=12,
    ),
    "futures_margin": DSLFieldContract(
        field_name="futures_margin",
        evaluation_basis="Completed decision-bar context for per-contract collateral at setup and entry; held collateral retains its entry value.",
        placeholder_semantics="The result is account-currency dollars per contract, independent of PointValue. A zero result uses stock principal semantics.",
        allowed_runtime_identifiers=_SIZING_RUNTIME_IDENTIFIERS,
        preparation_order=12,
    ),
    "reduce": DSLFieldContract(
        field_name="reduce",
        evaluation_basis="Entry decision context when an allocation cap shrinks the order.",
        placeholder_semantics="The result is the minimum reduced order value in account-currency dollars.",
        allowed_runtime_identifiers=_SIZING_RUNTIME_IDENTIFIERS,
        preparation_order=12,
    ),
    "roll_cost": DSLFieldContract(
        field_name="roll_cost",
        evaluation_basis="Held-position context at an evidenced roll boundary, using completed market bars.",
        placeholder_semantics="Shares/Contracts is the held quantity; the result is total dollars for both legs and is posted once without further quantity or multiplier scaling.",
        allowed_runtime_identifiers=(*_EXIT_RUNTIME_IDENTIFIERS, "fill_shares", "side"),
        preparation_order=12,
    ),
    "setup_skip": DSLFieldContract(
        field_name="setup_skip",
        evaluation_basis="Allocator-stage skip gate. Evaluated during live scheduling and scheduled-fill rechecks with exposure, counts, equity, and cash.",
        placeholder_semantics="No fill or active-position identifiers are legal here. `PendingCount` reflects the live pending-entry view used by the allocator path.",
        allowed_runtime_identifiers=_ALLOCATOR_RUNTIME_IDENTIFIERS,
        preparation_order=3,
    ),
    "entry_score": DSLFieldContract(
        field_name="entry_score",
        evaluation_basis="Post-allocation entry ordering context for candidates on the current formula bar.",
        placeholder_semantics="Static market matrices and allocator identifiers are legal; no fill or active-position state exists yet.",
        allowed_runtime_identifiers=(*_ALLOCATOR_RUNTIME_IDENTIFIERS, "OwnEquity", "AccountEquity"),
        preparation_order=13,
    ),
    "strategy_score": DSLFieldContract(
        field_name="strategy_score",
        evaluation_basis="Allocator-turn cross-strategy priority context. Market values come from the strategy clock.",
        placeholder_semantics="Allocator scalars plus the live per-strategy equity and drawdown are legal; no fill or active-position state exists. A non-finite result keeps the previous score.",
        allowed_runtime_identifiers=(
            *_ALLOCATOR_RUNTIME_IDENTIFIERS,
            "StrategyEquity",
            "OwnEquity",
            "AccountEquity",
            "StrategyDrawdown",
            "StrategyDrawdownPct",
        ),
        preparation_order=13,
    ),
    "entry_skip": DSLFieldContract(
        field_name="entry_skip",
        evaluation_basis="Post-selection entry-stage gate for each selected candidate. Market values come from the strategy clock, like the other entry-side fields.",
        placeholder_semantics="Static market matrices and allocator identifiers are legal; no fill or active-position state exists yet. A non-finite result skips the entry.",
        allowed_runtime_identifiers=(*_ALLOCATOR_RUNTIME_IDENTIFIERS, "OwnEquity", "AccountEquity"),
        preparation_order=15,
    ),
    "qty_final": DSLFieldContract(
        field_name="qty_final",
        evaluation_basis="Post-allocation absolute entry-quantity context before the new fill exists.",
        placeholder_semantics="Static market matrices, allocator identifiers, the strategy runtime snapshot, the entry side (`side`) and the cell's current position size (`Shares`) are legal; other active-position and fill state is unsupported.",
        allowed_runtime_identifiers=_SIZING_RUNTIME_IDENTIFIERS,
        preparation_order=14,
    ),
    "exit_qty": DSLFieldContract(
        field_name="exit_qty",
        evaluation_basis="Active-position exit-quantity context on the current formula bar.",
        placeholder_semantics="Uses the same active-trade snapshot as the exit-rule path.",
        allowed_runtime_identifiers=_EXIT_RUNTIME_IDENTIFIERS,
        preparation_order=16,
    ),
    "exit_stop_qty": DSLFieldContract(
        field_name="exit_stop_qty",
        evaluation_basis="Active-position stop-exit quantity context on the current formula bar.",
        placeholder_semantics="Uses the same active-trade snapshot as the exit-stop path.",
        allowed_runtime_identifiers=_EXIT_RUNTIME_IDENTIFIERS,
        preparation_order=17,
    ),
    "exit_limit_qty": DSLFieldContract(
        field_name="exit_limit_qty",
        evaluation_basis="Active-position limit-exit quantity context on the current formula bar.",
        placeholder_semantics="Uses the same active-trade snapshot as the exit-limit path.",
        allowed_runtime_identifiers=_EXIT_RUNTIME_IDENTIFIERS,
        preparation_order=18,
    ),
}

for _field in ("open_slip", "close_slip", "limit_slip", "stop_slip"):
    FIELD_CONTRACTS[_field] = DSLFieldContract(
        field_name=_field,
        evaluation_basis="Native per-fill point slippage context on the execution bar.",
        placeholder_semantics="FillPrice is the entry order price anchor or the raw exit price; Shares is the absolute fill quantity; IsExit identifies an exit transaction.",
        allowed_runtime_identifiers=(*_SLIPPAGE_RUNTIME_IDENTIFIERS, "fill_shares"),
        preparation_order=10,
    )

for _field in ("entry_trade_value", "exit_trade_value"):
    FIELD_CONTRACTS[_field] = DSLFieldContract(
        field_name=_field,
        evaluation_basis="Successful fill, at its settled causal formula bar.",
        placeholder_semantics="User trade value; omitted producers return zero.",
        allowed_runtime_identifiers=_EXIT_RUNTIME_IDENTIFIERS,
        preparation_order=19,
    )

PUBLIC_FIELD_ORDER: tuple[str, ...] = tuple(FIELD_CONTRACTS.keys())

# Every strategy attribute the compiler evaluates as a matrix or runtime
# expression. Indicator collection and the run helpers scan this one list, so an
# indicator used in only one of these fields is still precomputed. `daily_setup`
# is excluded: clock preparation always replaces it with a prior-session daily gate.
STRATEGY_EXPRESSION_FIELDS: tuple[str, ...] = (
    "entry_setup",
    "setup_score",
    "setup_skip",
    "entry_limit",
    "entry_stop",
    "limit_extra",
    "exit_rule",
    "exit_limit",
    "exit_stop",
    "quantity_expr",
    "qty_round",
    "price_round",
    "slippage",
    "open_slip", "close_slip", "limit_slip", "stop_slip",
    "commission",
    "futures_margin", "roll_cost", "reduce",
    "entry_skip",
    "entry_trade_value", "exit_trade_value",
    "exit_qty",
    "exit_stop_qty",
    "exit_limit_qty",
    "strategy_score",
    "entry_score",
    "qty_final",
    "max_setups",
    "category",
)


# Event-timed targets (`target_events`): each event and the field its formula is compiled as. Code that walks a
# strategy's expression fields walks these formulas too, each as a target `quantity_expr`.
TARGET_EVENT_FIELDS: dict[str, str] = {"next_open": "target_next_open", "this_close": "target_this_close"}


def target_event_formulas(strategy: Any) -> list[tuple[str, str]]:
    """(compiled field name, formula) of each event of the strategy's `target_events` (none without it). Code that
    walks a strategy's expression fields walks these too, each as a target `quantity_expr`."""
    events = (strategy.get("target_events") if isinstance(strategy, Mapping)
              else getattr(strategy, "target_events", None)) or {}
    return [(name, str(events[event])) for event, name in TARGET_EVENT_FIELDS.items() if event in events]


def rewrite_target_events(strategy: Any, rewrite: Any) -> dict | None:
    """The strategy's `target_events` with `rewrite(text)` applied to each formula (None without it), for the code
    that rewrites a strategy's expression fields."""
    events = (strategy.get("target_events") if isinstance(strategy, Mapping)
              else getattr(strategy, "target_events", None))
    if not events:
        return None
    return {event: rewrite(text) if isinstance(text, str) else text for event, text in events.items()}


def set_strategy_formula(strategy: Any, key: str, text: str) -> None:
    """Write a rewritten formula back: an expression field by name, or a `target_events` formula by its compiled
    field name (a new mapping, so a copied strategy never changes the original's)."""
    event = next((event for event, name in TARGET_EVENT_FIELDS.items() if name == key), None)
    if event is None:
        setattr(strategy, key, text)
    else:
        strategy.target_events = {**strategy.target_events, event: text}


def normalize_field_name(field_name: str | None) -> str | None:
    if field_name is None:
        return None
    normalized = str(field_name).strip().lower()
    return normalized or None


def get_field_contract(field_name: str | None) -> DSLFieldContract | None:
    normalized = normalize_field_name(field_name)
    if normalized is None:
        return None
    return FIELD_CONTRACTS.get(normalized)


def get_allowed_runtime_identifiers(field_name: str | None) -> tuple[str, ...]:
    contract = get_field_contract(field_name)
    if contract is None:
        return tuple(RUNTIME_IDENTIFIER_DESCRIPTIONS.keys())
    return contract.allowed_runtime_identifiers


def get_preparable_expression_fields() -> tuple[str, ...]:
    """Return expression fields routed through shared static-data preparation."""

    ordered = sorted(
        (
            (contract.preparation_order, field_name)
            for field_name, contract in FIELD_CONTRACTS.items()
            if contract.preparation_order is not None
        ),
        key=lambda item: item[0],
    )
    return tuple(field_name for _, field_name in ordered)


def get_allowed_runtime_identifier_aliases(field_name: str | None) -> set[str]:
    allowed = set()
    for canonical_name in get_allowed_runtime_identifiers(field_name):
        allowed.update(alias.lower() for alias in _RUNTIME_IDENTIFIER_ALIASES[canonical_name])
    return allowed


def get_runtime_identifier_reference(field_name: str | None = None) -> dict[str, str]:
    allowed = get_allowed_runtime_identifiers(field_name)
    return {name: RUNTIME_IDENTIFIER_DESCRIPTIONS[name] for name in allowed}


def is_runtime_identifier(identifier: str) -> bool:
    return str(identifier).lower() in _ALIAS_TO_CANONICAL


def canonical_runtime_identifier(identifier: str) -> str | None:
    return _ALIAS_TO_CANONICAL.get(str(identifier).lower())


def unsettled_current_period_message(expr: str | Expr, field_name: str | None) -> str | None:
    """Why a trading formula that reads an unfinished-period statistic is refused, or None."""
    ast = parse_expression(expr) if isinstance(expr, str) else expr
    # S.NetPct[k] (k >= 1) and StdDev(S.NetPct, n) read completed bars (strategy_numbers.LAGGED_STATISTICS,
    # netpct_stddev_bars)
    completed = {id(node.args[0]) for node in walk(ast) if isinstance(node, FuncCall)
                 and node.name.lower() == "stddev" and len(node.args) == 2 and isinstance(node.args[0], Variable)}
    completed |= {id(node.expr) for node in walk(ast) if isinstance(node, Offset) and isinstance(node.expr, Variable)
                  and isinstance(node.n, Number) and float(node.n.value) >= 1}
    for node in walk(ast):
        if id(node) in completed:
            continue
        if isinstance(node, Variable) and str(node.name).lower() in UNSETTLED_CURRENT_PERIOD_STATISTICS:
            name, previous = UNSETTLED_CURRENT_PERIOD_STATISTICS[str(node.name).lower()]
            return (f"{field_name or 'expression'}: bare {name} ({node.name}) is the unfinished period's value, "
                    f"published only when the period completes, so a trading formula always reads 0; "
                    f"use {previous}, the last completed period")
    return None


def find_unsupported_runtime_identifiers(expr: str | Expr, field_name: str | None) -> list[str]:
    contract = get_field_contract(field_name)
    if contract is None:
        return []
    ast = parse_expression(expr) if isinstance(expr, str) else expr
    allowed_aliases = get_allowed_runtime_identifier_aliases(field_name)
    position_scope_aliases = {
        alias.lower()
        for canonical_name in _EXIT_RUNTIME_IDENTIFIERS
        for alias in _RUNTIME_IDENTIFIER_ALIASES[canonical_name]
    }
    position_scope_aliases.update(
        alias.lower() for alias in _RUNTIME_IDENTIFIER_ALIASES["side"]
    )
    scoped_extern_aliases = {
        alias.lower()
        for canonical_name in (
            "NetExp",
            "LongExp",
            "ShortExp",
            "GrossExp",
            "PosCount",
            "PendingCount",
            "Equity",
            "Cash",
            "StrategyM2M",
            *_STAT_PERIOD_RUNTIME_IDENTIFIERS,
            *_STRATEGY_PERIOD_COUNT_RUNTIME_IDENTIFIERS,
            *_STRATEGY_PERIOD_WINLOSS_RUNTIME_IDENTIFIERS,
            *REALTEST_RUNTIME_NAMES,
            *REALTEST_STATISTIC_SERIES_NAMES,
        )
        for alias in _RUNTIME_IDENTIFIER_ALIASES[canonical_name]
    }
    if normalize_field_name(field_name) == "entry_skip":
        # EntrySkip's Extern(@Strategy, Shares): the scope's live position on the symbol (driver.py
        # _eval_scope_extern), not this entry's fill. Other fields keep their own rule for it.
        scoped_extern_aliases.update(("shares", "position_shares"))
    unsupported: set[str] = set()

    def _visit(
        node: Expr,
        *,
        in_position_scope: bool = False,
        in_scoped_extern: bool = False,
    ) -> None:
        match node:
            case Variable(name):
                alias = str(name).lower()
                canonical_name = canonical_runtime_identifier(alias)
                if canonical_name is None:
                    return
                if alias in allowed_aliases:
                    return
                if in_position_scope and alias in position_scope_aliases:
                    return
                if in_scoped_extern and alias in scoped_extern_aliases:
                    return
                unsupported.add(canonical_name)
            case FuncCall(name, args):
                is_scoped_extern = (
                    str(name).lower() == "extern"
                    and len(args) == 2
                    and isinstance(args[0], Variable)
                    and str(args[0].name).startswith("@")
                )
                nested_position_scope = in_position_scope or str(name).lower() in {
                    "positionsum",
                    "ordersum",
                    "setupsum",
                    "this",
                }
                for index, arg in enumerate(args):
                    _visit(
                        arg,
                        in_position_scope=nested_position_scope,
                        in_scoped_extern=(
                            in_scoped_extern or (is_scoped_extern and index == 1)
                        ),
                    )
            case BinOp(_, left, right) | Compare(_, left, right):
                _visit(
                    left,
                    in_position_scope=in_position_scope,
                    in_scoped_extern=in_scoped_extern,
                )
                _visit(
                    right,
                    in_position_scope=in_position_scope,
                    in_scoped_extern=in_scoped_extern,
                )
            case UnaryOp(_, operand):
                _visit(
                    operand,
                    in_position_scope=in_position_scope,
                    in_scoped_extern=in_scoped_extern,
                )
            case Offset(inner, n):
                _visit(
                    inner,
                    in_position_scope=in_position_scope,
                    in_scoped_extern=in_scoped_extern,
                )
                _visit(
                    n,
                    in_position_scope=in_position_scope,
                    in_scoped_extern=in_scoped_extern,
                )
            case CrossAgg(_, args):
                for arg in args:
                    _visit(
                        arg,
                        in_position_scope=in_position_scope,
                        in_scoped_extern=in_scoped_extern,
                    )
            case String() | Number():
                return

    _visit(ast)
    return sorted(unsupported)


def get_field_contract_reference() -> dict[str, dict[str, object]]:
    return {
        field_name: {
            "evaluation_basis": contract.evaluation_basis,
            "placeholder_semantics": contract.placeholder_semantics,
            "allowed_runtime_identifiers": list(contract.allowed_runtime_identifiers),
        }
        for field_name, contract in FIELD_CONTRACTS.items()
    }


__all__ = [
    "DSLFieldContract",
    "FIELD_CONTRACTS",
    "PUBLIC_FIELD_ORDER",
    "RUNTIME_IDENTIFIER_DESCRIPTIONS",
    "STRATEGY_EXPRESSION_FIELDS",
    "TARGET_EVENT_FIELDS",
    "rewrite_target_events",
    "set_strategy_formula",
    "target_event_formulas",
    "canonical_runtime_identifier",
    "find_unsupported_runtime_identifiers",
    "unsettled_current_period_message",
    "get_allowed_runtime_identifier_aliases",
    "get_allowed_runtime_identifiers",
    "get_field_contract",
    "get_field_contract_reference",
    "get_preparable_expression_fields",
    "get_runtime_identifier_reference",
    "is_runtime_identifier",
    "normalize_field_name",
]
