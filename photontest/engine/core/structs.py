"""Structref wrappers for the kernel's program, state and scratch (generated).

The kernel's helpers take these three objects. Passing them as structrefs (one
reference each) instead of wide namedtuples keeps numba's calling convention
from flattening ~200 arrays into every helper's argument list, which cut the
cold compile time roughly in half on the spike. The wrapped arrays are the
namedtuples' own arrays, so Python keeps reading and writing the namedtuples.

A struct is allocated empty and filled in chunks of ``_CHUNK`` fields. One
compiled constructor taking all ~430 program fields at once took numba about
12 minutes to compile cold (the time grows much faster than the field count);
the chunked setters compile in seconds and give the same struct.
Regenerate after a field changes; the generator is ``_generate`` at the end of this file.
"""
from __future__ import annotations

from numba import njit, typeof, types
from numba.experimental import structref

_CHUNK = 25


@njit(cache=True)
def _new(struct_type):
    return structref.new(struct_type)


def _pack(struct_class, setters, nt):
    """The struct of ``struct_class`` holding ``nt``'s values, field by field."""
    st = _new(struct_class([(name, typeof(value)) for name, value in zip(nt._fields, nt)]))
    for index, setter in enumerate(setters):
        setter(st, *nt[index * _CHUNK:(index + 1) * _CHUNK])
    return st


@structref.register
@structref.register
class ProgramStruct(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


class ProgramRef(structref.StructRefProxy):
    pass


structref.define_proxy(ProgramRef, ProgramStruct, [
    'D',
    'START',
    'N',
    'S',
    'G',
    'GS',
    'O',
    'H',
    'L',
    'C',
    'VALID',
    'ORD',
    'UNIV',
    'PHO',
    'PHC',
    'PXO',
    'PXH',
    'PXL',
    'PXC',
    'PXC1',
    'XQC',
    'OK_OPEN',
    'OK_CLOSE',
    'OK_PERIOD',
    'COARSE',
    'COARSE_J',
    'DEFER',
    'LIFECYCLE',
    'SETTLE',
    'HAS_SETTLE',
    'CARRY_FROM',
    'ER',
    'ER_FACTOR',
    'ER_PART',
    'ER_SPREAD',
    'ER_HALT',
    'ER_LULD',
    'ER_CANSHORT',
    'ER_BORROW',
    'ER_SSR',
    'SIDE',
    'ACCOUNT_CHECK',
    'MAXPOS_T',
    'MPT',
    'MS_KIND',
    'MS_STATIC',
    'MS_OPS',
    'MS_VALS',
    'MS_CH',
    'MS_MIDS',
    'MS_CODE',
    'MS_CONST',
    'GE_N',
    'GE_GI',
    'GE_OWNER',
    'GE_MEM',
    'GE_CODE',
    'GE_CONST',
    'ESC_FLAG',
    'ESC_MAT',
    'ANY_ESC',
    'QTY_TYPE',
    'QTY',
    'HAS_QTY_ROWS',
    'QTY_ROWS',
    'QTY_B2R',
    'ORDER_PRICE',
    'ANY_ORDER_PRICE',
    'QP_FILL',
    'ENTRY_TIME',
    'HAS_PRICE_ORDER',
    'HAS_STOP_ROWS',
    'STOP_ROWS',
    'STOP_B2R',
    'HAS_LIMIT_ROWS',
    'LIMIT_ROWS',
    'LIMIT_B2R',
    'HAS_LX_ROWS',
    'LX_ROWS',
    'LX_B2R',
    'PR_KIND',
    'PR_SCODE',
    'PR_CODE',
    'PR_TAB',
    'PR_TAB_SINT',
    'PR_TAB_E',
    'PR_RTX',
    'PR_XCODE',
    'QR_DECLARED',
    'QR_STEP',
    'QR_HAS_ROWS',
    'QR_ROWS',
    'QR_B2R',
    'ANY_QTY_ROUND',
    'SIG',
    'GATED',
    'RTE',
    'RTE_CODE',
    'RTE_CONST',
    'RTS',
    'RTS_CODE',
    'RTS_CONST',
    'ANY_RT',
    'SCORE_ROWS',
    'SCORE_B2R',
    'EXIT_MAT_FLAG',
    'EXIT_MAT',
    'EXIT_FLAT_FLAG',
    'FLAT_OPS',
    'FLAT_VALS',
    'FLAT_CH',
    'FLAT_MIDS',
    'MATRIX_STACK',
    'ROW_MAPS',
    'NEED_OPEN_CTX',
    'XRULE_T',
    'XSTOP_T',
    'XLIMIT_T',
    'HAS_NC_SRC',
    'NC_SRC',
    'CLOSE_EXITS',
    'XSTOP_FLAG',
    'XSTOP',
    'XLIMIT_FLAG',
    'XLIMIT',
    'XSTOP_AST',
    'XSTOP_OPS',
    'XSTOP_VALS',
    'XSTOP_CH',
    'XSTOP_MIDS',
    'XLIMIT_AST',
    'XLIMIT_OPS',
    'XLIMIT_VALS',
    'XLIMIT_CH',
    'XLIMIT_MIDS',
    'NEED_IB_CTX',
    'XQ_FLAG',
    'XQ_FULL',
    'XQ_OPS',
    'XQ_VALS',
    'XQ_CH',
    'XQ_MIDS',
    'RT_SLIP',
    'RT_SLIP_FLAG',
    'RT_SLIP_OPS',
    'RT_SLIP_VALS',
    'RT_SLIP_CH',
    'RT_SLIP_MIDS',
    'SLIP_AST',
    'SLIP_PRICE',
    'SLIP_OPS',
    'SLIP_VALS',
    'SLIP_CH',
    'SLIP_MIDS',
    'COMM_AST',
    'COMM_OPS',
    'COMM_VALS',
    'COMM_CH',
    'COMM_MIDS',
    'COMM_SUM',
    'CSUM_OPS',
    'CSUM_VALS',
    'CSUM_CH',
    'CSUM_MIDS',
    'SLIP_MODEL',
    'SLIP_MODEL_BPS',
    'SLIP_MODEL_COEF',
    'VOL',
    'VOLG',
    'VOLGATE',
    'SYMCAP',
    'SS_FLAG',
    'SS_CODE',
    'SS_CONST',
    'X_BOOL',
    'X_VALS',
    'X_MAPS',
    'EXT_PTR',
    'EXT_MEM',
    'EXT_COMB',
    'EXT_GROUP',
    'GRP_MEM',
    'RT_LAG',
    'RT_INIT_S',
    'RT_INIT_A',
    'RT_INIT_G',
    'ES_KIND',
    'ES_OPS',
    'ES_VALS',
    'ES_CH',
    'ES_MIDS',
    'ES_CODE',
    'ES_CONST',
    'SSF_FLAG',
    'ANY_SSF',
    'SSF_OPS',
    'SSF_VALS',
    'SSF_CH',
    'SSF_MIDS',
    'SS_MODE',
    'BPY',
    'BPQ',
    'BPM',
    'BPW',
    'QTY_KIND',
    'QTY_OPS',
    'QTY_VALS',
    'QTY_CH',
    'QTY_MIDS',
    'QTY_CODE',
    'QTY_CONST',
    'QTY_FILL_BAR',
    'QF_FLAG',
    'QF_OPS',
    'QF_VALS',
    'QF_CH',
    'QF_MIDS',
    'XRULE_FB',
    'XRULE_FB_CODE',
    'XRULE_FB_CONST',
    'XSTOP_FB',
    'XSTOP_FB_CODE',
    'XSTOP_FB_CONST',
    'XLIMIT_FB',
    'XLIMIT_FB_CODE',
    'XLIMIT_FB_CONST',
    'SHIFTED',
    'ENTRY_SHIFTED',
    'FEE_COMMISSION',
    'FAST_COST',
    'COST_BPS',
    'SLIP_BPS',
    'FEE_BPS',
    'STOP_SLIP',
    'LIMIT_SLIP',
    'OPEN_SLIP',
    'CLOSE_SLIP',
    'ENTRY_RATE',
    'EXIT_RATE',
    'FIXED',
    'PV',
    'INIT',
    'INIT_CAPITAL',
    'INIT_COVERED',
    'SIDE2_INIT',
    'TRK',
    'HAS_TRK',
    'CORE_EXCL',
    'LEDGER',
    'SHARED',
    'COMBINED',
    'BASE_CASH',
    'CAP',
    'CAP_FACTOR',
    'CAP_FIXED',
    'LEV_MULT',
    'ALLOW_NEG_CASH',
    'FILL_PRE_FEE',
    'QRS',
    'QR_MODE',
    'LOT',
    'QMIN',
    'CAP_LONG',
    'CAP_SHORT',
    'MIN_NET',
    'MAX_NET',
    'CAP_GROSS',
    'WEIGHT',
    'MAX_INV',
    'MAX_LINV',
    'MAX_SINV',
    'MAX_NEW',
    'CAP_ON',
    'CAP_MEM',
    'CAP_VAL',
    'CAP_STRATS',
    'BND',
    'BND_VAL',
    'BND_NEW',
    'BND_SYM',
    'BND_CAT',
    'BND_KEYS',
    'BND_CASH',
    'SG_MEM',
    'SG_MSS',
    'BLOCK_REENTRY',
    'REQ_FLAT_PREV',
    'ALLOW_MULTI',
    'ALLOW_OPP',
    'LIQ_END',
    'LIQ_SYM_END',
    'REAL_EOD',
    'SRC_LAST',
    'EOD',
    'RELEASE_ON',
    'TURNS',
    'SELECTOR',
    'NONRT',
    'XDEP_IDS',
    'XDEP_CNT',
    'SS_MAT',
    'MIN_FREE_CASH',
    'MAX_NEW_STRAT',
    'F32',
    'ALLOW_WO',
    'SAME_BAR_EXIT',
    'AMB',
    'ALLOW_RULE_ENTRY_BAR',
    'AUDIT',
    'STRICT_HELD',
    'CHECK_HELD',
    'EXC',
    'ALLOC_PREV',
    'SS_PREV',
    'EXPR_PRIOR',
    'GATE_BH',
    'HAS_MASKS',
    'DEC_GATE',
    'HAS_DEC',
    'DEC',
    'BH_DEC',
    'BH_OPEN',
    'CLOCK_MANAGED',
    'HAS_EXEC_SRC',
    'EXEC_SRC',
    'NC_SCHED',
    'NC_FREEZE',
    'HAS_NO_SRC',
    'NO_SRC',
    'HAS_ENTRY_SRC',
    'ENTRY_SRC',
    'OWNER',
    'SCHED_PRICE',
    'EXPIRY',
    'STOP_TIF_DAY',
    'LIMIT_TIF_DAY',
    'IB_OVR',
    'DAY_SESSION',
    'HAS_PLAN',
    'PLAN_HTF',
    'HAS_TEST_PLAN',
    'TEST_HTF',
    'CAT_ON',
    'CATV',
    'CAT_MID',
    'CAT_CAP',
    'SG_MSC',
    'MSC',
    'CAT_IDS',
    'EG_N',
    'EG_MEM',
    'EG_CAP',
    'GUARD_L',
    'GUARD_S',
    'ANY_GUARD_L',
    'ANY_GUARD_S',
    'GCAP_L',
    'GCAP_S',
    'GBAD_L',
    'GBAD_S',
    'GRAW_L',
    'GRAW_S',
    'GUARD_WJ',
    'FILL_ROUND',
    'FR_ON',
    'LEV',
    'MAXLEV',
    'LAT',
    'MVP',
    'PYR',
    'PYR_ON',
    'PYR_MAX',
    'PYR_TRAIL',
    'ROLL',
    'ROLL_M',
    'ROLL_ABS',
    'ROLL_SCALE',
    'ATTR_ROLL',
    'FUND',
    'FUND_M',
    'ATTR_FUND',
    'FIN',
    'FIN_PPY',
    'FIN_LONG',
    'FIN_SHORT',
    'BAL',
    'BAL_YEARS',
    'BAL_CASH',
    'BAL_MARGIN',
    'BAL_BORROW',
    'BAL_PROCEEDS',
    'CHARGE',
    'DIV',
    'DIV_M',
    'DIV_IGNORE',
    'SPLIT',
    'SPLIT_M',
    'SPLIT_CUM',
    'DS_FLAG',
    'DS_MAT',
    'ANY_DS',
    'HAS_SCORES',
    'SC_FLAG',
    'SC_OPS',
    'SC_VALS',
    'SC_CH',
    'SC_MIDS',
    'XSNAP',
    'QSNAP',
    'RT_SAME_BAR',
    'REBAL',
    'REBAL_THR_MODE',
    'REBAL_BOUND',
    'REBAL_W',
    'REBAL_THR',
    'XVP',
    'SPILL',
    'CANCEL_REM',
    'CF',
    'CF_IN',
    'CF_FEE',
    'CF_K',
    'OF',
    'OF_IDS',
    'OF_VALUES',
    'OC_VALUES',
    'MX',
    'MX_FM',
    'MX_MF',
    'MX_MODE',
    'MX_MAX',
    'MX_LOG',
    'MX_SCHED',
    'BETA',
    'BETA_V',
    'BETA_B',
    'WOP',
    'EBA',
    'SGX',
    'STAGE',
    'RED',
    'RED_STEP',
    'TGT_ON',
    'TGT',
    'TGT_ET',
    'TGT_UNIT',
    'TGT_ALLOC',
    'TGT_SSCORE',
    'TGT_MPT',
    'TGT_NRANK',
    'TGT_SORD',
    'TGT_SRANK',
    'TGT_MDW',
    'TGT_MTV',
    'TGT_DRB',
    'TGT_CAPS',
    'TGT_LOT',
    'TGT_VOL',
    'TGT_FLAT',
    'TGT_FB',
    'TGT_NOSHORT',
    'HAS_ALLOC',
    'ALLOC_BASIS',
    'ALLOC_K',
    'ALLOC_OFF',
    'SOLE',
    'COARSE_COL',
    'LAST_DC',
    'SS_SETUPSUM',
    'POM_CLOSE',
    'AMO',
    'HAS_PCS',
    'PCS',
    'PRS_GE1',
    'PRS_LT1',
    'TGT_WEEKLY_CLOSE',
    'RT_STATS',
    'RT_NUMBER',
    'RT_CALENDAR',
    'RT_COMPOUNDED',
    'RT_DD_COMPOUNDED',
    'XQ_CODE',
    'XQ_CONST',
    'RT_INTRADAY',
    'SS_ORDER_ONLY',
    'SS_CAND',
    'TGT_SCOPE',
    'EVT_CODE',
    'EVT_CONST',
    'XVT_CODE',
    'XVT_CONST',
    'PV_BY_SYMBOL',
    'PV_FINITE',
    'FCASH',
    'FM_DEFAULT',
    'FM_AST',
    'FM_OPS',
    'FM_VALS',
    'FM_CH',
    'FM_MIDS',
    'FM_CODE',
    'FM_CONST',
    'ROLL_FORMULA',
    'ROLL_EVENT',
    'RC_AST',
    'RC_OPS',
    'RC_VALS',
    'RC_CH',
    'RC_MIDS',
    'RC_CODE',
    'RC_CONST',
    'RC_SNAP',
    'RT_COST',
    'RED_FLOOR',
    'XSTOP_KEEP_PREV',
    'XLIMIT_KEEP_PREV',
    'RTC_FLAGS',
    'RTC_PRICES',
    'PNL',
    'REFUSED',
    'PNL_DAY',
    'PNL_START',
    'PR_DEF_HI',
    'PR_DEF_LO',
    'ENTRY_DAY',
    'SESSION',
    'GAPS',
    'STALE',
    'OWN_DEC',
    'INTRADAY_DAILY',
    'COARSE_CLOCK',
    'RED_AST',
    'RED_OPS',
    'RED_VALS',
    'RED_CH',
    'RED_MIDS',
    'RAW_C',
    'MARK_CLOSE',
    'MALFORMED',
    'EXIT_NEEDS_BAR',
])


@njit(cache=True)
def _pack_program_0(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.D = v0
    st.START = v1
    st.N = v2
    st.S = v3
    st.G = v4
    st.GS = v5
    st.O = v6
    st.H = v7
    st.L = v8
    st.C = v9
    st.VALID = v10
    st.ORD = v11
    st.UNIV = v12
    st.PHO = v13
    st.PHC = v14
    st.PXO = v15
    st.PXH = v16
    st.PXL = v17
    st.PXC = v18
    st.PXC1 = v19
    st.XQC = v20
    st.OK_OPEN = v21
    st.OK_CLOSE = v22
    st.OK_PERIOD = v23
    st.COARSE = v24


@njit(cache=True)
def _pack_program_1(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.COARSE_J = v0
    st.DEFER = v1
    st.LIFECYCLE = v2
    st.SETTLE = v3
    st.HAS_SETTLE = v4
    st.CARRY_FROM = v5
    st.ER = v6
    st.ER_FACTOR = v7
    st.ER_PART = v8
    st.ER_SPREAD = v9
    st.ER_HALT = v10
    st.ER_LULD = v11
    st.ER_CANSHORT = v12
    st.ER_BORROW = v13
    st.ER_SSR = v14
    st.SIDE = v15
    st.ACCOUNT_CHECK = v16
    st.MAXPOS_T = v17
    st.MPT = v18
    st.MS_KIND = v19
    st.MS_STATIC = v20
    st.MS_OPS = v21
    st.MS_VALS = v22
    st.MS_CH = v23
    st.MS_MIDS = v24


@njit(cache=True)
def _pack_program_2(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.MS_CODE = v0
    st.MS_CONST = v1
    st.GE_N = v2
    st.GE_GI = v3
    st.GE_OWNER = v4
    st.GE_MEM = v5
    st.GE_CODE = v6
    st.GE_CONST = v7
    st.ESC_FLAG = v8
    st.ESC_MAT = v9
    st.ANY_ESC = v10
    st.QTY_TYPE = v11
    st.QTY = v12
    st.HAS_QTY_ROWS = v13
    st.QTY_ROWS = v14
    st.QTY_B2R = v15
    st.ORDER_PRICE = v16
    st.ANY_ORDER_PRICE = v17
    st.QP_FILL = v18
    st.ENTRY_TIME = v19
    st.HAS_PRICE_ORDER = v20
    st.HAS_STOP_ROWS = v21
    st.STOP_ROWS = v22
    st.STOP_B2R = v23
    st.HAS_LIMIT_ROWS = v24


@njit(cache=True)
def _pack_program_3(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.LIMIT_ROWS = v0
    st.LIMIT_B2R = v1
    st.HAS_LX_ROWS = v2
    st.LX_ROWS = v3
    st.LX_B2R = v4
    st.PR_KIND = v5
    st.PR_SCODE = v6
    st.PR_CODE = v7
    st.PR_TAB = v8
    st.PR_TAB_SINT = v9
    st.PR_TAB_E = v10
    st.PR_RTX = v11
    st.PR_XCODE = v12
    st.QR_DECLARED = v13
    st.QR_STEP = v14
    st.QR_HAS_ROWS = v15
    st.QR_ROWS = v16
    st.QR_B2R = v17
    st.ANY_QTY_ROUND = v18
    st.SIG = v19
    st.GATED = v20
    st.RTE = v21
    st.RTE_CODE = v22
    st.RTE_CONST = v23
    st.RTS = v24


@njit(cache=True)
def _pack_program_4(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.RTS_CODE = v0
    st.RTS_CONST = v1
    st.ANY_RT = v2
    st.SCORE_ROWS = v3
    st.SCORE_B2R = v4
    st.EXIT_MAT_FLAG = v5
    st.EXIT_MAT = v6
    st.EXIT_FLAT_FLAG = v7
    st.FLAT_OPS = v8
    st.FLAT_VALS = v9
    st.FLAT_CH = v10
    st.FLAT_MIDS = v11
    st.MATRIX_STACK = v12
    st.ROW_MAPS = v13
    st.NEED_OPEN_CTX = v14
    st.XRULE_T = v15
    st.XSTOP_T = v16
    st.XLIMIT_T = v17
    st.HAS_NC_SRC = v18
    st.NC_SRC = v19
    st.CLOSE_EXITS = v20
    st.XSTOP_FLAG = v21
    st.XSTOP = v22
    st.XLIMIT_FLAG = v23
    st.XLIMIT = v24


@njit(cache=True)
def _pack_program_5(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.XSTOP_AST = v0
    st.XSTOP_OPS = v1
    st.XSTOP_VALS = v2
    st.XSTOP_CH = v3
    st.XSTOP_MIDS = v4
    st.XLIMIT_AST = v5
    st.XLIMIT_OPS = v6
    st.XLIMIT_VALS = v7
    st.XLIMIT_CH = v8
    st.XLIMIT_MIDS = v9
    st.NEED_IB_CTX = v10
    st.XQ_FLAG = v11
    st.XQ_FULL = v12
    st.XQ_OPS = v13
    st.XQ_VALS = v14
    st.XQ_CH = v15
    st.XQ_MIDS = v16
    st.RT_SLIP = v17
    st.RT_SLIP_FLAG = v18
    st.RT_SLIP_OPS = v19
    st.RT_SLIP_VALS = v20
    st.RT_SLIP_CH = v21
    st.RT_SLIP_MIDS = v22
    st.SLIP_AST = v23
    st.SLIP_PRICE = v24


@njit(cache=True)
def _pack_program_6(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.SLIP_OPS = v0
    st.SLIP_VALS = v1
    st.SLIP_CH = v2
    st.SLIP_MIDS = v3
    st.COMM_AST = v4
    st.COMM_OPS = v5
    st.COMM_VALS = v6
    st.COMM_CH = v7
    st.COMM_MIDS = v8
    st.COMM_SUM = v9
    st.CSUM_OPS = v10
    st.CSUM_VALS = v11
    st.CSUM_CH = v12
    st.CSUM_MIDS = v13
    st.SLIP_MODEL = v14
    st.SLIP_MODEL_BPS = v15
    st.SLIP_MODEL_COEF = v16
    st.VOL = v17
    st.VOLG = v18
    st.VOLGATE = v19
    st.SYMCAP = v20
    st.SS_FLAG = v21
    st.SS_CODE = v22
    st.SS_CONST = v23
    st.X_BOOL = v24


@njit(cache=True)
def _pack_program_7(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.X_VALS = v0
    st.X_MAPS = v1
    st.EXT_PTR = v2
    st.EXT_MEM = v3
    st.EXT_COMB = v4
    st.EXT_GROUP = v5
    st.GRP_MEM = v6
    st.RT_LAG = v7
    st.RT_INIT_S = v8
    st.RT_INIT_A = v9
    st.RT_INIT_G = v10
    st.ES_KIND = v11
    st.ES_OPS = v12
    st.ES_VALS = v13
    st.ES_CH = v14
    st.ES_MIDS = v15
    st.ES_CODE = v16
    st.ES_CONST = v17
    st.SSF_FLAG = v18
    st.ANY_SSF = v19
    st.SSF_OPS = v20
    st.SSF_VALS = v21
    st.SSF_CH = v22
    st.SSF_MIDS = v23
    st.SS_MODE = v24


@njit(cache=True)
def _pack_program_8(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.BPY = v0
    st.BPQ = v1
    st.BPM = v2
    st.BPW = v3
    st.QTY_KIND = v4
    st.QTY_OPS = v5
    st.QTY_VALS = v6
    st.QTY_CH = v7
    st.QTY_MIDS = v8
    st.QTY_CODE = v9
    st.QTY_CONST = v10
    st.QTY_FILL_BAR = v11
    st.QF_FLAG = v12
    st.QF_OPS = v13
    st.QF_VALS = v14
    st.QF_CH = v15
    st.QF_MIDS = v16
    st.XRULE_FB = v17
    st.XRULE_FB_CODE = v18
    st.XRULE_FB_CONST = v19
    st.XSTOP_FB = v20
    st.XSTOP_FB_CODE = v21
    st.XSTOP_FB_CONST = v22
    st.XLIMIT_FB = v23
    st.XLIMIT_FB_CODE = v24


@njit(cache=True)
def _pack_program_9(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.XLIMIT_FB_CONST = v0
    st.SHIFTED = v1
    st.ENTRY_SHIFTED = v2
    st.FEE_COMMISSION = v3
    st.FAST_COST = v4
    st.COST_BPS = v5
    st.SLIP_BPS = v6
    st.FEE_BPS = v7
    st.STOP_SLIP = v8
    st.LIMIT_SLIP = v9
    st.OPEN_SLIP = v10
    st.CLOSE_SLIP = v11
    st.ENTRY_RATE = v12
    st.EXIT_RATE = v13
    st.FIXED = v14
    st.PV = v15
    st.INIT = v16
    st.INIT_CAPITAL = v17
    st.INIT_COVERED = v18
    st.SIDE2_INIT = v19
    st.TRK = v20
    st.HAS_TRK = v21
    st.CORE_EXCL = v22
    st.LEDGER = v23
    st.SHARED = v24


@njit(cache=True)
def _pack_program_10(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.COMBINED = v0
    st.BASE_CASH = v1
    st.CAP = v2
    st.CAP_FACTOR = v3
    st.CAP_FIXED = v4
    st.LEV_MULT = v5
    st.ALLOW_NEG_CASH = v6
    st.FILL_PRE_FEE = v7
    st.QRS = v8
    st.QR_MODE = v9
    st.LOT = v10
    st.QMIN = v11
    st.CAP_LONG = v12
    st.CAP_SHORT = v13
    st.MIN_NET = v14
    st.MAX_NET = v15
    st.CAP_GROSS = v16
    st.WEIGHT = v17
    st.MAX_INV = v18
    st.MAX_LINV = v19
    st.MAX_SINV = v20
    st.MAX_NEW = v21
    st.CAP_ON = v22
    st.CAP_MEM = v23
    st.CAP_VAL = v24


@njit(cache=True)
def _pack_program_11(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.CAP_STRATS = v0
    st.BND = v1
    st.BND_VAL = v2
    st.BND_NEW = v3
    st.BND_SYM = v4
    st.BND_CAT = v5
    st.BND_KEYS = v6
    st.BND_CASH = v7
    st.SG_MEM = v8
    st.SG_MSS = v9
    st.BLOCK_REENTRY = v10
    st.REQ_FLAT_PREV = v11
    st.ALLOW_MULTI = v12
    st.ALLOW_OPP = v13
    st.LIQ_END = v14
    st.LIQ_SYM_END = v15
    st.REAL_EOD = v16
    st.SRC_LAST = v17
    st.EOD = v18
    st.RELEASE_ON = v19
    st.TURNS = v20
    st.SELECTOR = v21
    st.NONRT = v22
    st.XDEP_IDS = v23
    st.XDEP_CNT = v24


@njit(cache=True)
def _pack_program_12(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.SS_MAT = v0
    st.MIN_FREE_CASH = v1
    st.MAX_NEW_STRAT = v2
    st.F32 = v3
    st.ALLOW_WO = v4
    st.SAME_BAR_EXIT = v5
    st.AMB = v6
    st.ALLOW_RULE_ENTRY_BAR = v7
    st.AUDIT = v8
    st.STRICT_HELD = v9
    st.CHECK_HELD = v10
    st.EXC = v11
    st.ALLOC_PREV = v12
    st.SS_PREV = v13
    st.EXPR_PRIOR = v14
    st.GATE_BH = v15
    st.HAS_MASKS = v16
    st.DEC_GATE = v17
    st.HAS_DEC = v18
    st.DEC = v19
    st.BH_DEC = v20
    st.BH_OPEN = v21
    st.CLOCK_MANAGED = v22
    st.HAS_EXEC_SRC = v23
    st.EXEC_SRC = v24


@njit(cache=True)
def _pack_program_13(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.NC_SCHED = v0
    st.NC_FREEZE = v1
    st.HAS_NO_SRC = v2
    st.NO_SRC = v3
    st.HAS_ENTRY_SRC = v4
    st.ENTRY_SRC = v5
    st.OWNER = v6
    st.SCHED_PRICE = v7
    st.EXPIRY = v8
    st.STOP_TIF_DAY = v9
    st.LIMIT_TIF_DAY = v10
    st.IB_OVR = v11
    st.DAY_SESSION = v12
    st.HAS_PLAN = v13
    st.PLAN_HTF = v14
    st.HAS_TEST_PLAN = v15
    st.TEST_HTF = v16
    st.CAT_ON = v17
    st.CATV = v18
    st.CAT_MID = v19
    st.CAT_CAP = v20
    st.SG_MSC = v21
    st.MSC = v22
    st.CAT_IDS = v23
    st.EG_N = v24


@njit(cache=True)
def _pack_program_14(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.EG_MEM = v0
    st.EG_CAP = v1
    st.GUARD_L = v2
    st.GUARD_S = v3
    st.ANY_GUARD_L = v4
    st.ANY_GUARD_S = v5
    st.GCAP_L = v6
    st.GCAP_S = v7
    st.GBAD_L = v8
    st.GBAD_S = v9
    st.GRAW_L = v10
    st.GRAW_S = v11
    st.GUARD_WJ = v12
    st.FILL_ROUND = v13
    st.FR_ON = v14
    st.LEV = v15
    st.MAXLEV = v16
    st.LAT = v17
    st.MVP = v18
    st.PYR = v19
    st.PYR_ON = v20
    st.PYR_MAX = v21
    st.PYR_TRAIL = v22
    st.ROLL = v23
    st.ROLL_M = v24


@njit(cache=True)
def _pack_program_15(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.ROLL_ABS = v0
    st.ROLL_SCALE = v1
    st.ATTR_ROLL = v2
    st.FUND = v3
    st.FUND_M = v4
    st.ATTR_FUND = v5
    st.FIN = v6
    st.FIN_PPY = v7
    st.FIN_LONG = v8
    st.FIN_SHORT = v9
    st.BAL = v10
    st.BAL_YEARS = v11
    st.BAL_CASH = v12
    st.BAL_MARGIN = v13
    st.BAL_BORROW = v14
    st.BAL_PROCEEDS = v15
    st.CHARGE = v16
    st.DIV = v17
    st.DIV_M = v18
    st.DIV_IGNORE = v19
    st.SPLIT = v20
    st.SPLIT_M = v21
    st.SPLIT_CUM = v22
    st.DS_FLAG = v23
    st.DS_MAT = v24


@njit(cache=True)
def _pack_program_16(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.ANY_DS = v0
    st.HAS_SCORES = v1
    st.SC_FLAG = v2
    st.SC_OPS = v3
    st.SC_VALS = v4
    st.SC_CH = v5
    st.SC_MIDS = v6
    st.XSNAP = v7
    st.QSNAP = v8
    st.RT_SAME_BAR = v9
    st.REBAL = v10
    st.REBAL_THR_MODE = v11
    st.REBAL_BOUND = v12
    st.REBAL_W = v13
    st.REBAL_THR = v14
    st.XVP = v15
    st.SPILL = v16
    st.CANCEL_REM = v17
    st.CF = v18
    st.CF_IN = v19
    st.CF_FEE = v20
    st.CF_K = v21
    st.OF = v22
    st.OF_IDS = v23
    st.OF_VALUES = v24


@njit(cache=True)
def _pack_program_17(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.OC_VALUES = v0
    st.MX = v1
    st.MX_FM = v2
    st.MX_MF = v3
    st.MX_MODE = v4
    st.MX_MAX = v5
    st.MX_LOG = v6
    st.MX_SCHED = v7
    st.BETA = v8
    st.BETA_V = v9
    st.BETA_B = v10
    st.WOP = v11
    st.EBA = v12
    st.SGX = v13
    st.STAGE = v14
    st.RED = v15
    st.RED_STEP = v16
    st.TGT_ON = v17
    st.TGT = v18
    st.TGT_ET = v19
    st.TGT_UNIT = v20
    st.TGT_ALLOC = v21
    st.TGT_SSCORE = v22
    st.TGT_MPT = v23
    st.TGT_NRANK = v24


@njit(cache=True)
def _pack_program_18(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.TGT_SORD = v0
    st.TGT_SRANK = v1
    st.TGT_MDW = v2
    st.TGT_MTV = v3
    st.TGT_DRB = v4
    st.TGT_CAPS = v5
    st.TGT_LOT = v6
    st.TGT_VOL = v7
    st.TGT_FLAT = v8
    st.TGT_FB = v9
    st.TGT_NOSHORT = v10
    st.HAS_ALLOC = v11
    st.ALLOC_BASIS = v12
    st.ALLOC_K = v13
    st.ALLOC_OFF = v14
    st.SOLE = v15
    st.COARSE_COL = v16
    st.LAST_DC = v17
    st.SS_SETUPSUM = v18
    st.POM_CLOSE = v19
    st.AMO = v20
    st.HAS_PCS = v21
    st.PCS = v22
    st.PRS_GE1 = v23
    st.PRS_LT1 = v24


@njit(cache=True)
def _pack_program_19(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.TGT_WEEKLY_CLOSE = v0
    st.RT_STATS = v1
    st.RT_NUMBER = v2
    st.RT_CALENDAR = v3
    st.RT_COMPOUNDED = v4
    st.RT_DD_COMPOUNDED = v5
    st.XQ_CODE = v6
    st.XQ_CONST = v7
    st.RT_INTRADAY = v8
    st.SS_ORDER_ONLY = v9
    st.SS_CAND = v10
    st.TGT_SCOPE = v11
    st.EVT_CODE = v12
    st.EVT_CONST = v13
    st.XVT_CODE = v14
    st.XVT_CONST = v15
    st.PV_BY_SYMBOL = v16
    st.PV_FINITE = v17
    st.FCASH = v18
    st.FM_DEFAULT = v19
    st.FM_AST = v20
    st.FM_OPS = v21
    st.FM_VALS = v22
    st.FM_CH = v23
    st.FM_MIDS = v24


@njit(cache=True)
def _pack_program_20(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.FM_CODE = v0
    st.FM_CONST = v1
    st.ROLL_FORMULA = v2
    st.ROLL_EVENT = v3
    st.RC_AST = v4
    st.RC_OPS = v5
    st.RC_VALS = v6
    st.RC_CH = v7
    st.RC_MIDS = v8
    st.RC_CODE = v9
    st.RC_CONST = v10
    st.RC_SNAP = v11
    st.RT_COST = v12
    st.RED_FLOOR = v13
    st.XSTOP_KEEP_PREV = v14
    st.XLIMIT_KEEP_PREV = v15
    st.RTC_FLAGS = v16
    st.RTC_PRICES = v17
    st.PNL = v18
    st.REFUSED = v19
    st.PNL_DAY = v20
    st.PNL_START = v21
    st.PR_DEF_HI = v22
    st.PR_DEF_LO = v23
    st.ENTRY_DAY = v24


@njit(cache=True)
def _pack_program_21(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14):
    st.SESSION = v0
    st.GAPS = v1
    st.STALE = v2
    st.OWN_DEC = v3
    st.INTRADAY_DAILY = v4
    st.COARSE_CLOCK = v5
    st.RED_AST = v6
    st.RED_OPS = v7
    st.RED_VALS = v8
    st.RED_CH = v9
    st.RED_MIDS = v10
    st.RAW_C = v11
    st.MARK_CLOSE = v12
    st.MALFORMED = v13
    st.EXIT_NEEDS_BAR = v14


def pack_program(nt):
    return _pack(ProgramStruct, (
        _pack_program_0,
        _pack_program_1,
        _pack_program_2,
        _pack_program_3,
        _pack_program_4,
        _pack_program_5,
        _pack_program_6,
        _pack_program_7,
        _pack_program_8,
        _pack_program_9,
        _pack_program_10,
        _pack_program_11,
        _pack_program_12,
        _pack_program_13,
        _pack_program_14,
        _pack_program_15,
        _pack_program_16,
        _pack_program_17,
        _pack_program_18,
        _pack_program_19,
        _pack_program_20,
        _pack_program_21,
    ), nt)


@structref.register
class StateStruct(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


class StateRef(structref.StructRefProxy):
    pass


structref.define_proxy(StateRef, StateStruct, [
    'F',
    'I',
    'SF',
    'SI',
    'A',
    'AI',
    'CB',
    'GE',
    'CC',
    'EG',
    'MK',
    'X_ANY',
    'OF',
    'DVA',
    'DVT',
    'BN',
    'BS',
    'BY',
    'BC',
    'BF',
    'ZM',
    'EQ',
    'NET',
    'TR',
    'WN',
    'HANDLED',
    'LG',
    'MD',
    'MA',
    'NCH',
    'BX',
    'PVC',
    'TD',
    'TA',
    'TF',
    'TE',
    'TS',
    'LOT',
    'EXP',
    'TV_IN',
    'TV_TR',
    'TV_REASON',
    'PXS',
    'PXL',
    'PXS_ROW',
    'PXL_ROW',
    'RINV',
    'GRS',
    'RTH',
    'RTHA',
    'RTHG',
    'RTHR',
    'DIV_REPORT',
    'FCM',
    'FCH',
    'FCF',
    'IH',
    'PI',
    'PP',
    'FLOW',
    'SYM_BASE',
    'SYM_INCOME',
    'SYM_PROFIT',
    'RF',
])


@njit(cache=True)
def _pack_state_0(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.F = v0
    st.I = v1
    st.SF = v2
    st.SI = v3
    st.A = v4
    st.AI = v5
    st.CB = v6
    st.GE = v7
    st.CC = v8
    st.EG = v9
    st.MK = v10
    st.X_ANY = v11
    st.OF = v12
    st.DVA = v13
    st.DVT = v14
    st.BN = v15
    st.BS = v16
    st.BY = v17
    st.BC = v18
    st.BF = v19
    st.ZM = v20
    st.EQ = v21
    st.NET = v22
    st.TR = v23
    st.WN = v24


@njit(cache=True)
def _pack_state_1(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.HANDLED = v0
    st.LG = v1
    st.MD = v2
    st.MA = v3
    st.NCH = v4
    st.BX = v5
    st.PVC = v6
    st.TD = v7
    st.TA = v8
    st.TF = v9
    st.TE = v10
    st.TS = v11
    st.LOT = v12
    st.EXP = v13
    st.TV_IN = v14
    st.TV_TR = v15
    st.TV_REASON = v16
    st.PXS = v17
    st.PXL = v18
    st.PXS_ROW = v19
    st.PXL_ROW = v20
    st.RINV = v21
    st.GRS = v22
    st.RTH = v23
    st.RTHA = v24


@njit(cache=True)
def _pack_state_2(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13):
    st.RTHG = v0
    st.RTHR = v1
    st.DIV_REPORT = v2
    st.FCM = v3
    st.FCH = v4
    st.FCF = v5
    st.IH = v6
    st.PI = v7
    st.PP = v8
    st.FLOW = v9
    st.SYM_BASE = v10
    st.SYM_INCOME = v11
    st.SYM_PROFIT = v12
    st.RF = v13


def pack_state(nt):
    return _pack(StateStruct, (
        _pack_state_0,
        _pack_state_1,
        _pack_state_2,
    ), nt)


@structref.register
class ScratchStruct(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


class ScratchRef(structref.StructRefProxy):
    pass


structref.define_proxy(ScratchRef, ScratchStruct, [
    'marks',
    'longs',
    'shorts',
    'row',
    'rel',
    'nxt',
    'act',
    'open_pos',
    'open_pend',
    'eqs',
    'pnls',
    'cand',
    'cand_len',
    'cursor',
    'cscore',
    'tmp',
    'sched',
    'sched_sh',
    'sched_prio',
    'order',
    'po',
    'pcat',
    'slots',
    'sched_cnt',
    'taken',
    'sgc',
    'cpx',
    'p_stop',
    'p_limit',
    'p_frozen',
    'p_has',
    'p_px',
    'p_kind',
    'p_cls',
    'q_src',
    'q_si',
    'q_j',
    'q_px',
    'q_kind',
    'q_cls',
    'q_prio',
    'q_idx',
    'q_score',
    'acnt',
    'al',
    'as_',
    'pcnt',
    'pval',
    'buf_l',
    'buf_s',
    'ss_outer',
    'ss_stack',
    'symq',
    'symq_p',
    'symbuf',
    'ss_item',
    'maxsetups',
    'p_drop',
    'vopen',
    'vclose',
    'carried',
    'dc_n',
    'dc_si',
    'dc_j',
    'dc_prio',
    'dc_sh',
    'dc_union',
    'p_key',
    'p_perm',
    'al_sig',
    'al_score',
    'al_skip',
    'al_univ',
    'al_act',
    'al_pend',
    'al_exit',
    'al_wap',
    'al_pcnt',
    'al_ms',
    'al_trk',
    'al_catv',
    'al_catc',
    'al_ecat',
    'al_gcat',
    'ss_snap',
    'tmp2',
    'xgs',
    'cnt',
    'dc_cnt',
    'dc_cash',
    'rt_sig',
    'rt_score',
    'xbuf',
    'cc',
    'egl',
    'egs',
    'lvrun',
    'pyr_eq',
    'pyr_lv',
    'ivals',
    'icomp',
    'xcons',
    'vcons',
    'mx',
    'ft_cell',
    'ft_key',
    'sord',
    'snap',
    'bw',
    'win',
    'maxpos',
    'oo_own',
    'pvn',
    'tvol',
    'tg_due',
    'tg_b',
    'tg_inb',
    'tg_px',
    'tg_ref',
    'tg_real',
    'tg_eqs',
    'tg_pnls',
    'tg_alloc',
    'tg_unit',
    'tg_ss',
    'tg_mpt',
    'tg_nr',
    'tg_raw',
    'tg_elig',
    'tg_setup',
    'tg_pos',
    'tg_wk',
    'tg_won',
    'tg_mq',
    'tg_mon',
    'tg_mord',
    'tg_mn',
    'tg_cf',
    'tg_ci',
    'tg_perm',
    'tg_ptmp',
    'tg_buf',
    'tg_gcnt',
    'tg_goff',
    'tg_gidx',
    'tg_gord',
    'tg_forced',
    'tg_adm',
    'tg_resid',
    'tg_met',
    'tg_planned',
    'tg_ea',
    'tg_ef',
    'tg_wseq',
    'tg_wkey',
    'tg_eon',
    'tg_eord',
    'tg_enet',
    'tg_ex',
    'tg_ecomm',
    'tg_ebasis',
    'tg_ereason',
    'tg_ehead',
    'tg_etail',
    'tg_ecnt',
    'tg_pq',
    'tg_xon',
    'tg_xord',
    'tg_xq',
    'tg_xc',
    'tg_vl',
    'tg_vs',
    'tg_tfr',
    'tg_cb',
    'tg_caps',
    'tg_held',
    'pyr_xn',
    'setup_mat',
    'tc_dead',
    'tc_sh',
    'tc_cand',
    'tc_on',
    'tc_dropped',
    'tc_bounded',
    'al_detail',
    'ref_cap',
    'ref_owner',
    'occ',
    'occ_n',
    'sp_pos',
    'sp_c',
    'sp_k',
    'sp_pl',
    'sp_ps',
    'ib_lv',
    'ib_at',
    'vexp',
    'a3',
    'qnf',
    'sched_reduced',
    'tc_reserved',
    'tg_snap_sh',
    'tg_snap_cash',
    'tg_snap_sc',
])


@njit(cache=True)
def _pack_scratch_0(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.marks = v0
    st.longs = v1
    st.shorts = v2
    st.row = v3
    st.rel = v4
    st.nxt = v5
    st.act = v6
    st.open_pos = v7
    st.open_pend = v8
    st.eqs = v9
    st.pnls = v10
    st.cand = v11
    st.cand_len = v12
    st.cursor = v13
    st.cscore = v14
    st.tmp = v15
    st.sched = v16
    st.sched_sh = v17
    st.sched_prio = v18
    st.order = v19
    st.po = v20
    st.pcat = v21
    st.slots = v22
    st.sched_cnt = v23
    st.taken = v24


@njit(cache=True)
def _pack_scratch_1(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.sgc = v0
    st.cpx = v1
    st.p_stop = v2
    st.p_limit = v3
    st.p_frozen = v4
    st.p_has = v5
    st.p_px = v6
    st.p_kind = v7
    st.p_cls = v8
    st.q_src = v9
    st.q_si = v10
    st.q_j = v11
    st.q_px = v12
    st.q_kind = v13
    st.q_cls = v14
    st.q_prio = v15
    st.q_idx = v16
    st.q_score = v17
    st.acnt = v18
    st.al = v19
    st.as_ = v20
    st.pcnt = v21
    st.pval = v22
    st.buf_l = v23
    st.buf_s = v24


@njit(cache=True)
def _pack_scratch_2(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.ss_outer = v0
    st.ss_stack = v1
    st.symq = v2
    st.symq_p = v3
    st.symbuf = v4
    st.ss_item = v5
    st.maxsetups = v6
    st.p_drop = v7
    st.vopen = v8
    st.vclose = v9
    st.carried = v10
    st.dc_n = v11
    st.dc_si = v12
    st.dc_j = v13
    st.dc_prio = v14
    st.dc_sh = v15
    st.dc_union = v16
    st.p_key = v17
    st.p_perm = v18
    st.al_sig = v19
    st.al_score = v20
    st.al_skip = v21
    st.al_univ = v22
    st.al_act = v23
    st.al_pend = v24


@njit(cache=True)
def _pack_scratch_3(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.al_exit = v0
    st.al_wap = v1
    st.al_pcnt = v2
    st.al_ms = v3
    st.al_trk = v4
    st.al_catv = v5
    st.al_catc = v6
    st.al_ecat = v7
    st.al_gcat = v8
    st.ss_snap = v9
    st.tmp2 = v10
    st.xgs = v11
    st.cnt = v12
    st.dc_cnt = v13
    st.dc_cash = v14
    st.rt_sig = v15
    st.rt_score = v16
    st.xbuf = v17
    st.cc = v18
    st.egl = v19
    st.egs = v20
    st.lvrun = v21
    st.pyr_eq = v22
    st.pyr_lv = v23
    st.ivals = v24


@njit(cache=True)
def _pack_scratch_4(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.icomp = v0
    st.xcons = v1
    st.vcons = v2
    st.mx = v3
    st.ft_cell = v4
    st.ft_key = v5
    st.sord = v6
    st.snap = v7
    st.bw = v8
    st.win = v9
    st.maxpos = v10
    st.oo_own = v11
    st.pvn = v12
    st.tvol = v13
    st.tg_due = v14
    st.tg_b = v15
    st.tg_inb = v16
    st.tg_px = v17
    st.tg_ref = v18
    st.tg_real = v19
    st.tg_eqs = v20
    st.tg_pnls = v21
    st.tg_alloc = v22
    st.tg_unit = v23
    st.tg_ss = v24


@njit(cache=True)
def _pack_scratch_5(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.tg_mpt = v0
    st.tg_nr = v1
    st.tg_raw = v2
    st.tg_elig = v3
    st.tg_setup = v4
    st.tg_pos = v5
    st.tg_wk = v6
    st.tg_won = v7
    st.tg_mq = v8
    st.tg_mon = v9
    st.tg_mord = v10
    st.tg_mn = v11
    st.tg_cf = v12
    st.tg_ci = v13
    st.tg_perm = v14
    st.tg_ptmp = v15
    st.tg_buf = v16
    st.tg_gcnt = v17
    st.tg_goff = v18
    st.tg_gidx = v19
    st.tg_gord = v20
    st.tg_forced = v21
    st.tg_adm = v22
    st.tg_resid = v23
    st.tg_met = v24


@njit(cache=True)
def _pack_scratch_6(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.tg_planned = v0
    st.tg_ea = v1
    st.tg_ef = v2
    st.tg_wseq = v3
    st.tg_wkey = v4
    st.tg_eon = v5
    st.tg_eord = v6
    st.tg_enet = v7
    st.tg_ex = v8
    st.tg_ecomm = v9
    st.tg_ebasis = v10
    st.tg_ereason = v11
    st.tg_ehead = v12
    st.tg_etail = v13
    st.tg_ecnt = v14
    st.tg_pq = v15
    st.tg_xon = v16
    st.tg_xord = v17
    st.tg_xq = v18
    st.tg_xc = v19
    st.tg_vl = v20
    st.tg_vs = v21
    st.tg_tfr = v22
    st.tg_cb = v23
    st.tg_caps = v24


@njit(cache=True)
def _pack_scratch_7(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24):
    st.tg_held = v0
    st.pyr_xn = v1
    st.setup_mat = v2
    st.tc_dead = v3
    st.tc_sh = v4
    st.tc_cand = v5
    st.tc_on = v6
    st.tc_dropped = v7
    st.tc_bounded = v8
    st.al_detail = v9
    st.ref_cap = v10
    st.ref_owner = v11
    st.occ = v12
    st.occ_n = v13
    st.sp_pos = v14
    st.sp_c = v15
    st.sp_k = v16
    st.sp_pl = v17
    st.sp_ps = v18
    st.ib_lv = v19
    st.ib_at = v20
    st.vexp = v21
    st.a3 = v22
    st.qnf = v23
    st.sched_reduced = v24


@njit(cache=True)
def _pack_scratch_8(st, v0, v1, v2, v3):
    st.tc_reserved = v0
    st.tg_snap_sh = v1
    st.tg_snap_cash = v2
    st.tg_snap_sc = v3


def pack_scratch(nt):
    return _pack(ScratchStruct, (
        _pack_scratch_0,
        _pack_scratch_1,
        _pack_scratch_2,
        _pack_scratch_3,
        _pack_scratch_4,
        _pack_scratch_5,
        _pack_scratch_6,
        _pack_scratch_7,
        _pack_scratch_8,
    ), nt)




def _generate() -> str:  # pragma: no cover - development helper
    """Source of this module's generated part, from the namedtuple definitions."""
    from photontest.engine.core.layout import State
    from photontest.engine.core.program import Program, Scratch

    parts = []
    for struct, proxy, fields, fn in (
        ("ProgramStruct", "ProgramRef", Program._fields, "pack_program"),
        ("StateStruct", "StateRef", State._fields, "pack_state"),
        ("ScratchStruct", "ScratchRef", Scratch._fields, "pack_scratch"),
    ):
        names = ",\n    ".join(repr(name) for name in fields)
        parts.append(
            f"@structref.register\nclass {struct}(types.StructRef):\n"
            "    def preprocess_fields(self, fields):\n"
            "        return tuple((name, types.unliteral(typ)) for name, typ in fields)\n\n\n"
            f"class {proxy}(structref.StructRefProxy):\n    pass\n\n\n"
            f"structref.define_proxy({proxy}, {struct}, [\n    {names},\n])\n"
        )
        setters = []
        for index in range(0, len(fields), _CHUNK):
            chunk = fields[index:index + _CHUNK]
            setter = f"_{fn}_{index // _CHUNK}"
            setters.append(setter)
            params = ", ".join(f"v{i}" for i in range(len(chunk)))
            lines = "".join(f"    st.{name} = v{i}\n" for i, name in enumerate(chunk))
            parts.append(f"@njit(cache=True)\ndef {setter}(st, {params}):\n{lines}")
        listed = "".join(f"        {name},\n" for name in setters)
        parts.append(f"def {fn}(nt):\n    return _pack({struct}, (\n{listed}    ), nt)\n")
    return "\n\n".join(parts)
