"""Offline continuous-futures recipe; economics are explicitly supplied, not inferred."""
from __future__ import annotations
import argparse
from photontest import load_flexdata
from photontest.advanced_strategy import AdvancedStrategy
from photontest.data_validation import validate_ohlcv_frame
from photontest.engine.run import run_backtest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='ES')
    parser.add_argument('--start',required=True)
    parser.add_argument('--end',required=True)
    parser.add_argument('--point-value',required=True,type=float)
    parser.add_argument('--tick-size',required=True,type=float)
    args=parser.parse_args()
    if args.point_value <= 0 or args.tick_size < 0:
        parser.error('PointValue must be positive and TickSize nonnegative')
    data=load_flexdata([f'{args.root}.n.0'],start=args.start,end=args.end,
                      market='futures',timeframe='1h',session='full',include_contract=True,
                      adjusted=False,realtime=False,sync=False)
    if data.empty:
        raise ValueError('No cached bars in the requested window')
    validate_ohlcv_frame(data,mode='strict')
    strategy=AdvancedStrategy(name='ContinuousExample',side='long',qty_type='shares',quantity=2,
                              entry_setup='bar_num == 2',exit_rule='bars_held >= 2',max_positions=1)
    result=run_backtest([strategy],data,initial_capital=100000,
                        options={'point_value':args.point_value,'fill_price_round_step':args.tick_size,
                                 'fee_bps':0,'slippage_bps':0,'liquidate_on_end':True,'bar_core':'auto'})
    result=result[0] if isinstance(result,list) else result
    print({'trades':len(result['trades']),'final_equity':result['equity_curve'][-1]})


if __name__=='__main__':
    main()
