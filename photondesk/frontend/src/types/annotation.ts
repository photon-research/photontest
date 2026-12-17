export interface TradeAnnotation {
  id: string;
  run_id: string;
  trade_index: number;
  content: string;
  tags: string[];
  created_at: string;
  updated_at: string;
}

export interface TradeAnnotationUpdate {
  content: string;
  tags: string[];
}
